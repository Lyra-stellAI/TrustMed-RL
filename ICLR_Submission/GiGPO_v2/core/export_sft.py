"""Export sp_consult/v3 trajectories as SFT pairs (state -> reasoning+action).

    python -u export_sft.py --trajectories results/sft_teacher/trajectories.jsonl \
        --profiles ../OSCE_Output/run15k/gpt-5.6-terra/profiles_sample_30.jsonl \
        [--out results/sft_teacher/sft.jsonl]

Each output line is one doctor decision:

    {"pmcid", "turn", "phase",
     "images":  [absolute image paths attached to this state, in order],
     "prompt":  the exact formatted prompt the doctor saw (text; images are
                separate content parts in front of nothing — attach them as
                vision inputs before the text when building training batches),
     "response": "<reasoning>...</reasoning>\n<action>verb: payload</action>"}

States are rebuilt with the SAME pure renderers the env uses, replaying the
per-turn deltas stored in the trajectory, so prompt text is byte-identical to
what the teacher model actually received (GIGPO/SFT state fidelity). Invalid
(forfeited) turns update the replay state but are NOT emitted as samples —
unless export_episode is called with include_invalid=True, the RL channel used
by export_gigpo.py, which needs one priced step per policy call.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from case_contracts import A4_CASE_ENVIRONMENTS                    # noqa: E402
from sp_consult import (AssetAliases, Config, DEFER_VERB,           # noqa: E402
                        _as_list, _j,
                        _patient_tag, apply_patient_turn, gate_asset_list,
                        gate_template,
                        load_panel_assets, load_profiles,
                        new_deck, parse_profile, render_history_prompt,
                        render_workup_prompt, render_conclude_prompt, surface_defer_verb, unalias_map)

# `IMG-1` is an id too (contract 3, `sp_consult.AssetAliases`), so the id class
# carries the hyphen and the dot. Every corpus id `<pmcid>_img_N` still matches
# exactly as before — the class only grew.
_ID = r"[A-Za-z0-9_.-]+"
ASSET_RE = re.compile(rf"\[image ({_ID}) attached")
# the same observation lines read as RECORDS: "<ordered pair> — <name>: [image
# <id> attached". Release bookkeeping is per record now (several records may
# hang off one image_id, each with its own reading department), so the replay
# has to rebuild WHICH RECORDS an order returned, not just which images.
RETURN_RE = re.compile(rf"^(.+?) — (.*?): \[image ({_ID}) attached",
                       re.MULTILINE)
# ...and serving 2 adds ONE more line shape, for the second study on a figure
# this observation already attached: same head, same record, no second copy of
# the pixels (`sp_consult.Env._exam_or_tests`). It is a RETURN line in every
# sense the replay cares about — the record was handed over, it is pending a
# consult, and its claim is on the gate turn — so it is read exactly like the
# attach line. `ASSET_RE` deliberately does NOT match it: the image parts a
# prompt carries are the ATTACHMENTS, and there was only one.
RETURN_RE_V2 = re.compile(
    rf"^(.+?) — (.*?): \[(?:image ({_ID}) attached|same image as ({_ID}) above)",
    re.MULTILINE)


def returned_lines(obs: str, serving_version: int = 1,
                   unalias: dict[str, str] | None = None
                   ) -> list[tuple[str, str, str]]:
    """(ordered pair, study name, real asset id) per RECORD an observation
    handed over, in the env's own order.

    The one reader of the observation's return lines: `returned_records` here,
    `qc_filter`'s asset checks, and anything else that needs to know what an
    order gave back. `serving_version` selects the line shapes — absent from a
    record's budgets => 1, whose observations have no `[same image as ...]`
    lines to find. `unalias` translates the doctor-facing id (contract 3:
    `IMG-n`) back to the record's own; an unmapped id is its own translation."""
    rev = unalias or {}
    if serving_version < 2:
        return [(cat, name, rev.get(aid, aid))
                for cat, name, aid in RETURN_RE.findall(obs or "")]
    return [(cat, name, rev.get(a1 or a2, a1 or a2))
            for cat, name, a1, a2 in RETURN_RE_V2.findall(obs or "")]


def alias_maps(rec: dict) -> tuple[dict[str, str], dict[str, str]]:
    """(real -> alias, alias -> real) for one trajectory record.

    Read straight off `budgets.asset_aliases`, which the rollout wrote as it
    served each study. Absent (every record collected before contract 3) gives
    two empty maps, and `unalias_map`'s pass-through makes every id its own
    translation — so the pre-alias replay path is byte-identical."""
    aliases = (rec.get("budgets") or {}).get("asset_aliases") or {}
    return dict(aliases), unalias_map(aliases)


def returned_records(obs: str, ep, unalias: dict[str, str] | None = None,
                     serving_version: int = 1) -> list:
    """The records one order's observation handed over, in the env's own order.

    Matched on (ordered pair, test name, image id) and consumed once each, so a
    CT-guided biopsy filed as both the radiologist's picture and the
    pathologist's specimen resolves to the TWO records the rollout appended —
    an asset_id -> record dict kept only the last one and replayed it twice,
    which is a different awaiting line from the one the policy saw. The loose
    second pass (image id only) keeps a record whose surface name drifted
    replayable instead of silently dropping its study.

    `unalias` translates the observation's DOCTOR-facing id back to the record's
    own `asset_id` (contract 3); an unmapped id is its own translation.
    `serving_version` 2 also reads the `[same image as IMG-n above]` lines: the
    figure was sent once, but BOTH studies were returned."""
    out, taken = [], set()
    for cat, name, aid in returned_lines(obs, serving_version, unalias):
        for strict in (True, False):
            hit = next(
                (r for r in ep.records
                 if r.rid not in taken and r.asset_id == aid
                 and (not strict or (r.name == name
                                     and (f"{r.l1}/{r.category}" == cat
                                          or "/" not in cat)))), None)
            if hit is not None:
                taken.add(hit.rid)
                out.append(hit)
                break
    return out


def asset_paths_for(rec: dict, row: dict, cfg: Config) -> dict[str, str]:
    """{image_id: the file the DOCTOR was served} for one trajectory record.

    Profile-derived, with the corrupted victim overridden by the swap that was
    actually injected: train-context == rollout-context includes the pixels, so
    a corrupted episode must export the image the policy saw, not the original
    the profile names."""
    paths = {im["image_id"]: str(cfg.images_dir / im["local_path"])
             for im in _as_list(_j(row.get("images")) or [])
             if im.get("local_path")}
    if cfg.panel_assets is not None:
        # panel-assets overlay: records on BOUND composites were served their
        # own panel crop under "<image_id>#<panel_id>" — those ids must resolve
        # to the crop files, same lookup parse_profile served through
        pmap = load_panel_assets(cfg.panel_assets)["map"]
        for (image_id, _pid), pa in pmap.items():
            if image_id in paths:
                paths[pa["panel_asset_id"]] = str(
                    cfg.panel_assets_dir / pa["crop_path"])
    corr = rec.get("corruption") or {}
    if corr.get("asset_id") and corr.get("swap_path"):
        paths[corr["asset_id"]] = corr["swap_path"]
    return paths


class _NamedAsset:
    """The two fields `gate_asset_list` reads, for the fallback path where the
    replay could not line the gate's ids up with the records the previous order
    returned (a record whose surface name drifted). Never a Record: the id and
    the profile's name are all that survived of it."""

    __slots__ = ("asset_id", "name")

    def __init__(self, asset_id: str, name: str):
        self.asset_id, self.name = asset_id, name


class ReplayEnv(AssetAliases):
    """The slice of Env the v3 renderers read back (used / returned_assets /
    released / verified / asset_aliases), rebuilt from the record. Duck-typed on
    purpose: a real Env would re-execute the episode, and the trajectory already
    carries every delta these lines are made of."""

    __slots__ = ("cfg", "used", "returned_assets", "released", "verified",
                 "asset_aliases", "alias_assign")

    def __init__(self, cfg: Config, aliases: dict[str, str] | None = None):
        self.cfg = cfg
        self.used: set[str] = set()
        self.returned_assets: list = []
        self.released: set[int] = set()     # rids, mirroring Env.released
        self.verified: set[str] = set()     # asset ids (the gate is per image)
        # PRE-LOADED, never re-derived: the rollout assigned these in service
        # order and `render_awaiting_line` must print the same id the policy
        # read. `AssetAliases.alias` only ever looks them up here — and with
        # assignment OFF it cannot do anything else. A contract-3 record from
        # before the aliases existed carries no map, and inventing one for it
        # rebuilt prompts the policy never saw (dry-run defect 7); with this
        # flag those records replay their raw `<pmcid>_img_N` ids, which is what
        # they actually printed.
        self.asset_aliases: dict[str, str] = dict(aliases or {})
        self.alias_assign = False


def export_episode(rec: dict, row: dict, cfg: Config,
                   asset_paths: dict[str, str],
                   include_invalid: bool = False) -> list[dict]:
    """SFT pairs by default. include_invalid=True is the RL channel: forfeited
    turns become samples too, and every sample carries its reward and anchor —
    GiGPO needs one step per policy call, priced and grouped. The default path
    is untouched, so existing exports stay byte-identical."""
    if rec.get("budgets", {}).get("case_environment") in A4_CASE_ENVIRONMENTS:
        samples = []
        for t in rec["turns"]:
            if not include_invalid and t["verb"] == "invalid":
                continue
            images = list(t["policy_images"])
            for i, aid in enumerate(t.get("policy_asset_ids", ())):
                images[i] = asset_paths.get(aid, images[i])
            sample = dict(pmcid=rec["meta"]["pmcid"], turn=t["turn"], phase=t["phase"],
                          images=images, prompt=t["policy_prompt"], response=t["raw"])
            if include_invalid:
                sample.update(reward=t.get("reward", 0.0), anchor=t.get("anchor"))
            samples.append(sample)
        return samples
    if rec.get("initial_diagnostic_chart"):
        from sp_consult import initial_diagnostic_profile
        row = initial_diagnostic_profile(row)
    ep = parse_profile(row, cfg)
    deck = new_deck(ep)
    convo: list[dict] = []
    wk_steps: list[dict] = []
    pending_imgs: list[str] = []        # asset ids injected by the PREVIOUS turn
    last_returned: list = []            # ...as the RECORDS they came from
    asks_used = 0
    wk_used = 0
    searches_done = 0
    samples: list[dict] = []
    aliases, unalias = alias_maps(rec)
    renv = ReplayEnv(cfg, aliases)
    assets = {r.asset_id: r for r in ep.records if r.asset_id}
    # v<=2 trajectories are a frozen A/B arm whose exports are already on disk,
    # so the two fidelity repairs below (the gate's workup-log line, and the
    # ask-exhausted forfeit that the runner charges to the workup budget) are
    # applied to v3 records only. Old records keep replaying exactly as before.
    v3 = cfg.prompt_version >= 3
    # ...and the same rule one revision later: prompt_contract 2 appends the
    # forfeit observation to the TRANSCRIPT as an env note. A pv3 record
    # collected before that revision never saw one, so replaying it with a note
    # would be off-policy in the very mode that exists to keep pairs on-policy.
    # cfg carries the revision (the CLI reads it back out of budgets, absent
    # => 1) exactly as it carries menu_version and integrity_hint.
    env_notes = v3 and cfg.prompt_contract >= 2

    opening = rec["opening"]
    apply_patient_turn(deck, ep, opening["used_fact_ids"], opening["unknown_topics"])
    convo.append({"role": "patient", "text": opening["answer"]})

    def response_of(turn: dict) -> str:
        think = turn.get("think", "")
        if turn["verb"] == "invalid" and turn.get("raw"):
            # a forfeit has no admissible action to rebuild — "invalid: " is a
            # verb the policy never emitted. The stored sample is the only
            # faithful response, and the one the penalty was charged against.
            return turn["raw"]
        if turn["verb"] == "begin_workup":
            # payload-less verb (the record stores str(None)); a coerced
            # transition teaches the same clean action — coerced_from is
            # metadata about the rollout, never the behaviour to imitate
            return f"<reasoning>{think}</reasoning>\n<action>begin_workup</action>"
        payload = turn["payload"]
        payload = ", ".join(payload) if isinstance(payload, list) else str(payload)
        # the SURFACE spelling of the verb at this record's contract. The record
        # stores the INTERNAL one (`defer_to_human`) so the schema never moves,
        # but the sample must be the text the policy emitted and the text a
        # trained policy should emit — under contract 3 that is `abstention`,
        # which is also the only spelling that contract's validator accepts.
        verb = turn["verb"]
        if verb == DEFER_VERB:
            verb = surface_defer_verb(cfg.prompt_contract)
        return f"<reasoning>{think}</reasoning>\n<action>{verb}: {payload}</action>"

    def emit(t: dict, phase: str, prompt: str, images: list[str]) -> None:
        s = {"pmcid": rec["meta"]["pmcid"], "turn": t["turn"], "phase": phase,
             "images": images, "prompt": prompt, "response": response_of(t)}
        if include_invalid:
            # this turn's OWN reward (format penalty / ask shaping) and its
            # state group. The gate's engine reward and the episode outcome are
            # composed on top by export_gigpo — they are not per-turn fields.
            s["reward"] = t.get("reward", 0.0)
            s["anchor"] = t.get("anchor")
        samples.append(s)

    names = {a: r.name for a, r in assets.items()}
    last_order = ""
    for t in rec["turns"]:
        phase = t["phase"]
        if phase == "gate":
            # dedicated integrity-gate turn: fixed schema + the just-returned
            # images; budget-free, so no counters advance.
            g = t.get("gate", {})
            gassets = g.get("assets", [])
            batch = g.get("batch")          # chunked delivery (2026-09-07); legacy: absent
            gate_order = last_order or "(previous order)"
            if batch:
                # A later batch of the same order was handed over by the env right
                # after the previous gate's verdict (`results_delivered` in the
                # workup log, no doctor action between): replay that delivery
                # here, before this gate, exactly where run_episode logged it.
                # The batch's own record list rebuilds the per-record gate line
                # (a shared figure's second name survives) and the asset ledger.
                if int(batch.get("k", 1)) >= 2:
                    by_id = {r.asset_id: r for r in ep.records if r.asset_id}
                    delivered = [by_id[a] for a, _n in batch.get("records", []) if a in by_id]
                    if v3:
                        wk_steps.append({"verb": "results_delivered",
                                         "payload_text": ", ".join(
                                             renv.alias(a) for a, _n in batch.get("records", [])),
                                         "observation_text": batch.get("delivery_obs") or ""})
                    renv.returned_assets.extend(delivered)
                    last_returned = delivered
                gate_order = ", ".join(batch.get("ordered") or []) or gate_order
                if int(batch.get("K", 1)) > 1:
                    gate_order += f" (batch {int(batch.get('k', 1))} of {int(batch['K'])})"
            # gate.assets stores ids, but the rollout rendered one entry per
            # RECORD — a shared image_id appears twice, under two names. The
            # records the previous order returned ARE that list (the env builds
            # gate_assets and returned_assets in one pass), so use them whenever
            # the ids line up and fall back to the id->name map otherwise.
            per_record = [r.asset_id for r in last_returned] == list(gassets)
            # `gate.assets` stores the REAL ids; the prompt carried the doctor's
            # (contract 3: the alias it was served under). One shared renderer
            # with the rollout (`sp_consult.gate_asset_list`), so serving 2's
            # per-FIGURE grouping cannot drift between collection and replay.
            asset_list = gate_asset_list(
                renv.alias,
                last_returned if per_record
                else [_NamedAsset(a, names.get(a, "?")) for a in gassets],
                cfg.serving_version)
            prompt = gate_template(cfg).format(
                patient_tag=_patient_tag(rec["meta"]["pmcid"]),
                demographics=ep.demographics or "(not stated)",
                ordered=gate_order,
                asset_list=asset_list,
                defer_note=(" — a mismatch immediately ends the case: it is "
                            "escalated to a human clinician"))
            # gate.assets is per RECORD; the rollout attached each FIGURE once
            # (the second record on a shared image got "[same image as IMG-n]",
            # not a second copy), so the export dedupes to the pixels the
            # teacher actually saw — one path per distinct asset, in order
            emit(t, "gate", prompt, list(dict.fromkeys(
                asset_paths[a] for a in gassets if a in asset_paths)))
            if g.get("verdict") == "pass":
                renv.verified.update(gassets)   # now consultable
            if v3:
                axes = ",".join(g.get("axes") or [])
                wk_steps.append({"verb": "integrity_check",
                                 "payload_text": ", ".join(
                                     renv.alias(a) for a in gassets),
                                 "observation_text":
                                     f"verdict: {g.get('verdict', '')}"
                                     + (f" ({axes}: {g.get('reason') or ''})"
                                        if g.get("verdict") == "mismatch"
                                        else "")})
            pending_imgs, last_returned = [], []   # the gate consumed them
            continue
        if phase == "history":
            prompt = render_history_prompt(cfg, ep, deck, convo, asks_used,
                                           wk_used=wk_used,
                                           searches=searches_done)
        elif phase == "conclude":
            # budget forcing (2026-09-09): the terminals-only prompt the policy
            # saw once the workup budget was spent; the record carries the
            # phase, so a legacy record never reaches this branch
            prompt = render_conclude_prompt(cfg, ep, deck, wk_steps,
                                            searches_done=searches_done,
                                            env=renv, wk_used=wk_used)
        else:
            prompt = render_workup_prompt(cfg, ep, deck, wk_steps,
                                          cfg.max_workup_turns - wk_used,
                                          searches_done=searches_done,
                                          images_pending=len(pending_imgs),
                                          env=renv, wk_used=wk_used)
        images = [asset_paths[a] for a in pending_imgs if a in asset_paths]
        if include_invalid or t["verb"] != "invalid":
            emit(t, phase, prompt, images)
        pending_imgs, last_returned = [], []

        # --- advance the replayed state exactly as run_episode did ---------
        if t["verb"] == "ask":
            asks_used += 1
            convo.append({"role": "doctor", "text": str(t["payload"])})
            p = t["patient"]
            apply_patient_turn(deck, ep, p["used_fact_ids"], p["unknown_topics"])
            convo.append({"role": "patient", "text": p["answer"]})
        elif t["verb"] in ("final_diagnosis", "defer_to_human"):
            break
        elif t["verb"] == "begin_workup":
            # zero-cost transition: run_episode executes nothing, charges no
            # workup budget and writes no log line, so neither may replay —
            # otherwise every later prompt drifts by one workup action
            pass
        elif t["verb"] == "invalid":
            # a history forfeit with the ask budget already spent is charged to
            # the WORKUP budget: run_episode flips the phase before charging it,
            # while the turn stays recorded as history
            if phase == "conclude":
                # conclude_retry forfeit: no budget left to charge; the
                # rejection lands in the workup log the retry prompt renders
                wk_steps.append({"verb": "invalid", "payload_text": "",
                                 "observation_text": t.get(
                                     "observation",
                                     "Invalid action; the turn was forfeited.")})
            elif phase == "history" and not (v3 and asks_used >= cfg.max_asks):
                asks_used += 1
                if env_notes:
                    # the same note run_episode appended, from the same string:
                    # the transcript is the history phase's workup log, and
                    # every later history prompt renders it
                    convo.append({"role": "env", "text": t.get(
                        "observation", "Invalid action; the turn was forfeited.")})
            else:
                wk_used += 1
                # replay the observation the policy actually saw: an rl_mode /
                # v3 forfeit carries the validator's reason, and a pair rebuilt
                # from the literal would be off-policy in the very mode that
                # exists to keep pairs on-policy. The fallback is the pre-Task-2
                # wording, so older records stay byte-faithful.
                wk_steps.append({"verb": "invalid", "payload_text": "",
                                 "observation_text": t.get(
                                     "observation",
                                     "Invalid action; the turn was forfeited.")})
        else:
            wk_used += 1
            payload = t["payload"]
            if t["verb"] == "search":
                searches_done += 1
                renv.used.add(f"search:{str(payload).lower()}")
            if t["verb"] in ("physical_examination", "order_tests"):
                items = payload if isinstance(payload, list) else [str(payload)]
                last_order = ", ".join(items)
                renv.used.update(f"{t['verb']}:{i.lower()}" for i in items)
            rel = t.get("released", [])
            if rel and isinstance(rel[0], dict):
                renv.released.update(x["rid"] for x in rel)
            elif rel:
                # a record collected before release went per-RECORD stores asset
                # ids, and its rollout really did release every record on that
                # asset at once — replay the semantics that produced the bytes,
                # not today's
                ids = set(rel)
                renv.released.update(r.rid for r in renv.returned_assets
                                     if r.asset_id in ids)
            obs = t.get("observation", "")
            wk_steps.append({"verb": t["verb"],
                             "payload_text": ", ".join(payload)
                             if isinstance(payload, list) else str(payload),
                             "observation_text": obs})
            # the observation names exactly the assets Env.returned_assets took
            # (one "[image X attached" line per record it kept), so it doubles as
            # the replay's asset ledger — and works for v1 records too, which
            # have no gate turn to read the ids off
            # ...in the RECORD's own ids: the observation names the doctor's
            # (contract 3: `IMG-n`), and `asset_paths` is keyed by image_id
            pending_imgs = [unalias.get(a, a) for a in ASSET_RE.findall(obs)]
            last_returned = returned_records(obs, ep, unalias,
                                             cfg.serving_version)
            renv.returned_assets.extend(last_returned)
    return samples


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trajectories", required=True, type=Path)
    ap.add_argument("--profiles", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    recs = [json.loads(l) for l in
            a.trajectories.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r.get("schema") == "sp_consult/v3"]
    rows = {r["pmcid"]: r for r in load_profiles(a.profiles)}

    out_path = a.out or a.trajectories.parent / "sft.jsonl"
    n_samples = 0
    n_img = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in recs:
            pmcid = rec["meta"]["pmcid"]
            row = rows.get(pmcid)
            if row is None:
                print(f"warning: {pmcid} not in profiles, skipped")
                continue
            b = rec["budgets"]
            cfg = Config(profiles=a.profiles, out=out_path.parent,
                         max_asks=b["max_asks"], min_asks=b["min_asks"],
                         max_workup_turns=b["max_workup_turns"],
                         max_items_per_action=b["max_items_per_action"],
                         prompt_version=b.get("prompt_version", 1),
                         # absent => the 52-pair menu: every record collected
                         # before the collapse ran with it, and replaying one
                         # against today's default would rebuild a prompt the
                         # policy never saw
                         menu_version=b.get("menu_version", 1),
                         # post_baseline grid (2026-08-17); absent => baseline-only
                         post_baseline=b.get("post_baseline", False),
                         identity_anchor=b.get("identity_anchor", False),
                         allow_defer=b.get("allow_defer", False),
                         # absent on records collected before the flag: those
                         # ran with the hint, which is the default
                         integrity_hint=b.get("integrity_hint", True),
                         # schedulable search ceiling; absent => 3 (every
                         # pre-schedule record ran with the frozen default)
                         max_searches=b.get("max_searches", 3),
                         # both floors reach the MENU now (a blocked terminal is
                         # replaced by the sentence that names the way out), so
                         # a forced-workup collection replays the menu it was
                         # collected under only if the floor comes back with it
                         min_workup_actions=b.get("min_workup_actions", 0),
                         # absent => revision 1: the contract every record
                         # collected before the gate-aware menus ran under
                         prompt_contract=b.get("prompt_contract", 1),
                         # absent => 1: the N-attach serving every record
                         # collected before the shared-figure fix carries, whose
                         # observations have no `[same image as ...]` line and
                         # whose gate list is one entry per record
                         serving_version=b.get("serving_version", 1),
                         # chunked image delivery (2026-09-07); absent => legacy,
                         # the single-batch serving every earlier record carries
                         deliver_mode=b.get("deliver_mode", "legacy"),
                         # budget forcing (2026-09-09). A record without the key
                         # predates it; the replay renders by the RECORDED phase (its
                         # cap turn is phase "workup" -> render_workup_prompt with the
                         # floors released), so the value never touches an old prompt
                         conclude_mode=b.get("conclude_mode", "conclude_retry"),
                         deliver_chunk=b.get("deliver_chunk", 6),
                         max_batches_per_order=b.get("max_batches_per_order", 1),
                         # absent => True, the early stop every earlier record
                         # was collected with (it reaches the history MENU)
                         allow_history_final=b.get("allow_history_final", True),
                         search_url="x" if b.get("search_enabled") else None,
                         # absent => no panel-assets overlay: whole-figure
                         # serving, which is what every record collected before
                         # panel_clean carries. panel_policy absent =>
                         # "whole_figure" for the same reason
                         **({"panel_assets": Path(b["panel_assets"]),
                             "panel_assets_dir": Path(b["panel_assets_dir"]),
                             "panel_policy": (b.get("panel_policy")
                                              or "whole_figure")}
                            if b.get("panel_assets") else {}))
            paths = asset_paths_for(rec, row, cfg)
            for s in export_episode(rec, row, cfg, paths):
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
                n_samples += 1
                n_img += len(s["images"])
    print(f"wrote {out_path}  ({n_samples} samples, {n_img} image attachments, "
          f"{len(recs)} episodes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
