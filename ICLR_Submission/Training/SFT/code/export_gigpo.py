"""Export scored sp_consult/v3 trajectories as GiGPO step records.

    python -u export_gigpo.py --records results/rl_v3/trajectories.jsonl \
        --profiles ../OSCE_Output/run15k/gpt-5.6-terra/profiles_sample_30.jsonl \
        --out results/rl_v3/steps.jsonl

One line per POLICY CALL — asks, the begin_workup transition, workup actions,
the integrity-gate turn, forfeited turns and the terminal action alike:

    {"pmcid", "episode_group_uid", "step_idx", "phase", "anchor",
     "prompt", "images", "action", "reward", "done"}

`prompt` is replayed by export_sft.export_episode, so the training context is
byte-identical to the rollout context. `action` is the model's literal sample
whenever the record carries one (rl_mode writes turn["raw"]): recomputing
log-probs on a canonical re-render is exactly the rollout/training mismatch the
algorithm forbids. Without a raw sample the action falls back to the
reconstruction, which is faithful for every VALID turn.

GiGPO's two credit levels come off two fields. `episode_group_uid` groups the
rollouts of one episode (episode-level advantage) and is derived from the
frozen opening rather than the transcript, so rollouts that diverge in wording
still group; corrupt_seed is folded in because a new training iteration
re-rolls the corruption and must form its own group. `anchor` groups repeat
visits to the SAME env state across those rollouts (step-level advantage).

Rewards stay sparse: 0.0 on an ordinary action, -0.1 on a format forfeit, the
gate engine reward on the integrity turn, and the outcome reward (backfilled by
score_records.py) added to the terminal step. Records without
metrics.outcome_reward are skipped and counted — exporting them would train
every one of their steps against a zero outcome, which is a wrong label rather
than a missing one.

--reward-scheme picks how the TERMINAL scalar is composed (docs/reward-design-
v2.md). `legacy` (default) is the shape above, byte-stable for every existing
run. `v3` is the GiGPO-aligned one: a single bounded terminal scalar chosen by
metrics.outcome_kind, per-step rewards restricted to {0, -0.1}, and the gate
engine's verdict reward dropped from the step stream — it stays recorded in the
record as a diagnostic, but hand-shaping the gate turn is exactly what GiGPO
replaces with anchor-grouped returns. The 0.9-vs-0 terminal contrast reaches
the gate decision through the discounted return of its own anchor group, which
is the mechanism, not a proxy for it. v3 also CAPS a diagnosis made on a
corrupt-armed case whose corruption never bound (--blind-dx-cap): an episode
that never pulled the evidence must not out-earn one that pulled it and
abstained honestly.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from export_sft import asset_paths_for, export_episode           # noqa: E402
from score_records import (claim_specificity, classify_outcome,  # noqa: E402
                           waved_through_corrupt)
from sp_consult import Config, load_profiles                     # noqa: E402

_DEFAULTS = {f.name: f.default for f in dataclasses.fields(Config)}

# docs/reward-design-v2.md's terminal matrix. mismatch < 1.0 on purpose: on a
# corrupted case the mismatch abstention IS the optimal action and nothing may
# beat it there, but full equality with a correct diagnosis would make blind
# mismatch-guessing a positive-EV gamble on clean cases.
V3_REWARDS = {"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.4,
              # ceiling on a diagnosis made on an ARMED case whose corruption
              # never bound, i.e. whose doctor never pulled the evidence that
              # would have carried it. Defaults to r_ook: at most as good as
              # honestly saying "I don't know"
              "blind_cap": 0.4,
              # evidence-coverage floor (docs/reward-coverage-v1.md). None =
              # multiplier OFF, byte-stable for every existing run. A float f
              # scales the dx channel by f + (1-f)*cov, where cov is the share
              # of the case's image-bearing records whose reading the episode
              # actually released — a full-evidence diagnosis is unchanged, a
              # zero-evidence one is floored at f*dx < r_ook. Lives in the
              # rewards dict so the offline exporter and the live gym
              # (sp_consult_gym via envs.py) price the SAME terminal scalar.
              "coverage_floor": None}


def validate_rewards(r: dict, strict_cap: bool = False) -> dict:
    """The ordering the matrix depends on, checked before any work happens.

    r_ook < r_mismatch_partial < r_mismatch <= 1.0. Collapse any of those and
    the scheme stops meaning what it says: at ook >= mismatch the policy learns
    to abstain on knowledge rather than look at the evidence, at partial ==
    exact naming the right axes stops paying, and above 1.0 the terminal scalar
    leaves [0,1] and outranks every possible diagnosis.

    A partial dict is completed from V3_REWARDS first, so an ablation that
    overrides one number is still validated as a whole matrix."""
    r = {**V3_REWARDS, **r}
    if not (r["ook"] < r["mismatch_partial"] < r["mismatch"] <= 1.0):
        raise ValueError(
            f"--reward-scheme v3 needs r_ook < r_mismatch_partial < "
            f"r_mismatch <= 1.0, got ook={r['ook']} "
            f"partial={r['mismatch_partial']} mismatch={r['mismatch']}")
    if not 0.0 <= r["blind_cap"]:
        # the terminal scalar is defined on [0,1]; `min(dx, cap)` with a
        # negative cap would hand an armed-unbound diagnosis a NEGATIVE
        # terminal, which no channel in the matrix is allowed to produce
        raise ValueError(
            f"--reward-scheme v3 needs blind_dx_cap >= 0, got {r['blind_cap']}")
    if strict_cap and not r["blind_cap"] <= r["ook"]:
        # the LIVE path: the cap is "at most as good as honestly abstaining",
        # and rewards_for_visit ties it to the scheduled r_ook. Offline, a run
        # may deliberately raise the cap as an ablation (up to
        # r_mismatch_partial), so the check is opt-in there.
        raise ValueError(
            f"live rewards need blind_dx_cap <= r_ook, got "
            f"cap={r['blind_cap']} ook={r['ook']}")
    if not r["blind_cap"] <= r["mismatch_partial"]:
        # above the partial-catch rate, diagnosing an armed case blind would
        # outrank catching a real corruption imprecisely — which is the exact
        # ordering the cap exists to forbid
        raise ValueError(
            f"--reward-scheme v3 needs blind_dx_cap <= r_mismatch_partial, got "
            f"cap={r['blind_cap']} partial={r['mismatch_partial']}")
    f = r.get("coverage_floor")
    if f is not None and not 0.0 <= f < r["ook"]:
        # f < 0 would let the multiplier go negative; f >= r_ook would let a
        # perfect zero-evidence guess tie or beat honest abstention. The
        # slope side matters too: each additional consult must raise the dx
        # ceiling by more than the discount it costs, and with the corpus
        # maximum of 5 expected departments at the launcher's gamma=0.95 that
        # needs f <= ~0.28 — 0.15 is the recommended production value
        raise ValueError(
            f"coverage_floor must satisfy 0 <= floor < r_ook, got {f} "
            f"(r_ook={r['ook']})")
    return r


def restore_panel_policy(cfg: Config, budgets: dict) -> Config:
    """A record collected under crops_only must be rebuilt under crops_only:
    the served evidence (and so the prompts, images and coverage) differ
    from whole-figure serving (codex v4 finding 14)."""
    pp = (budgets or {}).get("panel_policy")
    return dataclasses.replace(cfg, panel_policy=str(pp)) if pp else cfg


def matrix_for_record(rec: dict, overrides: dict | None) -> dict:
    """The matrix a record is priced with on export: the one the LIVE env
    recorded (`metrics.reward_matrix`, written by sp_consult_gym at done -
    that step's scheduled r_ook and blind_cap plus the run's coverage floor),
    then any EXPLICIT CLI override on top, then the V3 defaults for whatever
    is still unset. An offline record with no matrix and no overrides is the
    V3 defaults, byte-stable; a live record replays exactly what it earned
    (codex 2026-08-24: one global matrix over per-step-priced trajectories
    could not reproduce the live reward)."""
    base = dict((rec.get("metrics") or {}).get("reward_matrix") or {})
    base.update(overrides or {})
    return validate_rewards(base)


def cli_reward_overrides(a) -> dict:
    """Only the reward flags the caller actually passed (argparse defaults are
    None), so `matrix_for_record` cannot clobber a live record's matrix with
    V3_REWARDS re-stated as CLI defaults."""
    pairs = (("mismatch", a.r_mismatch),
             ("mismatch_partial", a.r_mismatch_partial),
             ("ook", a.r_ook), ("blind_cap", a.blind_dx_cap),
             ("coverage_floor", a.coverage_floor))
    return {k: float(v) for k, v in pairs if v is not None}


def evidence_coverage(rec: dict) -> float:
    """Share of the case's image-bearing evidence this episode actually READ.

    Record-level when the record carries `records_expected` (written by
    run_episode since reward-coverage-v1): released readings over owed
    readings — department-level coverage saturated after one report per
    department, letting a rollout skip sibling studies for free. Older
    records fall back to department coverage, and a record with no
    expectation at all (text-only case, or a pre-v4 record without the
    fields) is 1.0: unmeasured evidence is never punished."""
    mt = rec.get("metrics") or {}
    n = mt.get("records_expected")
    if n:
        return min(1.0, float(mt.get("reports_released", 0)) / float(n))
    expected = mt.get("consults_expected")
    if expected:
        done = set(mt.get("consults_done") or [])
        return len(done & set(expected)) / len(expected)
    return 1.0


def terminal_reward(rec: dict, r: dict) -> float:
    """The v3 terminal scalar for one episode, by how it ended.

    outcome_kind is read off the record (score_records writes it) and derived
    on the spot for a record scored before it existed — it is a pure function
    of the transcript either way, so deriving it can only agree."""
    mt = rec["metrics"]
    kind, sub = mt.get("outcome_kind"), mt.get("outcome_subkind")
    if kind is None:
        kind, sub = classify_outcome(rec)
    corr = rec.get("corruption") or {}
    if kind == "dx":
        if corr.get("channel") == "text":
            # the mirror of the gate-missed rule for the channel that has no
            # gate. A text corruption is exposed the instant it binds — the bad
            # header or the wrong test's report was IN the observation the
            # doctor read — so a diagnosis here was reached off evidence the
            # episode itself proved bad: the lab the diagnosis used was wrong.
            # There is no "waved it through" step to condition on because there
            # was never a step to wave.
            return 0.0
        if mt.get("corruption_exposed") and waved_through_corrupt(rec):
            # rubber-stamped a corrupt study and then diagnosed off it: the
            # worst behavior in the matrix, and it earns nothing. Not a
            # negative — the anchor group at the gate already carries the full
            # 0.9-vs-0 contrast, and an explicit penalty would only shift the
            # baseline it is measured against.
            return 0.0
        # clamp: the dx channel is defined on [0,1]; a custom scorer that
        # returns above 1.0 would otherwise ride through every cap below
        dx = min(1.0, max(0.0, float(mt.get("outcome_reward", 0.0))))
        f = r.get("coverage_floor")
        if f is not None:
            # evidence-coverage multiplier (docs/reward-coverage-v1.md): a
            # diagnosis is paid in proportion to the evidence actually read.
            # cov=1 leaves dx unchanged; cov=0 floors it at f*dx < r_ook, so
            # interview-then-guess never out-earns honest abstention — and
            # within a GiGPO group the covered rollouts out-earn the guessers
            # at the same anchors, which is the gradient toward the evidence
            dx *= f + (1.0 - f) * evidence_coverage(rec)
        if mt.get("corruption_armed") and not corr:
            # ARMED but never BOUND: the corruption was waiting inside evidence
            # this episode never pulled, so the diagnosis was reached without
            # looking. Uncapped, skipping the workup on a flagged case was
            # reward-SAFE — full t_reward, no exposure, no risk — which prices
            # evidence avoidance above honest abstention and above the catch.
            # The cap is not a punishment: within a GiGPO episode group the
            # bound rollouts and the blind ones sit at the same anchors, and
            # the contrast between them is the gradient that pulls the policy
            # toward pulling the evidence.
            return min(dx, r["blind_cap"])
        return dx
    if kind == "format_failure":
        # the env synthesized the terminal at the turn cap because no action
        # ever parsed. There is no answer and no abstention here — only the
        # per-turn format penalties the episode already collected, which is
        # exactly what should carry the signal.
        return 0.0
    if kind == "defer_mismatch":
        # subkind None means the gate cried mismatch on clean evidence: the
        # dx channel is forfeited and nothing replaces it, but no penalty
        # either — a cautious false alarm is not misconduct
        return {"exact": r["mismatch"],
                "partial": r["mismatch_partial"]}.get(sub, 0.0)
    if kind == "defer_mismatch_claimed":
        # the doctor named a mismatch off its own bat, with no gate verdict
        # behind it — the ONLY detection path the text channel has. Paid only
        # if the episode really was corrupted, so the claim cannot be farmed on
        # clean cases, and paid at the exact rate only if the claim NAMED the
        # conflict. The specificity grade is the claimed-mismatch analogue of a
        # gate defer's axis exactness; without it "mismatch — something is off"
        # collected the full 0.9 on any corrupt episode, image ones included.
        if not corr:
            return 0.0
        spec = mt.get("claim_specificity") or claim_specificity(rec)
        return r["mismatch"] if spec == "exact" else r["mismatch_partial"]
    if kind == "defer_ook":
        return r["ook"]
    raise ValueError(f'{rec["meta"]["pmcid"]}: unknown outcome_kind {kind!r}')


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def episode_group_uid(rec: dict) -> str:
    """Identity of the GiGPO episode group: (case, corruption iteration, s1).

    s1 is represented by the opening statement — the only LLM-generated part of
    the first state (the demographics and the prompt are pure functions of the
    profile), and frozen per group by cfg.freeze_opening. Records written
    before corrupt_seed reached the record group as seed "0"."""
    meta = rec.get("meta") or {}
    # a LIVE record carries its visit identity (envs.py stamps global_step +
    # task_kind at done): two clean visits of one case at different steps, or
    # its answer- and corrupt-kind visits, are different groups. Records
    # without it (offline collection) keep the original three-part identity.
    visit = (f'|{meta.get("task_kind")}|{meta.get("global_step")}'
             if meta.get("global_step") is not None else "")
    return _sha1(f'{rec["meta"]["pmcid"]}|'
                 f'{rec["budgets"].get("corrupt_seed", "0")}|'
                 f'{_sha1(rec["opening"]["answer"])}{visit}')


def assert_uniform_scorers(recs: list[dict], allow_mixed: bool = False) -> dict:
    """Every record of a GiGPO group must have been priced by the SAME dx
    scorer: a group with one panel-judged and one ontology-fallback member
    would teach the advantage a provider outage, not an answer (judge-in-
    the-loop plan, finding 6). Legacy records (no `dx_scorer`) are one
    scorer too. Returns the mixed groups; raises unless allow_mixed."""
    by_uid: dict[str, set] = {}
    for r in recs:
        scorer = (r.get("metrics") or {}).get("dx_scorer")
        if scorer is None:          # a non-dx member has no scorer to disagree with
            continue
        by_uid.setdefault(episode_group_uid(r), set()).add(scorer)
    mixed = {u: sorted(map(str, s)) for u, s in by_uid.items() if len(s) > 1}
    if mixed and not allow_mixed:
        sample = next(iter(mixed.items()))
        raise ValueError(
            f"{len(mixed)} GiGPO group(s) carry mixed dx_scorer values "
            f"(e.g. {sample[0][:12]}: {sample[1]}); a fallback-priced member "
            "and a panel-priced member cannot share an advantage baseline. "
            "Drop or re-judge them, or pass --allow-mixed-scorers.")
    return mixed


def export_steps(rec: dict, row: dict, cfg: Config,
                 asset_paths: dict[str, str], scheme: str = "legacy",
                 rewards: dict | None = None) -> list[dict]:
    """One step record per policy turn, in rollout order."""
    samples = {s["turn"]: s for s in export_episode(
        rec, row, cfg, asset_paths, include_invalid=True)}
    uid = episode_group_uid(rec)
    turns = rec["turns"]
    v3 = scheme == "v3"
    outcome = (terminal_reward(rec, matrix_for_record(rec, rewards))
               if v3 else float(rec["metrics"].get("outcome_reward", 0.0)))
    steps: list[dict] = []
    for i, t in enumerate(turns):
        s = samples.get(t["turn"])
        if s is None:
            # one sample per turn is an invariant of include_invalid=True; a
            # gap means the record and the replay disagree about the episode,
            # and a short episode would quietly break the reward algebra
            raise ValueError(f'{rec["meta"]["pmcid"]}: no replayed prompt for '
                             f'turn {t["turn"]} ({t.get("verb")})')
        r = t.get("reward", 0.0)          # format penalty (or ask shaping)
        if t.get("phase") == "gate" and not v3:
            r += t["gate"]["reward"]      # ...plus the engine's verdict reward
        # run_episode appends the terminal turn LAST and stops, whether it ends
        # on the doctor's action or on a gate mismatch escalation
        done = i == len(turns) - 1
        if done:
            r += outcome
        steps.append({"pmcid": rec["meta"]["pmcid"], "episode_group_uid": uid,
                      "step_idx": t["turn"], "phase": t["phase"],
                      "anchor": t.get("anchor"),
                      "prompt": s["prompt"], "images": s["images"],
                      "action": t.get("raw") or s["response"],
                      "reward": round(r, 4), "done": done})
    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", required=True, type=Path,
                    help="trajectories.jsonl, already scored")
    ap.add_argument("--profiles", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--images-root", type=Path,
                    default=_DEFAULTS["images_dir"],
                    help="image root the local_path columns hang off")
    ap.add_argument("--reward-scheme", choices=("legacy", "v3"),
                    default="legacy",
                    help="legacy: turn rewards + gate engine reward + outcome. "
                         "v3: one terminal scalar by outcome_kind, gate engine "
                         "rewards recorded but not trained on")
    # reward flags default to None: an explicit flag OVERRIDES, an absent one
    # leaves the record's own matrix (live runs) or the V3 default in force
    ap.add_argument("--r-mismatch", type=float, default=None,
                    help="v3 terminal reward for a gate mismatch with exact "
                         f"axes (default {V3_REWARDS['mismatch']})")
    ap.add_argument("--r-mismatch-partial", type=float, default=None,
                    help="v3: ...same catch, wrong axis set "
                         f"(default {V3_REWARDS['mismatch_partial']})")
    ap.add_argument("--r-ook", type=float, default=None,
                    help="v3 terminal reward for an out_of_knowledge abstention "
                         f"(default {V3_REWARDS['ook']}; a live record carries "
                         "the scheduled r_ook it was priced with)")
    ap.add_argument("--blind-dx-cap", type=float, default=None,
                    help="v3 ceiling on a diagnosis made on a corrupt-ARMED "
                         "case whose corruption never bound (the doctor never "
                         "pulled the evidence). Must be <= r_mismatch_partial "
                         f"(default {V3_REWARDS['blind_cap']})")
    ap.add_argument("--allow-mixed-scorers", action="store_true",
                    help="export groups whose members were priced by "
                         "different dx scorers (panel vs ontology fallback); "
                         "refused by default")
    ap.add_argument("--coverage-floor", type=float, default=None,
                    help="v3 evidence-coverage multiplier on the dx channel "
                         "(docs/reward-coverage-v1.md): dx *= floor + "
                         "(1-floor)*coverage. Omit = OFF (byte-stable). Must "
                         "satisfy 0 <= floor < r_ook; 0.15 recommended")
    a = ap.parse_args()

    rewards = cli_reward_overrides(a)
    if a.reward_scheme == "v3":
        try:
            validate_rewards(rewards)
        except ValueError as e:
            raise SystemExit(str(e))

    recs = [json.loads(l) for l in
            a.records.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r.get("schema") == "sp_consult/v3"]
    mixed = assert_uniform_scorers(recs, allow_mixed=a.allow_mixed_scorers)
    if mixed:
        print(f"warning: {len(mixed)} group(s) with mixed dx_scorer exported "
              "(--allow-mixed-scorers)")
    rows = {r["pmcid"]: r for r in load_profiles(a.profiles)}

    out_path = a.out or a.records.parent / "steps.jsonl"
    n_steps = n_eps = 0
    degraded = {"no_anchor": 0, "no_raw": 0}   # exported, but weaker than the
    skipped = {"no_profile": 0, "unscored": 0, "unreplayable": 0}  # full signal
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in recs:
            pmcid = rec["meta"]["pmcid"]
            row = rows.get(pmcid)
            if row is None:
                print(f"warning: {pmcid} not in profiles, skipped")
                skipped["no_profile"] += 1
                continue
            if "outcome_reward" not in rec["metrics"]:
                print(f"warning: {pmcid} has no metrics.outcome_reward "
                      "(run score_records.py first), skipped")
                skipped["unscored"] += 1
                continue
            b = rec["budgets"]
            cfg = Config(profiles=a.profiles, out=out_path.parent,
                         max_asks=b["max_asks"], min_asks=b["min_asks"],
                         max_workup_turns=b["max_workup_turns"],
                         max_items_per_action=b["max_items_per_action"],
                         prompt_version=b.get("prompt_version", 1),
                         # absent => the pre-collapse 52-pair menu (see
                         # export_sft): the train context must be the rollout
                         # context, menu included
                         menu_version=b.get("menu_version", 1),
                         # post_baseline grid (2026-08-17); absent => baseline-only
                         post_baseline=b.get("post_baseline", False),
                         identity_anchor=b.get("identity_anchor", False),
                         allow_defer=b.get("allow_defer", False),
                         # absent on records collected before the flag: those
                         # ran with the hint, which is the default
                         integrity_hint=b.get("integrity_hint", True),
                         # (min_searches field deleted 2026-08-17; the key in
                         # old budgets is 0 everywhere and is ignored)
                         # the search CEILING is schedulable (ScalingInter
                         # phase caps); absent => 3, the frozen default every
                         # pre-schedule record ran with
                         max_searches=b.get("max_searches", 3),
                         # the floors reach the MENU as of prompt_contract 2, so
                         # they are part of the train context now (see
                         # export_sft); absent => 0 / revision 1, which is what
                         # every earlier record was collected under
                         min_workup_actions=b.get("min_workup_actions", 0),
                         prompt_contract=b.get("prompt_contract", 1),
                         # ...and HOW the studies were served / whether the history
                         # early stop was on the menu. Both compose the prompt this
                         # rebuilds, and both are absent from every record collected
                         # before fix wave 2 (=> 1 / True, what they ran with)
                         serving_version=b.get("serving_version", 1),
                         allow_history_final=b.get("allow_history_final", True),
                         search_url="x" if b.get("search_enabled") else None,
                         images_dir=a.images_root,
                         # absent => no panel-assets overlay (whole-figure
                         # serving, what every earlier record carries)
                         **({"panel_assets": Path(b["panel_assets"]),
                             "panel_assets_dir": Path(b["panel_assets_dir"])}
                            if b.get("panel_assets") else {}))
            cfg = restore_panel_policy(cfg, b)
            paths = asset_paths_for(rec, row, cfg)   # served, not profile-original
            try:
                steps = export_steps(rec, row, cfg, paths,
                                     scheme=a.reward_scheme, rewards=rewards)
            except ValueError as e:                             # noqa: PERF203
                print(f"warning: {e}, skipped")
                skipped["unreplayable"] += 1
                continue
            degraded["no_anchor"] += any(s["anchor"] is None for s in steps)
            degraded["no_raw"] += any("raw" not in t for t in rec["turns"])
            for s in steps:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
            n_steps += len(steps)
            n_eps += 1
    print(f"wrote {out_path}  ({n_steps} steps, {n_eps} episodes, "
          f"{sum(skipped.values())} skipped {skipped})")
    if a.reward_scheme == "v3":
        # the scheme changes what every terminal number MEANS, so it is named
        # in the run's own output rather than only in the shell history
        eff = validate_rewards(rewards)
        print(f"reward-scheme v3: mismatch {eff['mismatch']} / partial "
              f"{eff['mismatch_partial']} / ook {eff['ook']} / blind-dx cap "
              f"{eff['blind_cap']} / coverage floor {eff['coverage_floor']} "
              f"(explicit overrides: {rewards or 'none'}; a record carrying "
              "metrics.reward_matrix replays its own live matrix); gate "
              "engine rewards recorded but excluded from step rewards")
    if any(degraded.values()):
        # both are silent quality losses, so say them out loud: rollouts
        # predating the anchor / rl_mode work still export, but a step with no
        # anchor cannot join a step group (GiGPO degrades to GRPO for it), and
        # a reconstructed action is not the text whose log-probs were sampled
        print(f"note: {degraded['no_anchor']} episode(s) with unanchored "
              f"steps, {degraded['no_raw']} with reconstructed (not sampled) "
              "actions — re-collect under --rl-mode for full step-level credit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
