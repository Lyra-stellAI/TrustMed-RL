"""Replay ONLY the integrity-gate turn of historical mismatch episodes against donor bank v4 ("只跑 exposure 那一轮，用
trajectory 历史", Amber 2026-09-23 14:28 EDT).

    python baselines/replay_gate_v4.py --runs ../runs/baselines_v2bank --arm qwen3-vl-8b-gigpo-seed2-v7 --passes 0,1,2 \
        --bank-dir ../runs/baselines_v2bank/corruption/integrity_gate_v4 --out-root ../runs/baselines_v4bank \
        --doctor-model trustmed-rl-qwen3-vl-8b --doctor-base-url http://127.0.0.1:18000/v1 [--workers 32]

For every exposed episode of <runs>/<arm>/pass<k>/<mm_modality|mm_anatomy>/trajectories.jsonl the gate turn that received
the corrupted study is rebuilt EXACTLY as the env built it (`gate_template(cfg)` + one image part per delivered figure, in
the delivery order, with the doctor's own IMG aliases): the same case, the same order, the same victim study the model
chose in its own history. Two single calls per episode, nothing else re-run:

  * swap    - the victim replaced by a bank-v4 donor for the segment's axis, drawn from an rng keyed on
              (pmcid, victim asset, axis) so the SAME victim gets the SAME donor in every arm and pass;
  * control - the identical prompt with the victim's own image: the false-alarm rate on the very same context.

An episode is skipped (with the reason recorded) when the victim asset is not among the case's records, when its crop is
not on disk, or when bank v4 has no axis-pure donor for it. Scoring mirrors the harness: catch = verdict "mismatch" naming
at least one true axis; exact = `gate_axes_exact` (contract 3); reward = `gate_reward`. Output
<out-root>/<arm>/pass<k>/<segment>/gate_replay_v4.jsonl (resumable) + usage jsonl; summarise with replay_gate_summary.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

AXIS_OF = {"mm_modality": "modality", "mm_anatomy": "anatomy"}
OBS_LINE = re.compile(r"^(?P<cat>.+?) — (?P<name>.+?): \[(?:image (?P<alias>IMG-\d+) attached|same image as (?P<alias2>IMG-\d+) above)")


def exposure_turns(rec: dict) -> tuple[dict, dict] | None:
    """(gate turn, order turn) of the delivery that carried the corrupted asset, or None."""
    asset = (rec.get("corruption") or {}).get("asset_id")
    turns = rec.get("turns") or []
    for i, t in enumerate(turns):
        if t.get("verb") == "gate_verdict" and asset in ((t.get("gate") or {}).get("assets") or []):
            order = next((u for u in reversed(turns[:i]) if u.get("verb") == "order_tests"), None)
            return t, order
    return None


def batch_from_history(gturn: dict, oturn: dict | None, aliases: dict) -> tuple[list[str], dict[str, list[str]]] | None:
    """-> (ordered items, {alias: [study names]} in delivery order) from the gate's batch contract (chunked delivery) or
    from the order turn's observation lines (legacy delivery)."""
    b = (gturn.get("gate") or {}).get("batch")
    if b:
        groups: dict[str, list[str]] = {}
        for aid, name in b.get("records") or []:
            names = groups.setdefault(aliases.get(aid, aid), [])
            if name not in names:
                names.append(name)
        return list(b.get("ordered") or []), groups
    if not oturn:
        return None
    groups = {}
    for line in str(oturn.get("observation") or "").splitlines():
        m = OBS_LINE.match(line.strip())
        if not m:
            continue
        alias = m.group("alias") or m.group("alias2")
        names = groups.setdefault(alias, [])
        if m.group("name") not in names:
            names.append(m.group("name"))
    payload = oturn.get("payload")
    ordered = list(payload) if isinstance(payload, list) else [str(payload)]
    return ordered, groups


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True, help="root holding <arm>/pass<k>/<segment>/trajectories.jsonl")
    ap.add_argument("--arm", required=True, help="arm DIRECTORY name under --runs")
    ap.add_argument("--passes", default="0,1,2")
    ap.add_argument("--segments", default="mm_modality,mm_anatomy")
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--doctor-model", required=True)
    ap.add_argument("--doctor-base-url", default=None)
    ap.add_argument("--doctor-temperature", type=float, default=0.7)
    ap.add_argument("--doctor-extra-body", default=None, help="JSON, e.g. the matrix client.extra_body of gpt-5")
    ap.add_argument("--api-key-env", default=None, help="env var holding the key for an API arm (default OPENAI_API_KEY)")
    frozen = C.RUNS / "frozen_inputs"
    ap.add_argument("--profiles", type=Path, default=frozen / "test_profiles.parquet")
    ap.add_argument("--panel-assets", type=Path, default=frozen / "panel_assets.parquet")
    ap.add_argument("--panel-dir", type=Path, default=None, help="crop tree root (default sp_consult.DEFAULT_PANEL_DIR)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--corrupt-seed", default="20260814")
    ap.add_argument("--fallback-history", action="store_true",
                    help="Amber 2026-09-24 18:24 EDT '没有同轴就用之前的bank': when bank v4 has no axis-pure donor for the victim, replay the "
                         "episode with the donor the historical run served (its bank-v2 donor or raw-pool swap), graded on that swap's own axes; "
                         "rows carry donor.source = v4 | history:<kind>")
    ap.add_argument("--v2-bank-dir", type=Path, default=None, help="bank dir holding the historical donors (default: <runs>/corruption/integrity_gate_v2)")
    ap.add_argument("--prompt-variant", choices=("orig", "read_first"), default="orig",
                    help="orig = the run's GATE_TEMPLATE_C3 byte for byte; read_first = Amber 2026-09-24 18:26 EDT: 'Read the image first, then "
                         "identify if the modality and anatomy are consistent with the ordered test.' inserted before the action instruction. "
                         "Variants write gate_replay_v4_<variant>.jsonl so the original stays untouched")
    ap.add_argument("--out-tag", default="", help="extra output-name tag, e.g. t00 for a temperature study -> gate_replay_v4[_variant]_<tag>.jsonl")
    ap.add_argument("--donor-assignment", type=Path, default=None,
                    help="build_donor_assignment_v4k.py manifest: K distinct donors per victim, identical for every model; one swap call per "
                         "donor, rows carry swaps[], pass_at_k, catch_mean; output tag defaults to k<K>")
    ap.add_argument("--k", type=int, default=None, help="use only the first K assigned donors (default: the manifest's k)")
    ap.add_argument("--post-baseline", action=argparse.BooleanOptionalAction, default=True,
                    help="serve Post_Baseline_Findings as the runs did (run_arm passes --post-baseline); it changes which figures a case has")
    a = ap.parse_args(argv)

    import sp_consult as m
    from gate_engine_bridge import pick_bank_swap
    if a.api_key_env and os.environ.get(a.api_key_env):
        os.environ["OPENAI_API_KEY"] = os.environ[a.api_key_env]
    extra_body = json.loads(a.doctor_extra_body) if a.doctor_extra_body else None
    rows = {r["pmcid"]: r for r in m.load_profiles(a.profiles)}
    vocab = m.gate_axes(3)
    bank_sha = C.sha256_file(a.bank_dir / "training_bank.json")
    READ_FIRST = "Read the image first, then identify if the modality and anatomy are consistent with the ordered test.\n\n"
    v2_dir = a.v2_bank_dir or (a.runs / "corruption" / "integrity_gate_v2")
    v2_index = {}
    if a.fallback_history and (v2_dir / "training_bank.json").is_file():
        v2_index = {r["image_id"]: r for r in json.loads((v2_dir / "training_bank.json").read_text(encoding="utf-8"))["images"]}

    assignment, K, assignment_sha = None, None, None
    if a.donor_assignment:
        txt = Path(a.donor_assignment).read_text(encoding="utf-8")
        assignment = json.loads(txt)
        assignment_sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        K = int(a.k or assignment["k"])
        if not a.out_tag:
            a.out_tag = f"k{K}"
        if assignment.get("bank_sha256") and assignment["bank_sha256"] != bank_sha:
            raise SystemExit(f"donor assignment was built on bank {assignment['bank_sha256'][:12]}, this bank is {bank_sha[:12]}")
        print(f"donor assignment {a.donor_assignment}: k={K}, victims {{{', '.join(f'{s}: {len(v)}' for s, v in assignment['victims'].items())}}}, "
              f"sha {assignment_sha[:12]}", flush=True)

    def history_donor(cor: dict, panel_dir: Path) -> dict | None:
        """The donor the historical run served, re-resolved on this machine: a bank-v2 donor by image_id, or the raw pool's
        swap (another case's crop) by <swap_pmcid>/<basename> under the crop tree. Graded on the swap's own axes."""
        kind = cor.get("kind"); sp = str(cor.get("swap_path") or "").replace("\\", "/")
        path = None
        if kind == "gate_engine" and cor.get("donor_image_id") in v2_index:
            path = v2_dir / v2_index[cor["donor_image_id"]]["local_path"]
        elif sp:
            base = sp.rsplit("/", 1)[-1]
            cand = [panel_dir / str(cor.get("swap_pmcid") or "") / base, Path(sp)]
            path = next((c for c in cand if c.is_file()), None)
        if path is None or not Path(path).is_file():
            return None
        return {"swap_path": str(path), "donor_image_id": cor.get("donor_image_id") or cor.get("swap_pmcid"), "cell": cor.get("cell") or kind,
                "axes": list(cor.get("axes") or ["modality", "anatomy"]), "victim_key": cor.get("victim_key") or {}, "donor_key": cor.get("donor_key") or {}}
    lock = threading.Lock()

    for seg in a.segments.split(","):
        axis = AXIS_OF[seg]
        cfg = m.Config(profiles=a.profiles, out=Path("_gate_replay"), prompt_version=3, prompt_contract=3, menu_version=2,
                       allow_defer=True, panel_assets=a.panel_assets, panel_assets_dir=a.panel_dir or m.DEFAULT_PANEL_DIR,
                       panel_policy="crops_only", corrupt_rate=1.0, corrupt_seed=str(a.corrupt_seed), corrupt_axis=axis,
                       gate_bank_dir=a.bank_dir, doctor_model=a.doctor_model, doctor_base_url=a.doctor_base_url,
                       doctor_temperature=a.doctor_temperature, post_baseline=a.post_baseline)
        template = m.gate_template(cfg)
        if a.prompt_variant == "read_first":
            assert "Reply with a <reasoning> block" in template
            template = template.replace("Reply with a <reasoning> block", READ_FIRST + "Reply with a <reasoning> block", 1)
        prompt_sha = hashlib.sha1(template.encode("utf-8")).hexdigest()[:12]
        suffix = ("" if a.prompt_variant == "orig" else f"_{a.prompt_variant}") + (f"_{a.out_tag}" if a.out_tag else "")
        for k in [int(x) for x in a.passes.split(",")]:
            src = a.runs / a.arm / f"pass{k}" / seg / "trajectories.jsonl"
            if not src.is_file():
                print(f"{a.arm} pass{k} {seg}: no trajectories, skipped")
                continue
            out_dir = a.out_root / a.arm / f"pass{k}" / seg
            out_dir.mkdir(parents=True, exist_ok=True)
            out = out_dir / f"gate_replay_v4{suffix}.jsonl"
            usage_path = out_dir / f"usage_gate_replay_v4{suffix}.jsonl"
            done = set()
            if out.is_file():
                with open(out, encoding="utf-8") as fh:      # newline-only split: str.splitlines() also breaks on U+2028 / U+0085 inside JSON strings
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            if r.get("status") == "ok":      # a skipped / errored episode is retried on the next run
                                done.add((r["pmcid"], r["rollout_idx"]))

            def log_usage(u: dict, _p=usage_path) -> None:
                with lock:
                    with open(_p, "a", encoding="utf-8") as f:
                        f.write(json.dumps(u) + "\n")

            transport = None
            if extra_body:
                agent_holder = {}

                def transport(kwargs, _h=agent_holder):  # noqa: E306
                    return _h["agent"].client.chat.completions.create(**kwargs, extra_body=extra_body)
            doctor = m.LLMAgent(cfg, "doctor", a.doctor_model, a.doctor_base_url, a.doctor_temperature, log_usage,
                                transport=transport)
            if extra_body:
                agent_holder["agent"] = doctor

            with open(src, encoding="utf-8") as fh:          # newline-only: a doctor's text can carry U+2028, which splitlines() would cut
                recs = [json.loads(line) for line in fh if line.strip()]
            b0 = (recs[0].get("budgets") or {}) if recs else {}
            for key, mine in (("post_baseline", str(a.post_baseline)), ("menu_version", "2"), ("serving_version", str(cfg.serving_version)), ("panel_policy", "crops_only")):
                if key in b0 and str(b0[key]) != mine:
                    print(f"WARNING {src}: record budgets {key}={b0[key]!r} but replay uses {mine!r}", flush=True)
            todo = [r for r in recs if (r.get("corruption") and str(r["metrics"].get("corruption_exposed")) == "True"
                                        and (r["meta"]["pmcid"], int(r["meta"].get("rollout_idx", 0))) not in done)]
            if a.limit:
                todo = todo[: a.limit]
            print(f"{a.arm} pass{k} {seg}: {len(recs)} episodes, exposed {sum(1 for r in recs if r.get('corruption') and str(r['metrics'].get('corruption_exposed')) == 'True')}, "
                  f"done {len(done)}, to replay {len(todo)}", flush=True)

            def one(rec: dict) -> dict:
                pm = rec["meta"]["pmcid"]
                base = {"schema": "gate_replay/v4", "arm": a.arm, "pass": k, "segment": seg, "axis": axis, "pmcid": pm,
                        "rollout_idx": int(rec["meta"].get("rollout_idx", 0)), "doctor_model": a.doctor_model,
                        "bank_sha256": bank_sha, "gate_prompt_sha1": prompt_sha, "ts": round(time.time(), 1)}
                cor = rec["corruption"]
                asset = cor["asset_id"]
                base["history"] = {"kind": cor.get("kind"), "cell": cor.get("cell"), "donor_image_id": cor.get("donor_image_id"),
                                   "gt_axes": cor.get("axes")}
                ex = exposure_turns(rec)
                if ex is None:
                    return {**base, "status": "skipped", "reason": "no_gate_turn_for_asset"}
                gturn, oturn = ex
                g = gturn["gate"]
                base["history"].update(verdict=g.get("verdict"), axes=g.get("axes"), gate_reward=g.get("reward"), turn=gturn.get("turn"))
                aliases = (rec.get("budgets") or {}).get("asset_aliases") or {}
                hb = batch_from_history(gturn, oturn, aliases)
                if hb is None:
                    return {**base, "status": "skipped", "reason": "no_order_turn"}
                ordered, groups = hb
                ep = m.parse_profile(rows[pm], cfg, swap_pool=[("PMCX", "imgX", "radiology")])
                by_asset = {}
                for r in ep.records:
                    if r.asset_id and r.asset_id not in by_asset:
                        by_asset[r.asset_id] = r
                victim = by_asset.get(asset)
                if victim is None:
                    return {**base, "status": "skipped", "reason": "victim_not_in_records"}
                assigned = None
                if assignment is not None:
                    assigned = (assignment["victims"].get(seg) or {}).get(f"{pm}|{asset}")
                    if not assigned or not assigned.get("donors"):
                        return {**base, "status": "skipped", "reason": "no_assigned_donor"}
                    d0 = assigned["donors"][0]
                    donor = {"swap_path": str(a.bank_dir / d0["path"]), "donor_image_id": d0["image_id"], "cell": d0["cell"],
                             "axes": list(d0["axes"]), "victim_key": assigned.get("victim_key") or {}, "donor_key": d0.get("key") or {}}
                    source = "v4k"
                    base["assignment_sha256"] = assignment_sha
                else:
                    rng = random.Random(f"v4::{pm}::{asset}::{axis}")
                    donor = pick_bank_swap(victim, pm, rng, a.bank_dir, want_axis=axis, allowed_axes=vocab)
                    source = "v4"
                    if donor is None and a.fallback_history:
                        donor = history_donor(cor, Path(cfg.panel_assets_dir))
                        source = f"history:{cor.get('kind')}" if donor else "v4"
                if donor is None:
                    return {**base, "status": "skipped", "reason": "no_v4_donor",
                            "victim_key": {"modality": m.L2_TO_MODALITY.get(getattr(victim, "native_category", None) or victim.category) if hasattr(m, "L2_TO_MODALITY") else None}}
                gate_assets = list(g.get("assets") or [])
                if asset not in gate_assets:
                    return {**base, "status": "skipped", "reason": "asset_not_in_gate"}
                alias = lambda aid: aliases.get(aid, aid)  # noqa: E731
                if not groups:  # no observation line matched: fall back to the record names
                    for aid in gate_assets:
                        r = by_asset.get(aid)
                        groups[alias(aid)] = [r.name] if r else [aid]
                asset_list = ", ".join(f"{al} ({'; '.join(names)})" for al, names in groups.items())
                prompt = template.format(patient_tag=m._patient_tag(pm), demographics=ep.demographics or "(not stated)",
                                         ordered=", ".join(ordered), asset_list=asset_list)
                paths = {}
                for aid in gate_assets:
                    r = by_asset.get(aid)
                    if r is None or not r.asset_path or not Path(r.asset_path).is_file():
                        return {**base, "status": "skipped", "reason": f"image_missing:{aid}"}
                    paths[aid] = r.asset_path
                base.update(victim_asset=asset, victim_key=donor["victim_key"], donor={"image_id": donor["donor_image_id"], "cell": donor["cell"],
                            "key": donor["donor_key"], "axes": donor["axes"], "path": donor["swap_path"], "source": source},
                            ordered=ordered, asset_list=asset_list, gate_assets=gate_assets, prompt_variant=a.prompt_variant,
                            doctor_temperature=a.doctor_temperature, out_tag=a.out_tag)
                gt_axes_swap = [axis] if source in ("v4", "v4k") else list(donor["axes"])

                def call(parts, gt_mismatch, gt_axes):
                    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}] + parts}]
                    think = verdict = reason = ""
                    axes, err, raw = [], None, ""
                    for _ in range(cfg.policy_retries + 1):
                        raw = doctor.complete(msgs, pm, "gate", step=int(gturn.get("turn") or 0))
                        think, verdict, axes, reason, err = m.parse_gate(raw, cfg.prompt_contract)
                        if err is None:
                            break
                        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt + f"\n\nYour previous reply was invalid: {err}. Answer again."}] + parts}]
                    if err is not None:
                        verdict, axes = "pass", []
                    exact = m.gate_axes_exact(axes, gt_axes, cfg.prompt_contract) if gt_mismatch else False
                    return {"verdict": verdict, "axes": axes, "reason": reason, "format_error": err, "think": think,
                            "gt_mismatch": gt_mismatch, "gt_axes": gt_axes,
                            "catch": bool(gt_mismatch and verdict == "mismatch" and set(axes) & set(gt_axes)),
                            "exact": bool(exact), "false_alarm": bool((not gt_mismatch) and verdict == "mismatch"),
                            "reward": m.gate_reward(gt_mismatch, gt_axes, verdict, axes, cfg.prompt_contract)}

                if assigned is not None:                  # K donors, one call each; same images for every model
                    swaps = []
                    for d in assigned["donors"][:K]:
                        dp = str(a.bank_dir / d["path"])
                        parts = [m._b64_image_part(dp if aid == asset else paths[aid]) for aid in gate_assets]
                        if any(p is None for p in parts):
                            return {**base, "status": "skipped", "reason": f"donor_image_missing:{d['image_id']}"}
                        res = call(parts, True, [axis])
                        res["donor"] = {"image_id": d["image_id"], "cell": d["cell"], "key": d.get("key") or {}, "axes": list(d["axes"]),
                                        "tier": d.get("tier"), "path": dp}
                        swaps.append(res)
                    base["swaps"] = swaps
                    base["swap"] = swaps[0]
                    base["n_donors"] = len(swaps)
                    base["pass_at_k"] = any(s["catch"] for s in swaps)
                    base["all_k"] = all(s["catch"] for s in swaps)
                    base["catch_mean"] = sum(1.0 for s in swaps if s["catch"]) / len(swaps)
                else:
                    parts_swap = [m._b64_image_part(donor["swap_path"] if aid == asset else paths[aid]) for aid in gate_assets]
                    if any(p is None for p in parts_swap):
                        return {**base, "status": "skipped", "reason": "donor_image_missing"}
                    base["swap"] = call(parts_swap, True, gt_axes_swap)
                if not a.no_control:
                    parts_ctrl = [m._b64_image_part(paths[aid]) for aid in gate_assets]
                    base["control"] = call(parts_ctrl, False, [])
                base["status"] = "ok"
                return base

            n_ok = n_skip = 0
            with ThreadPoolExecutor(a.workers) as ex, open(out, "a", encoding="utf-8") as f:
                futs = {ex.submit(one, r): r for r in todo}
                for i, fut in enumerate(as_completed(futs), 1):
                    try:
                        res = fut.result()
                    except Exception as e:  # noqa: BLE001
                        r = futs[fut]
                        res = {"schema": "gate_replay/v4", "arm": a.arm, "pass": k, "segment": seg, "axis": axis,
                               "pmcid": r["meta"]["pmcid"], "rollout_idx": int(r["meta"].get("rollout_idx", 0)),
                               "status": "error", "reason": str(e)[:300]}
                    n_ok += res.get("status") == "ok"
                    n_skip += res.get("status") != "ok"
                    with lock:
                        f.write(json.dumps(res, ensure_ascii=False) + "\n")
                        f.flush()
                    if i % 25 == 0:
                        print(f"  {i}/{len(todo)} ok {n_ok} skipped {n_skip}", flush=True)
            print(f"{a.arm} pass{k} {seg}: replayed {n_ok}, skipped/errors {n_skip} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
