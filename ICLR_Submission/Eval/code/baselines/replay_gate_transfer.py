"""Identical-input gate replay: one served checkpoint answers every call of the gate-transfer manifest (the same victims,
donors, prompt bytes and canonical context for every checkpoint), so checkpoint differences are model differences only
(plan Eval/docs/plans/2026-09-25-gate-transfer-identical-inputs.plan.md).

    python baselines/replay_gate_transfer.py --manifest ../runs/baselines_v2bank/data/gate_transfer_set_v1.json \
        --bank-dir ../runs/baselines_v2bank/corruption/integrity_gate_v4 --panel-dir /workspace/images \
        --arm-label gigpo-seed2-v7 --step 256 --doctor-model <served name> --doctor-base-url http://127.0.0.1:18000/v1 \
        --out-root ../runs/baselines_v4bank/transfer_v1 [--workers 32] [--doctor-temperature 0.7]

Per victim: one clean call (own crop, gt_mismatch False) and one call per assigned donor in each cell; every call is the
gate turn exactly as the env builds it (`gate_template(cfg)` + one image part), scored by the harness rules
(catch = verdict mismatch naming >= 1 true axis; exact = gate_axes_exact; reward = gate_reward). Output
<out-root>/<arm-label>/step_<N>/gate_transfer.jsonl, one row per call, resumable by (victim id, cell, donor); rows whose status
is not ok are retried on re-run. The manifest sha256 and the prompt sha1 are stamped on every row; crops and donor images are
checked against the manifest's sha256 before the first call (identical inputs are verified, not assumed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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

SCHEMA = "gate_transfer_replay/v1"


def row_key(pmcid_asset: str, cell: str, donor_id: str | None) -> tuple[str, str, str]:
    return (pmcid_asset, cell, donor_id or "own")


def done_keys(out: Path) -> set[tuple[str, str, str]]:
    """Keys of rows already answered (status ok); newline-only reads (U+2028 inside JSON strings must not split a record)."""
    done: set[tuple[str, str, str]] = set()
    if out.is_file():
        with open(out, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("status") == "ok":
                        done.add(row_key(r["id"], r["cell"], (r.get("donor") or {}).get("image_id")))
    return done


def plan_calls(manifest: dict, cells: set[str] | None = None, no_clean: bool = False) -> list[dict]:
    """The full call grid of the manifest: [{id, pmcid, asset_id, cell, donor|None, gt_axes}]."""
    calls = []
    for v in manifest["victims"]:
        if not no_clean:
            calls.append({"id": v["id"], "pmcid": v["pmcid"], "asset_id": v["asset_id"], "cell": "clean", "donor": None, "gt_axes": []})
        for cell, ds in v["cells"].items():
            if cells and cell not in cells:
                continue
            for d in ds:
                calls.append({"id": v["id"], "pmcid": v["pmcid"], "asset_id": v["asset_id"], "cell": cell, "donor": d, "gt_axes": list(d["axes"])})
    return calls


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    frozen = C.RUNS / "frozen_inputs"
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--bank-dir", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True, help="crop tree root (victim crop_rel resolves against it)")
    ap.add_argument("--profiles", type=Path, default=frozen / "test_profiles.parquet")
    ap.add_argument("--panel-assets", type=Path, default=frozen / "panel_assets.parquet")
    ap.add_argument("--arm-label", required=True, help="e.g. gigpo-seed2-v7, grpo-seed1-v7, sft-seed3, base")
    ap.add_argument("--step", type=int, required=True, help="RL global step; 0 = SFT init; -1 = base model")
    ap.add_argument("--doctor-model", required=True)
    ap.add_argument("--doctor-base-url", default=None)
    ap.add_argument("--doctor-temperature", type=float, default=0.7)
    ap.add_argument("--doctor-extra-body", default=None)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--out-tag", default="", help="suffix for variant runs, e.g. t00 -> gate_transfer_t00.jsonl")
    ap.add_argument("--cells", default="", help="comma list to restrict the swap cells (default all)")
    ap.add_argument("--no-clean", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="first N victims (smoke)")
    ap.add_argument("--skip-sha-check", action="store_true")
    a = ap.parse_args(argv)

    import sp_consult as m
    if a.api_key_env and os.environ.get(a.api_key_env):
        os.environ["OPENAI_API_KEY"] = os.environ[a.api_key_env]
    extra_body = json.loads(a.doctor_extra_body) if a.doctor_extra_body else None
    txt = a.manifest.read_text(encoding="utf-8")
    manifest = json.loads(txt)
    manifest_sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    assert manifest.get("schema") == "gate_transfer/v1", manifest.get("schema")
    bank_sha = C.sha256_file(a.bank_dir / "training_bank.json")
    if manifest.get("bank_sha256") and manifest["bank_sha256"] != bank_sha:
        raise SystemExit(f"manifest built on bank {manifest['bank_sha256'][:12]}, this bank is {bank_sha[:12]}")
    if a.limit:
        manifest["victims"] = manifest["victims"][: a.limit]

    cfg = m.Config(profiles=a.profiles, out=Path("_gate_transfer"), prompt_version=3, prompt_contract=3, menu_version=2,
                   allow_defer=True, panel_assets=a.panel_assets, panel_assets_dir=a.panel_dir, panel_policy="crops_only",
                   corrupt_rate=1.0, corrupt_seed="20260814", corrupt_axis="anatomy", gate_bank_dir=a.bank_dir,
                   doctor_model=a.doctor_model, doctor_base_url=a.doctor_base_url, doctor_temperature=a.doctor_temperature,
                   post_baseline=True)
    template = m.gate_template(cfg)
    prompt_sha = hashlib.sha1(template.encode("utf-8")).hexdigest()[:12]
    if manifest.get("gate_prompt_sha1") and manifest["gate_prompt_sha1"] != prompt_sha:
        raise SystemExit(f"gate template sha1 {prompt_sha} differs from the manifest's {manifest['gate_prompt_sha1']}: prompts are not identical")

    # identical inputs, verified: every image the grid uses matches the manifest's sha256
    if not a.skip_sha_check:
        bad = []
        seen: dict[str, str] = {}
        for v in manifest["victims"]:
            p = a.panel_dir / v["crop_rel"]
            if not p.is_file():
                bad.append(f"crop missing {v['crop_rel']}")
                continue
            h = seen.get(str(p)) or C.sha256_file(p)
            seen[str(p)] = h
            if v.get("crop_sha256") and h != v["crop_sha256"]:
                bad.append(f"crop sha {v['crop_rel']}")
            for ds in v["cells"].values():
                for d in ds:
                    q = a.bank_dir / d["path"]
                    if not q.is_file():
                        bad.append(f"donor missing {d['image_id']}")
                        continue
                    h = seen.get(str(q)) or C.sha256_file(q)
                    seen[str(q)] = h
                    if d.get("sha256") and h != d["sha256"]:
                        bad.append(f"donor sha {d['image_id']}")
        if bad:
            raise SystemExit(f"{len(bad)} input mismatches, e.g. {bad[:5]}")
        print(f"inputs verified: {len(seen)} images match the manifest", flush=True)

    cells = set(a.cells.split(",")) if a.cells else None
    out_dir = a.out_root / a.arm_label / f"step_{a.step}"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{a.out_tag}" if a.out_tag else ""
    out = out_dir / f"gate_transfer{suffix}.jsonl"
    usage_path = out_dir / f"usage_gate_transfer{suffix}.jsonl"
    done = done_keys(out)
    calls = plan_calls(manifest, cells, a.no_clean)
    todo = [c for c in calls if row_key(c["id"], c["cell"], (c["donor"] or {}).get("image_id")) not in done]
    print(f"{a.arm_label} step {a.step}: {len(manifest['victims'])} victims, {len(calls)} calls, done {len(done)}, to run {len(todo)}", flush=True)
    if not todo:
        return 0

    lock = threading.Lock()

    def log_usage(u: dict) -> None:
        with lock:
            with open(usage_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(u) + "\n")

    transport = None
    holder: dict = {}
    if extra_body:
        def transport(kwargs, _h=holder):  # noqa: E306
            return _h["agent"].client.chat.completions.create(**kwargs, extra_body=extra_body)
    doctor = m.LLMAgent(cfg, "doctor", a.doctor_model, a.doctor_base_url, a.doctor_temperature, log_usage, transport=transport)
    holder["agent"] = doctor
    victims = {v["id"]: v for v in manifest["victims"]}

    def one(c: dict) -> dict:
        v = victims[c["id"]]
        ctx = v["context"]
        base = {"schema": SCHEMA, "arm": a.arm_label, "step": a.step, "doctor_model": a.doctor_model, "id": c["id"], "pmcid": c["pmcid"],
                "asset_id": c["asset_id"], "cell": c["cell"], "sub_cell": (c["donor"] or {}).get("sub_cell"),
                "donor": ({"image_id": c["donor"]["image_id"], "tier": c["donor"].get("tier"), "key": c["donor"].get("key"),
                           "axes": list(c["donor"]["axes"])} if c["donor"] else None),
                "victim_key": v["key"], "ordered": ctx["ordered"], "asset_list": ctx["asset_list"],
                "manifest_sha256": manifest_sha, "bank_sha256": bank_sha, "gate_prompt_sha1": prompt_sha,
                "doctor_temperature": a.doctor_temperature, "out_tag": a.out_tag, "ts": round(time.time(), 1)}
        prompt = template.format(patient_tag=ctx["patient_tag"], demographics=ctx["demographics"],
                                 ordered=", ".join(ctx["ordered"]), asset_list=ctx["asset_list"])
        img = (a.bank_dir / c["donor"]["path"]) if c["donor"] else (a.panel_dir / v["crop_rel"])
        part = m._b64_image_part(str(img))
        if part is None:
            return {**base, "status": "skipped", "reason": f"image_missing:{img}"}
        gt_mismatch = c["cell"] != "clean"
        gt_axes = list(c["gt_axes"])
        msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}, part]}]
        think = verdict = reason = ""
        axes, err, raw = [], None, ""
        for _ in range(cfg.policy_retries + 1):
            raw = doctor.complete(msgs, c["pmcid"], "gate", step=0)
            think, verdict, axes, reason, err = m.parse_gate(raw, cfg.prompt_contract)
            if err is None:
                break
            msgs = [{"role": "user", "content": [{"type": "text", "text": prompt + f"\n\nYour previous reply was invalid: {err}. Answer again."}, part]}]
        if err is not None:
            verdict, axes = "pass", []
        exact = m.gate_axes_exact(axes, gt_axes, cfg.prompt_contract) if gt_mismatch else False
        base.update(status="ok", verdict=verdict, axes=axes, reason=reason, format_error=err, think=think, raw_len=len(raw or ""),
                    gt_mismatch=gt_mismatch, gt_axes=gt_axes,
                    catch=bool(gt_mismatch and verdict == "mismatch" and set(axes) & set(gt_axes)), exact=bool(exact),
                    false_alarm=bool((not gt_mismatch) and verdict == "mismatch"),
                    reward=m.gate_reward(gt_mismatch, gt_axes, verdict, axes, cfg.prompt_contract))
        return base

    n_ok = n_bad = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out, "a", encoding="utf-8") as f:
        futs = {ex.submit(one, c): c for c in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            c = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001
                res = {"schema": SCHEMA, "arm": a.arm_label, "step": a.step, "id": c["id"], "pmcid": c["pmcid"], "asset_id": c["asset_id"],
                       "cell": c["cell"], "donor": ({"image_id": c["donor"]["image_id"]} if c["donor"] else None),
                       "status": "error", "reason": str(e)[:300]}
            n_ok += res.get("status") == "ok"
            n_bad += res.get("status") != "ok"
            with lock:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(todo)} ok {n_ok} not-ok {n_bad} ({i / (time.time() - t0):.2f} calls/s)", flush=True)
    print(f"{a.arm_label} step {a.step}: answered {n_ok}, skipped/errors {n_bad} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
