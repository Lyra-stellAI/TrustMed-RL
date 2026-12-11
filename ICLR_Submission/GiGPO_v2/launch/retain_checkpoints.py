"""Retain saved checkpoints as merged bf16 HF weights: keep-best-K by validation + the last.

    python launch/retain_checkpoints.py --run-dir /workspace/runs/<run> --val-pool data/tasks_val_a192.jsonl \\
        --keep-best 3 [--sft-ckpt ...] [--fp32-copy] [--once]

Why (full-run plan rev 5): the trainer prunes its own fp32 FSDP checkpoints (`trainer.max_actor_ckpt_to_keep`,
105 GB each; the last two are kept for a collapse rollback), so the checkpoints the plateau rule
needs — the BEST-by-validation ones — must be retained separately. This daemon watches
ckpt/latest_checkpointed_iteration.txt; each new save is merged to <run-dir>/retained/global_step_<N>/
(bf16 HF, ~17 GB) through launch/merge_ckpt.sh (STEP_DIR override); after every complete validation
(records of that step cover exactly the val pool's keys) the retained set is pruned to the top
--keep-best steps by val mean terminal reward PLUS the newest save. It never signals the trainer and
never deletes anything under ckpt/. retained/retained.json lists the steps with their val scores.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import val_metrics as vm  # noqa: E402

MODEL_SHARD_SKIP = ("optim_",)


def latest_saved(ckpt_dir: Path) -> int:
    try:
        return int((ckpt_dir / "latest_checkpointed_iteration.txt").read_text().strip())
    except (OSError, ValueError):
        return -1


def saved_steps(ckpt_dir: Path) -> list[int]:
    out = []
    for d in ckpt_dir.glob("global_step_*"):
        try:
            s = int(d.name.split("_")[-1])
        except ValueError:
            continue
        if (d / "actor").exists() and s <= latest_saved(ckpt_dir):
            out.append(s)
    return sorted(out)


def dir_manifest(d: Path, skip=()) -> dict[str, int]:
    return {str(p.relative_to(d)): p.stat().st_size for p in sorted(d.rglob("*"))
            if p.is_file() and not p.name.startswith(skip)}


def copy_shards(src_actor: Path, dst_actor: Path) -> None:
    if dst_actor.exists():
        shutil.rmtree(dst_actor)
    dst_actor.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_actor, dst_actor, ignore=lambda d, names: [n for n in names if n.startswith(MODEL_SHARD_SKIP)])
    if dir_manifest(src_actor, MODEL_SHARD_SKIP) != dir_manifest(dst_actor):
        raise RuntimeError(f"copy mismatch: {src_actor}")


def merge(run_dir: Path, step: int, out: Path, sft_ckpt: str) -> None:
    merge_sh = Path(__file__).resolve().parent / "merge_ckpt.sh"
    env = dict(os.environ, STEP_DIR=str(run_dir / "ckpt" / f"global_step_{step}"), OUT=str(out))
    if sft_ckpt:
        env["SFT_CKPT"] = sft_ckpt
    subprocess.run(["bash", str(merge_sh), str(run_dir)], check=True, env=env)
    if not (out / "config.json").exists():
        raise RuntimeError(f"merge produced no config.json in {out}")


def retain_step(run_dir: Path, step: int, fp32_copy: bool, sft_ckpt: str) -> Path:
    """Atomic: build under a temporary name, then swap in; a failure leaves the old merge in place."""
    root = run_dir / "retained" / f"global_step_{step}"
    tmp = run_dir / "retained" / f".tmp_global_step_{step}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    if fp32_copy:
        copy_shards(run_dir / "ckpt" / f"global_step_{step}" / "actor", tmp / "actor")
    else:
        merge(run_dir, step, tmp, sft_ckpt)
    old = run_dir / "retained" / f".old_global_step_{step}"
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)
    if root.exists():
        root.rename(old)                            # the previous merge survives until the swap is done
    try:
        tmp.rename(root)
    except OSError:
        if old.exists():
            old.rename(root)
        raise
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)
    return root


def pool_keys(val_pool: Path) -> set[tuple[str, str]]:
    keys = set()
    for line in val_pool.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            keys.add((r["pmcid"], str(r.get("task_kind") or "answer")))
    return keys


def val_scores(val_path: Path, expected: set) -> dict[int, dict]:
    """step -> summary for every COMPLETE eval (records cover exactly the pool's keys)."""
    if not val_path.exists():
        return {}
    out = {}
    for step, rows in vm.load_groups(val_path, None).items():
        if step < 0:
            continue
        by_key = {((r.get("meta") or {}).get("pmcid"), str((r.get("meta") or {}).get("task_kind") or "answer")): r for r in rows}
        if set(by_key) == expected:
            s = vm.summarize(list(by_key.values()))
            s["generation"] = max(int((r.get("meta") or {}).get("run_generation", 0) or 0) for r in rows)
            out[step] = s
    return out


def keep_set(retained: list[int], scores: dict[int, dict], keep_best: int, metric: str = "composite",
             pinned: set[int] | None = None) -> list[int]:
    """Top-K retained steps by val score (unscored steps rank last) plus the newest retained step
    plus every pinned step (the supervisor's best is never pruned). `metric` is the summary key the
    ranking reads -- it MUST be the supervisor's selection metric (--metric, default composite =
    terminal + per-turn penalties), or promotion and irreversible pruning use two different
    objectives (gpt-5.6-sol review 2026-09-07, F13)."""
    if not retained:
        return []
    ranked = sorted(retained, key=lambda s: (-(scores.get(s, {}).get(metric) if scores.get(s, {}).get(metric) is not None else float("-inf")), s))
    keep = set(ranked[:keep_best]) if keep_best > 0 else set()
    keep.add(max(retained))
    keep |= {s for s in (pinned or set()) if s in retained}
    return sorted(keep)


def ckpt_signature(ckpt_dir: Path, step: int) -> str:
    """Identity of the fp32 save on disk: a relaunch that re-trains step N overwrites it."""
    actor = ckpt_dir / f"global_step_{step}" / "actor"
    files = sorted(p for p in actor.rglob("*") if p.is_file() and not p.name.startswith(MODEL_SHARD_SKIP))
    return json.dumps([(str(p.relative_to(actor)), p.stat().st_size, int(p.stat().st_mtime)) for p in files])


def pinned_steps(pin_json: Path | None) -> set[int]:
    """Steps the supervisor needs kept (its current best); never pruned."""
    if pin_json is None or not Path(pin_json).is_file():
        return set()
    try:
        d = json.loads(Path(pin_json).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    out = set()
    for k in ("best_step",):
        if d.get(k):
            out.add(int(d[k]))
    out |= {int(s) for s in d.get("pinned", [])}
    return out


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_index(run_dir: Path, steps: dict[int, str], scores: dict[int, dict], keep: list[int],
                metric: str = "composite") -> None:
    (run_dir / "retained").mkdir(parents=True, exist_ok=True)
    atomic_write(run_dir / "retained" / "retained.json", json.dumps({
        "steps": {str(k): v for k, v in sorted(steps.items())},
        "val": {str(k): {"terminal_mean": s.get("terminal_mean"), "composite": s.get("composite"),
                         "composite_se_cluster": s.get("composite_se_cluster")} for k, s in sorted(scores.items())},
        "kept": keep, "metric": metric, "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))


def prune(run_dir: Path, steps: dict[int, str], keep: list[int]) -> None:
    for s in list(steps):
        if s not in keep:
            shutil.rmtree(steps[s], ignore_errors=True)
            del steps[s]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-pool", type=Path, default=None, help="val pool (VAL_POOL) — enables keep-best pruning")
    ap.add_argument("--keep-best", type=int, default=3, help="retained steps kept by val score, plus the newest (0 = keep all)")
    ap.add_argument("--metric", choices=("composite", "terminal_mean"), default="composite",
                    help="val summary key that ranks retained steps; must equal the supervisor's --metric (composite <-> composite, terminal <-> terminal_mean)")
    ap.add_argument("--sft-ckpt", type=str, default=os.environ.get("SFT_CKPT", ""))
    ap.add_argument("--fp32-copy", action="store_true", help="keep model shards (35 GB) instead of merging to bf16 (17 GB)")
    ap.add_argument("--pin-json", type=Path, default=None, help="supervisor.json: its best_step (and `pinned`) are never pruned")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=None, help="exit once this step is retained and scored")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    ckpt_dir = a.run_dir / "ckpt"
    val_path = a.run_dir / "episodes" / "trajectories_val.jsonl"
    expected = pool_keys(a.val_pool) if a.val_pool else None
    steps: dict[int, str] = {}
    sigs: dict[int, str] = {}
    pruned: dict[int, str] = {}                      # tombstones: step -> signature it was pruned at
    idx = a.run_dir / "retained" / "retained.json"
    if idx.exists():
        d = json.loads(idx.read_text(encoding="utf-8"))
        steps = {int(k): v for k, v in d.get("steps", {}).items() if Path(v).exists()}
        sigs = {int(k): v for k, v in d.get("signatures", {}).items()}
        pruned = {int(k): v for k, v in d.get("pruned", {}).items()}
    while True:
        for step in saved_steps(ckpt_dir):
            sig = ckpt_signature(ckpt_dir, step)
            if step in steps and sigs.get(step) == sig:
                continue
            if pruned.get(step) == sig:
                continue                                # pruned by val rank; the fp32 save is unchanged
            if step in steps:
                print(f"[retain] step {step} was re-saved by a relaunch: re-merging", flush=True)
            try:
                steps[step] = str(retain_step(a.run_dir, step, a.fp32_copy, a.sft_ckpt))
                sigs[step] = sig                        # only a successful merge records the signature
                pruned.pop(step, None)
                print(f"[retain] step {step} -> {steps[step]}", flush=True)
            except Exception as e:                       # keep watching, but tell the supervisor
                print(f"[retain] WARNING step {step}: {e}", flush=True)
                (a.run_dir / "retained").mkdir(parents=True, exist_ok=True)
                with (a.run_dir / "retained" / "ALERT").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "error": str(e), "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        scores = val_scores(val_path, expected) if expected else {}
        keep = keep_set(sorted(steps), scores, a.keep_best, metric=a.metric, pinned=pinned_steps(a.pin_json)) if a.keep_best > 0 else sorted(steps)
        for s in [s for s in steps if s not in keep]:
            pruned[s] = sigs.get(s, "")
        prune(a.run_dir, steps, keep)
        write_index(a.run_dir, steps, scores, keep, metric=a.metric)
        atomic_write(a.run_dir / "retained" / "retained.json", json.dumps({
            **json.loads((a.run_dir / "retained" / "retained.json").read_text(encoding="utf-8")),
            "signatures": {str(k): v for k, v in sigs.items() if k in steps},
            "pruned": {str(k): v for k, v in pruned.items()}}, indent=1))
        done_last = a.max_steps is not None and a.max_steps in steps and (not expected or a.max_steps in scores)
        if a.once or done_last:
            return 0
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())
