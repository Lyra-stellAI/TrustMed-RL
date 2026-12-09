"""Run-archive manifest: WHAT a training run must leave behind, with sha256s, and the verifier that a
destroy gate trusts (2026-09-08; the six full256 runs lost their actor shards and advantages.jsonl
because the push list was hand-maintained -- the list now lives here and is tested).

    python tools/archive_manifest.py build  --run-dir <run> [--tier a|ab|abc] [--out <run>/archive/manifest.json]
    python tools/archive_manifest.py verify --manifest <manifest.json> --root <dir>       # local copy
    python tools/archive_manifest.py verify-hf --manifest <manifest.json> --repo <org/name>   # HF LFS sha256s
    python tools/archive_manifest.py list   [--tier a|ab|abc]                             # the spec itself

Tiers:
  A  ledgers + telemetry (small, append-only, safe to sync while training):
       launch_knobs*.json lineage.json supervisor.json final.json run_env.txt
       ckpt/config.json ckpt/metrics.jsonl ckpt/advantages.jsonl gigpo_groups.jsonl slim_records.jsonl
       monitor_steps.jsonl live_monitor.log train.log supervisor_trainer.log smoke.log
       episodes/trajectories.jsonl episodes/trajectories_val.jsonl episodes/panel_steps*.jsonl
       episodes/swap_pool*.json panel_cache*.jsonl panel_raw*.jsonl panel_cache*.spend.json
       curriculum/**  retained/retained.json  val_b/** eval/**  teardown/** archive/reward_health*
  B  merged bf16 weights the retention daemon kept (retained/global_step_*/**) -- the checkpoints
  C  raw FSDP actor shards incl. optimizer for the steps in --shard-steps (ckpt/global_step_N/**) --
       the only thing that makes a true RESUME possible; ~100 GB per step for the 8B, so tier C goes to a
       storage host (rsync), never to HF
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import time
from pathlib import Path

TIER_A = (
    "launch_knobs*.json", "lineage.json", "supervisor.json", "final.json", "final.dryrun.json", "run_env.txt",
    "ckpt/config.json", "ckpt/metrics.jsonl", "ckpt/advantages.jsonl", "ckpt/latest_checkpointed_iteration.txt",
    "gigpo_groups.jsonl", "slim_records.jsonl", "monitor_steps.jsonl", "live_monitor.log",
    "train.log", "supervisor_trainer.log", "smoke.log", "run20_stdout.log",
    "episodes/trajectories.jsonl", "episodes/trajectories_val.jsonl", "episodes/panel_steps*.jsonl",
    "episodes/swap_pool*.json", "panel_cache*.jsonl", "panel_raw*.jsonl", "panel_cache*.spend.json",
    "curriculum/**", "retained/retained.json", "val_b/**", "eval/**", "teardown/**", "archive/reward_health*",
    "archive/analyze_run*", "archive/monitor_summary*",
)
TIER_B = ("retained/global_step_*/**",)
TIER_C_TEMPLATE = "ckpt/global_step_{step}/**"


def sha256(p: Path, buf: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def _match(rel: str, pattern: str) -> bool:
    if pattern.endswith("/**"):
        return rel.startswith(pattern[:-3] + "/") or rel == pattern[:-3]
    if "/" in pattern:
        return fnmatch.fnmatch(rel, pattern)
    return "/" not in rel and fnmatch.fnmatch(rel, pattern)


def _glob_dir(rel_dir_pattern: str, root: Path) -> list[Path]:
    """Expand a `.../**` pattern whose directory part may itself contain a glob (retained/global_step_*)."""
    base = rel_dir_pattern[:-3]
    dirs = [root / base] if not any(ch in base for ch in "*?[") else [p for p in root.glob(base) if p.is_dir()]
    out = []
    for d in dirs:
        if d.is_dir():
            out += [p for p in d.rglob("*") if p.is_file()]
    return out


def collect(run_dir: Path, tier: str, shard_steps: list[int]) -> list[Path]:
    patterns = list(TIER_A) + (list(TIER_B) if "b" in tier else []) + \
        ([TIER_C_TEMPLATE.format(step=s) for s in shard_steps] if "c" in tier else [])
    files: set[Path] = set()
    for pat in patterns:
        if pat.endswith("/**"):
            files.update(_glob_dir(pat, run_dir))
        else:
            for p in run_dir.glob(pat):
                if p.is_file():
                    files.add(p)
    return sorted(files)


def build(run_dir: Path, tier: str, shard_steps: list[int], out: Path, with_sha: bool = True) -> dict:
    files = collect(run_dir, tier, shard_steps)
    entries = []
    for p in files:
        rel = p.relative_to(run_dir).as_posix()
        st = p.stat()
        entries.append({"path": rel, "size": st.st_size, "mtime": int(st.st_mtime),
                        "sha256": sha256(p) if with_sha else None})
    knobs = {}
    kp = run_dir / "launch_knobs.json"
    if kp.exists():
        try:
            k = json.loads(kp.read_text(encoding="utf-8"))
            knobs = {x: k.get(x) for x in ("ALGO", "SEED_IDX", "SFT_CKPT", "SCHEDULE", "TOTAL_STEPS", "PEN_LOCAL", "DELIVER_MODE",
                                            "MAX_ITEMS_PER_ACTION", "ANCHOR_MODE", "GAMMA", "METRIC", "FALSE_MISMATCH", "FALSE_OOK", "FALSE_EXIT")}
        except Exception:                                    # noqa: BLE001
            pass
    m = {"run_dir": str(run_dir), "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tier": tier,
         "shard_steps": shard_steps, "n_files": len(entries), "bytes": sum(e["size"] for e in entries),
         "knobs": knobs, "files": entries}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(m, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    return m


def verify_local(manifest: dict, root: Path) -> tuple[int, list[str]]:
    bad = []
    for e in manifest["files"]:
        p = root / e["path"]
        if not p.exists():
            bad.append(f"missing {e['path']}")
        elif p.stat().st_size != e["size"]:
            bad.append(f"size {e['path']}: {p.stat().st_size} != {e['size']}")
        elif e.get("sha256") and sha256(p) != e["sha256"]:
            bad.append(f"sha256 {e['path']}")
    return len(manifest["files"]), bad


def verify_hf(manifest: dict, repo: str, prefix: str = "") -> tuple[int, list[str]]:
    """Every manifest file must exist in the repo with the same size and (for LFS files) sha256."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None, s.size) for s in info.siblings}
    bad = []
    for e in manifest["files"]:
        key = (prefix + e["path"]) if prefix else e["path"]
        if key not in remote:
            bad.append(f"missing on HF: {key}")
            continue
        rsha, rsize = remote[key]
        if rsize is not None and rsize != e["size"]:
            bad.append(f"size on HF {key}: {rsize} != {e['size']}")
        elif rsha and e.get("sha256") and rsha != e["sha256"]:
            bad.append(f"sha256 on HF {key}")
    return len(manifest["files"]), bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--run-dir", type=Path, required=True); b.add_argument("--tier", default="ab", choices=("a", "ab", "abc"))
    b.add_argument("--shard-steps", type=str, default="", help="comma list of steps whose ckpt/global_step_N (incl. optimizer) is tier C")
    b.add_argument("--out", type=Path, default=None); b.add_argument("--no-sha", action="store_true")
    v = sub.add_parser("verify"); v.add_argument("--manifest", type=Path, required=True); v.add_argument("--root", type=Path, required=True)
    h = sub.add_parser("verify-hf"); h.add_argument("--manifest", type=Path, required=True); h.add_argument("--repo", required=True); h.add_argument("--prefix", default="")
    l = sub.add_parser("list"); l.add_argument("--tier", default="abc", choices=("a", "ab", "abc"))
    a = ap.parse_args()
    if a.cmd == "list":
        pats = list(TIER_A) + (list(TIER_B) if "b" in a.tier else []) + ([TIER_C_TEMPLATE] if "c" in a.tier else [])
        print("\n".join(pats)); return 0
    if a.cmd == "build":
        steps = [int(x) for x in a.shard_steps.split(",") if x.strip()]
        out = a.out or (a.run_dir / "archive" / "manifest.json")
        m = build(a.run_dir, a.tier, steps, out, with_sha=not a.no_sha)
        print(f"manifest {out}: {m['n_files']} files, {m['bytes'] / 1e9:.2f} GB, tier {a.tier}, shards {steps}")
        return 0
    m = json.loads(a.manifest.read_text(encoding="utf-8"))
    n, bad = verify_local(m, a.root) if a.cmd == "verify" else verify_hf(m, a.repo, a.prefix)
    if bad:
        print(f"VERIFY FAILED: {len(bad)}/{n} problems"); print("\n".join(bad[:40])); return 1
    print(f"VERIFY OK: {n} files"); return 0


if __name__ == "__main__":
    raise SystemExit(main())
