#!/usr/bin/env python3
"""Mirror a live run's telemetry to its Hugging Face model repo after every checkpoint push.

    HF_TOKEN=hf_... python3 launch/hf_telemetry_sync.py --run-dir /workspace/runs/<run> --repo <hf-user>/<repo>

Read-only toward the run. Every --poll seconds it looks for a finished checkpoint save newer than the
last one it synced (ckpt/global_step_N/data.pt, which the trainer writes after the actor shards;
retained/global_step_N/config.json once the fp32 save is pruned). With --trigger pushed (default) it
waits until global_step_N is complete in the repo -- config.json plus every model-K-of-T.safetensors
shard, i.e. the operator's own weight push has landed -- then uploads the telemetry below to
<repo>/<--path-in-repo>/ in one commit, same layout as RUN_DIR. --trigger saved uploads on the local
save without waiting for the weights. When the supervisor writes final.json, or no supervisor/trainer
process has named RUN_DIR on its command line for --idle-exit seconds, it syncs a last time and exits.

Uploaded when present: launch_knobs*.json lineage.json code_sha.log supervisor.json final.json
ckpt/metrics.jsonl ckpt/advantages.jsonl ckpt/latest_checkpointed_iteration.txt slim_records.jsonl
gigpo_groups.jsonl monitor_steps.jsonl live_monitor.log episodes/trajectories.jsonl
episodes/trajectories_val.jsonl episodes/panel_steps*.jsonl episodes/swap_pool*.json curriculum/**
retained/retained.json panel_cache*.spend.json. Never uploaded: weights, train.log and the other raw
logs, panel_cache / panel_raw.

Each file is first snapshotted under --stage-dir (default <runs root>/.hf_telemetry_stage/<run>): a
.jsonl / .log is cut at its last complete line and a .json that does not parse keeps its previous
snapshot, so a file the run is still appending never reaches the Hub torn. Unchanged files cost no
upload (the Hub skips content it already has).

    --check     token + repo reachable, then exit (run_full256_hf.sh runs this before launching)
    --once      sync now whatever the trigger, then exit (a manual or post-mortem upload)
    --dry-run   stage and report, never upload

Token: HF_TOKEN_WRITE, else HF_TOKEN, else the cached `huggingface-cli login` -- a write token of the
account that owns --repo. The repo must already exist; the watcher never creates or re-permissions one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

TELEMETRY = (
    "launch_knobs*.json", "lineage.json", "code_sha.log", "supervisor.json", "final.json",
    "ckpt/metrics.jsonl", "ckpt/advantages.jsonl", "ckpt/latest_checkpointed_iteration.txt",
    "slim_records.jsonl", "gigpo_groups.jsonl", "monitor_steps.jsonl", "live_monitor.log",
    "episodes/trajectories.jsonl", "episodes/trajectories_val.jsonl", "episodes/panel_steps*.jsonl",
    "episodes/swap_pool*.json", "curriculum/**", "retained/retained.json", "panel_cache*.spend.json",
)
# a process belongs to the run when its command line names RUN_DIR and one of these
RUN_PROCESSES = ("full_run_supervisor", "verl.trainer.main_ppo", "run_full256.sh", "run_rl.sh", "eval_candidate")
STEP_DIR = re.compile(r"global_step_(\d+)")
SHARD = re.compile(r"model-(\d+)-of-(\d+)\.safetensors")
COPY_BUF = 16 << 20


def log(msg: str) -> None:
    print(f"[hf-telemetry {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def collect(run_dir: Path) -> list[str]:
    """Run-relative POSIX paths of the telemetry files that exist right now."""
    found: set[Path] = set()
    for pat in TELEMETRY:
        if pat.endswith("/**"):
            base = run_dir / pat[:-3]
            if base.is_dir():
                found.update(p for p in base.rglob("*") if p.is_file())
        else:
            found.update(p for p in run_dir.glob(pat) if p.is_file())
    return sorted(p.relative_to(run_dir).as_posix() for p in found)


def saves(run_dir: Path) -> dict[int, float]:
    """step -> time of every finished save still on disk. The fp32 save's data.pt wins over the merged
    copy's config.json, so one save keeps one time while both exist."""
    out: dict[int, float] = {}
    for pattern, marker in (("retained/global_step_*", "config.json"), ("ckpt/global_step_*", "data.pt")):
        for d in run_dir.glob(pattern):
            m = STEP_DIR.fullmatch(d.name)
            if m and (d / marker).is_file():
                out[int(m.group(1))] = (d / marker).stat().st_mtime
    return out


def pushed_steps(repo_files) -> set[int]:
    """Steps whose merged weights are complete in the repo: global_step_N/config.json plus every
    model-K-of-T.safetensors shard (or a single model.safetensors)."""
    names: dict[int, set[str]] = {}
    for f in repo_files:
        parts = f.split("/")
        m = STEP_DIR.fullmatch(parts[0]) if len(parts) == 2 else None
        if m:
            names.setdefault(int(m.group(1)), set()).add(parts[1])
    done = set()
    for step, files in names.items():
        if "config.json" not in files:
            continue
        shards = [m for m in map(SHARD.fullmatch, files) if m]
        if shards:
            if {int(m.group(1)) for m in shards} >= set(range(1, int(shards[0].group(2)) + 1)):
                done.add(step)
        elif "model.safetensors" in files:
            done.add(step)
    return done


def cut_at_last_newline(p: Path) -> None:
    with p.open("rb+") as f:
        end = f.seek(0, os.SEEK_END)
        while end > 0:
            start = max(0, end - (1 << 20))
            f.seek(start)
            i = f.read(end - start).rfind(b"\n")
            if i >= 0:
                f.truncate(start + i + 1)
                return
            end = start
        f.truncate(0)


def snapshot(src: Path, dst: Path, tmp: Path) -> bool:
    """Copy src to dst atomically; a .jsonl/.log is cut at its last complete line. False (dst untouched)
    when a .json does not parse, e.g. caught mid-rewrite."""
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fi, tmp.open("wb") as fo:
        left = os.fstat(fi.fileno()).st_size            # bytes present now; later appends wait for the next sync
        while left > 0:
            buf = fi.read(min(left, COPY_BUF))
            if not buf:
                break
            fo.write(buf)
            left -= len(buf)
    if src.suffix in (".jsonl", ".log"):
        cut_at_last_newline(tmp)
    elif src.suffix == ".json":
        try:
            json.loads(tmp.read_bytes())
        except ValueError:
            tmp.unlink()
            return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dst)
    return True


def stage(run_dir: Path, root: Path) -> tuple[int, int]:
    """Refresh <root>/files from run_dir, copying again only files whose size or mtime moved.
    Returns (files staged, files refreshed)."""
    files, state_path = root / "files", root / "state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    refreshed = 0
    for rel in collect(run_dir):
        src, dst = run_dir / rel, files / rel
        try:
            st = src.stat()
        except OSError:                                  # gone between collect and stat
            continue
        sig = [st.st_size, st.st_mtime_ns]
        if state.get(rel) == sig and dst.is_file():
            continue
        if snapshot(src, dst, root / "tmp" / rel.replace("/", "__")):
            state[rel] = sig
            refreshed += 1
        else:
            log(f"{rel} does not parse right now; keeping its previous snapshot")
    root.mkdir(parents=True, exist_ok=True)
    (root / "state.json.part").write_text(json.dumps(state), encoding="utf-8")
    os.replace(root / "state.json.part", state_path)
    staged = sum(1 for p in files.rglob("*") if p.is_file()) if files.is_dir() else 0
    return staged, refreshed


def last_step(metrics: Path) -> int | None:
    """Newest trainer step in ckpt/metrics.jsonl, for the commit message."""
    try:
        with metrics.open("rb") as f:
            end = f.seek(0, os.SEEK_END)
            f.seek(max(0, end - (1 << 20)))
            lines = f.read().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            return int(json.loads(line)["step"])
        except (ValueError, KeyError, TypeError):
            continue
    return None


def sync(api, a, root: Path, reason: str) -> bool:
    staged, refreshed = stage(a.run_dir, root)
    msg = f"telemetry {a.run_dir.name} through step {last_step(a.run_dir / 'ckpt' / 'metrics.jsonl')} ({reason})"
    if a.dry_run:
        log(f"dry run, not uploaded: {msg} | {staged} files staged in {root / 'files'} ({refreshed} refreshed)")
        return True
    if not staged:
        log(f"nothing to upload yet ({reason})")
        return True
    try:
        api.upload_folder(repo_id=a.repo, repo_type="model", folder_path=str(root / "files"),
                          path_in_repo=a.path_in_repo, commit_message=msg)
    except Exception as e:                               # network or Hub error: the save stays pending
        log(f"upload FAILED, retrying next poll: {type(e).__name__}: {str(e)[:300]}")
        return False
    log(f"uploaded {staged} files ({refreshed} refreshed) -> {a.repo}/{a.path_in_repo}: {msg}")
    return True


def final_sync(api, a, root: Path, reason: str, tries: int = 5) -> None:
    for _ in range(tries):
        if sync(api, a, root, reason):
            return
        time.sleep(min(a.poll, 60))
    log(f"last sync gave up after {tries} tries; rerun with --once")


def run_active(run_dir: Path, proc: Path = Path("/proc")) -> bool | None:
    """True while a supervisor / trainer / launcher / val-B process names RUN_DIR; None without /proc."""
    if not proc.is_dir():
        return None
    needle, me = str(run_dir), str(os.getpid())
    for d in proc.iterdir():
        if not d.name.isdigit() or d.name == me:
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if needle in cmd and any(p in cmd for p in RUN_PROCESSES):
            return True
    return False


def poll(api, a, root: Path, st: dict, proc: Path = Path("/proc")) -> bool:
    """One pass of the watch loop; True once the run is over and the last sync ran."""
    fresh = {s: t for s, t in saves(a.run_dir).items() if t > st["synced"]}
    if fresh:
        ready = fresh
        if a.trigger == "pushed":
            try:
                on_hub = pushed_steps(api.list_repo_files(a.repo, repo_type="model"))
            except Exception as e:
                log(f"cannot list {a.repo}, retrying next poll: {type(e).__name__}: {str(e)[:200]}")
                on_hub = set()
            ready = {s: t for s, t in fresh.items() if s in on_hub}
        if ready and sync(api, a, root, f"after global_step_{max(ready)} {a.trigger}"):
            st["synced"] = max(ready.values())
    if (a.run_dir / "final.json").is_file():
        final_sync(api, a, root, "run finished: final.json")
        return True
    if run_active(a.run_dir, proc) is False:
        st["idle_since"] = st["idle_since"] or time.time()
        if time.time() - st["idle_since"] >= a.idle_exit:
            final_sync(api, a, root, f"no run process for {a.idle_exit}s")
            return True
    else:
        st["idle_since"] = None
    return False


def preflight(api, repo: str) -> str | None:
    """None when the token can write-reach the repo as far as the Hub tells us; else the reason."""
    try:
        who = api.whoami()
    except Exception as e:
        return f"HF token missing or rejected ({type(e).__name__}); export HF_TOKEN=<write token of the repo owner>"
    if ((who.get("auth") or {}).get("accessToken") or {}).get("role") == "read":
        return f"the token of {who.get('name')} is read-only; uploading needs a write token"
    try:
        api.repo_info(repo, repo_type="model")
    except Exception as e:
        return (f"repo {repo} not reachable with this token ({type(e).__name__}); check --repo, or create it first: "
                f"python3 -c \"from huggingface_hub import create_repo; create_repo('{repo}')\"")
    return None


def hold_lock(root: Path):
    """One watcher per run: a second one (e.g. started by hand beside the wrapper's) gets None."""
    root.mkdir(parents=True, exist_ok=True)
    fh = (root / "lock").open("a")
    try:
        import fcntl
    except ImportError:                                  # not POSIX: no lock
        return fh
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


def run(api, a) -> int:
    if a.check or not a.dry_run:
        why = preflight(api, a.repo)
        if why:
            log(f"FATAL {why}")
            return 2
    if a.check:
        log(f"ok: {a.repo} is reachable with this token")
        return 0
    root = a.stage_dir or a.run_dir.parent / ".hf_telemetry_stage" / a.run_dir.name
    lock = hold_lock(root)
    if lock is None:
        log(f"another watcher already mirrors {a.run_dir} (lock {root / 'lock'}); exiting")
        return 0
    if a.once:
        return 0 if sync(api, a, root, "manual --once") else 1
    log(f"watching {a.run_dir} -> {a.repo}/{a.path_in_repo} | trigger {a.trigger} | poll {a.poll}s | stage {root}")
    st = {"synced": float("-inf"), "idle_since": None}
    while not poll(api, a, root, st):
        time.sleep(a.poll)
    log("run over; watcher exiting")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True, help="the RUN_DIR the trainer writes")
    ap.add_argument("--repo", required=True, help="<hf-user>/<model repo> this run's checkpoints are pushed to")
    ap.add_argument("--path-in-repo", default="telemetry",
                    help="folder inside the repo; give a resumed run in a fresh RUN_DIR its own, e.g. telemetry_r2")
    ap.add_argument("--trigger", choices=("pushed", "saved"), default="pushed")
    ap.add_argument("--poll", type=int, default=300, help="seconds between checks")
    ap.add_argument("--idle-exit", type=int, default=3600, help="exit after this long with no supervisor/trainer process")
    ap.add_argument("--stage-dir", type=Path, default=None)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.run_dir = Path(os.path.abspath(a.run_dir))       # abspath, not resolve: processes name the unresolved path
    from huggingface_hub import HfApi
    return run(HfApi(token=os.environ.get("HF_TOKEN_WRITE") or os.environ.get("HF_TOKEN") or None), a)


if __name__ == "__main__":
    sys.exit(main())
