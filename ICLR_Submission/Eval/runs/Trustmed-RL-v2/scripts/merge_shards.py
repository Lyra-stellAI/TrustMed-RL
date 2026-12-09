#!/usr/bin/env python
"""merge_shards.py RUN_DIR [ARM_ID] -- the shards of a run as ONE run folder, the layout the judge, the scorer and
the monitoring scripts read: RUN_DIR/<ARM_ID>/pass0/clean/.

    RUN_DIR/shards/s0 ... sK/   what each launcher process wrote (run_shards.sh)
    RUN_DIR/<ARM_ID>/pass0/clean/trajectories.jsonl, dialogue.jsonl, order_entry.jsonl, order_audit.jsonl,
        launcher_starts.jsonl, state/usage.jsonl     every complete line of every shard, appended in the order found
        launcher.json, arm.json, run_manifest.json   those of shard 0 (the settings are the same in every shard)

It only ever APPENDS: for each shard file it remembers how many bytes it has taken (RUN_DIR/shards/merged.json) and
adds the complete lines written since, so it can be called again and again while the run writes, and a reader of the
merged file never sees a line cut in two. A trajectory of a case already merged (a case run twice after a restart)
is not added again. Prints the number of episodes merged."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

FILES = ("trajectories.jsonl", "dialogue.jsonl", "order_entry.jsonl", "order_audit.jsonl", "launcher_starts.jsonl",
         "state/usage.jsonl")
ONCE = ("launcher.json", "arm.json", "run_manifest.json")


def main() -> int:
    run = Path(sys.argv[1])
    arm = sys.argv[2] if len(sys.argv) > 2 else "trustmed-rl-qwen3-vl-8b-nocheck-search"
    out = run / arm / "pass0" / "clean"
    (out / "state").mkdir(parents=True, exist_ok=True)
    state_file = run / "shards" / "merged.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {"taken": {}, "cases": []}
    seen = set(state["cases"])
    shards = sorted((p for p in (run / "shards").iterdir() if p.is_dir() and p.name[1:].isdigit()),
                    key=lambda p: int(p.name[1:]))
    for name in FILES:
        with (out / name).open("ab") as dst:
            for shard in shards:
                src = shard / name
                if not src.is_file():
                    continue
                key = f"{shard.name}/{name}"
                start = int(state["taken"].get(key, 0))
                with src.open("rb") as f:
                    f.seek(start)
                    chunk = f.read()
                end = chunk.rfind(b"\n") + 1                    # complete lines only
                if end <= 0:
                    continue
                for line in chunk[:end].split(b"\n"):
                    if not line.strip():
                        continue
                    if name == "trajectories.jsonl":
                        try:
                            meta = json.loads(line)["meta"]
                        except (ValueError, KeyError):
                            continue
                        case = f"{meta['pmcid']}#{meta.get('rollout_idx', 0)}"
                        if case in seen:
                            continue
                        seen.add(case)
                    dst.write(line + b"\n")
                state["taken"][key] = start + end
    for name in ONCE:
        src = next((s / name for s in shards if (s / name).is_file()), None)
        if src is not None and not (out / name).is_file():
            shutil.copyfile(src, out / name)
    state["cases"] = sorted(seen)
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state), encoding="utf-8")
    tmp.replace(state_file)
    print(len(seen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
