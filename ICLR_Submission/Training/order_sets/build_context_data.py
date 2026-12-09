"""Join the frozen intent supervision to strictly earlier, publicly returned clinical context."""
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from context_inputs import ClinicalText, snapshots


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "analysis/order_tools_reasoning_20261203"
OUT = ROOT / "analysis/order_tools_history_gru_20261204"


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((SOURCE / "experiment_splits.json").read_bytes())
    files = manifest["files"]
    groups = {g: read_rows(SOURCE / f) for g, f in files.items()}
    review_ids = {r["row_id"] for r in groups["reasoning_review"]}
    review_origins = {r["row_id"]: r["origin"] for r in read_rows(SOURCE / "reasonings/rl_validation.jsonl")
                      if r["row_id"] in review_ids}
    wanted = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    clinical = ClinicalText(json.loads((SOURCE / "actions.json").read_bytes()))
    for g, rows in groups.items():
        for r in rows:
            orig = r.get("origin") or review_origins[r["row_id"]]
            wanted[orig["episode_file"]][orig["episode_line"]][r["turn"]].append(r)
    print(f"Joining prior context from {len(wanted)} trajectory files", flush=True)
    for filename, lines in sorted(wanted.items()):
        with (ROOT / filename).open("rb") as stream:
            stop = max(lines)
            for lineno, raw in enumerate(stream, 1):
                if lineno in lines:
                    episode = json.loads(raw)
                    need = lines[lineno]
                    seen = set()
                    for turn, reasoning, history, workup in snapshots(episode, need, clinical):
                        for row in need[turn]:
                            assert episode["meta"]["pmcid"] == row["pmcid"] and reasoning == row["reasoning"], row["row_id"]
                            assert all(e["turn"] < turn for e in history + workup)
                            row.update(prior_history=history, prior_workup=workup)
                        seen.add(turn)
                    assert seen == set(need)
                if lineno == stop:
                    break
        print("Joined", filename, len(lines), "episodes", flush=True)
    stats = {}
    for g, rows in groups.items():
        path = OUT / files[g]
        digest = hashlib.sha256()
        with path.with_suffix(".tmp").open("wb") as out:
            for r in rows:
                line = (json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                out.write(line)
                digest.update(line)
        path.with_suffix(".tmp").replace(path)
        stats[g] = {"n": len(rows), "cases": len({r["pmcid"] for r in rows}),
                    "with_history": sum(bool(r["prior_history"]) for r in rows),
                    "with_workup": sum(bool(r["prior_workup"]) for r in rows),
                    "complete": sum(r["complete"] for r in rows),
                    "multiple": sum(len(r["target"]) > 1 for r in rows), "empty": sum(not r["target"] for r in rows),
                    "sources": dict(Counter((r.get("origin") or review_origins[r["row_id"]])["source"] for r in rows)),
                    "sha256": digest.hexdigest()}
    for f in ("tool_catalog.json", "actions.json", "function_tools.json"):
        shutil.copyfile(SOURCE / f, OUT / f)
    for i, a in enumerate(("train", "calibration", "rl_validation", "rl_validation_extended")):
        for b in ("train", "calibration", "rl_validation", "rl_validation_extended")[i+1:]:
            assert {r["pmcid"] for r in groups[a]}.isdisjoint({r["pmcid"] for r in groups[b]})
    preview = []
    for rid in ("sft-PMC5177716-11", "train-s1-telemetry-27-t6", "train-s1-telemetry-25-t10"):
        r = next(r for r in groups["train"] if r["row_id"] == rid)
        preview.append({k: r[k] for k in ("row_id", "turn", "prior_history", "prior_workup", "reasoning", "target", "complete", "evidence", "tool_calls")})
    save_json(OUT / "training_preview.json", preview)
    save_json(OUT / "example_state.json", {k: preview[0][k] for k in ("turn", "prior_history", "prior_workup", "reasoning")})
    save_json(OUT / "dataset_summary.json", stats)
    save_json(OUT / "experiment_splits.json", {**manifest, "case_input": ["prior_history", "prior_workup", "reasoning"],
              "reference": SOURCE.name, "workup_time": "strictly before current turn", "target": "unchanged turn intent"})
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    build()
