"""Join the doctor's pre-execution action to the existing patient splits."""
import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import islice

from decision_context import digest
from skip_order_data import DATA, ROOT, records, write
from skip_order_evaluate import GROUPS


OUT = ROOT / "analysis/order_tools_doctor_action_20261206"
SPLITS = ("train", "calibration", *GROUPS)
ACTION = re.compile(r"<action>(.*?)</action>", re.I | re.S)


def proposed_action(step):
    # When a decision arm rewrites the response, raw can be the replacement.
    key = "doctor_raw" if "doctor_raw" in step else "raw"
    raw = step.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return None, "no_doctor_text"
    action = ACTION.search(raw)
    if not action or not action[1].strip():
        return None, "no_action_tag"
    return action[1].strip(), key


def extract(groups):
    requested = defaultdict(lambda: defaultdict(list))
    output = {g: [] for g in groups}
    for g in groups:
        for row in records(DATA / (g + ".jsonl")):
            origin = row["origin"]
            if not row["complete"] or g == "calibration" and origin["source"] != "RL":
                continue
            entry = {k: row[k] for k in ("row_id", "pmcid", "turn")}
            entry["origin"] = origin
            output[g].append(entry)
            requested[origin["episode_file"]][origin["episode_line"]].append(entry)
    for path, lines in requested.items():
        with (ROOT / path).open("rb") as stream:
            for n, line in enumerate(islice(stream, max(lines)), 1):
                if n not in lines:
                    continue
                ep = json.loads(line)
                steps = {s["turn"]: s for s in ep["turns"]}
                for entry in lines[n]:
                    if ep["meta"]["pmcid"] != entry["pmcid"]:
                        raise ValueError(entry["row_id"])
                    entry["doctor_action"], entry["action_source"] = proposed_action(steps[entry["turn"]])
    OUT.mkdir(parents=True, exist_ok=True)
    for g, items in output.items():
        dest = OUT / (g + "_actions.jsonl")
        tmp = dest.with_suffix(".part")
        with tmp.open("w", encoding="utf8", newline="\n") as stream:
            for entry in items:
                if "doctor_action" not in entry:
                    raise ValueError("Missing episode for " + entry["row_id"])
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        tmp.replace(dest)
        counts = Counter((e["origin"]["source"], e["action_source"]) for e in items)
        write(OUT / (g + "_sources.json"), {"turns": len(items), "rows_sha256": digest(dest),
              "input_sha256": digest(DATA / (g + ".jsonl")),
              "sources": {"/".join(k): v for k, v in counts.items()}})
        print(g, len(items), counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="*", default=SPLITS)
    extract(parser.parse_args().groups)
