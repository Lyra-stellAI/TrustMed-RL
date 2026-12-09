"""Stream labeled TrustMed decision snapshots into OpenJev's local SFT/RL parquet format.

Input is JSONL containing the five native state fields, row_id and pmcid. For MIMIC
the subject_id must be supplied as the patient grouping key. Native intent targets
and optional state-hashed `annotation` objects use semantic_supervision.targets. An
independent `recorded_actions` mapping can supply known 0/1 or soft labels for
documented tests/exams at the decision time. Missing keys are unknown. Keep the
output in the same authorized environment as the source.
"""
import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from context_inputs import ClinicalText
from semantic_states import STATE_FIELDS, packet
from semantic_supervision import targets
from tool_catalog import HERE, PE


OPTIONS = [{"id": "no", "name": "No"}, {"id": "yes", "name": "Yes"}]
SCHEMA = pa.schema([
    ("state", pa.string()), ("question", pa.string()), ("task", pa.string()), ("category", pa.string()),
    ("options", pa.list_(pa.struct([("id", pa.string()), ("name", pa.string())]))),
    ("answer", pa.struct([("kind", pa.string()), ("probabilities", pa.list_(pa.float64()))])),
])


def patient_split(subject, rl_fraction):
    key = hashlib.sha256(("trustmed-openjev-v1/" + str(subject)).encode("utf-8")).digest()
    return "RL" if int.from_bytes(key[:8], "big") / 2**64 < rl_fraction else "SFT"


def examples(row, clean, actions, target):
    state = packet(row, clean)
    if not state["reasoning"]:
        raise ValueError("A4 states require current-turn reasoning")
    text = json.dumps({k: state[k] for k in STATE_FIELDS}, ensure_ascii=False, sort_keys=True)
    if target == "intent":
        ann = row.get("annotation")
        merged = {**row, **state}
        labels = targets([merged], {state["row_id"]: ann} if ann else {}, actions)["intent"][0].tolist()
        known = ((a, p) for a, p in zip(actions, labels) if math.isfinite(p))
        question = "Does the doctor currently intend to select {} on this turn?"
    else:
        observed = row.get("recorded_actions", {})
        if not isinstance(observed, dict) or set(observed) - set(actions):
            raise ValueError("recorded_actions must map known menu entries to probabilities")
        known = observed.items()
        question = "Was {} documented at this decision time?"
    for action, p in known:
        if not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("A known decision label must be a probability")
        p = float(p)
        yield {"state": text, "question": question.format(action), "task": "noul",
               "category": target + ("/exam" if action.startswith(PE) else "/test"), "options": OPTIONS,
               "answer": {"kind": "hard" if p in (0., 1.) else "soft", "probabilities": [1-p, p]}}


def export(source, out, *, rl_fraction, target):
    if not 0 < rl_fraction < 1:
        raise ValueError("Use an RL fraction strictly between zero and one")
    if out.exists():
        raise FileExistsError(f"Output already exists: {out}")
    with (HERE / "tool_descriptions.tsv").open(encoding="utf-8", newline="") as f:
        actions = [r["action"] for r in csv.DictReader(f, delimiter="\t")]
    if len(set(actions)) != 103:
        raise ValueError("Expected the 103-action menu")
    clean = ClinicalText(actions)
    count, patients = Counter(), {"SFT": set(), "RL": set()}
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temporary:
        dataset = Path(temporary) / "dataset"
        data = dataset / "data"
        data.mkdir(parents=True)
        with ExitStack() as stack:
            writers = {part: stack.enter_context(pq.ParquetWriter(data / f"{part}.parquet", SCHEMA, compression="zstd"))
                       for part in patients}
            buffers = {part: [] for part in patients}
            def flush(part):
                if buffers[part]:
                    writers[part].write_table(pa.Table.from_pylist(buffers[part], schema=SCHEMA))
                    buffers[part].clear()
            with source.open(encoding="utf-8-sig") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    subject = row.get("subject_id")
                    if subject is None or not str(subject).strip():
                        raise ValueError("Supply subject_id on each row to keep a patient's admissions in one split")
                    # Do not include source identifiers, targets, or annotation metadata in the model input.
                    part = patient_split(subject, rl_fraction)
                    patients[part].add(str(subject))
                    count[f"{part}_input_states"] += 1
                    seen = 0
                    for item in examples(row, clean, actions, target):
                        seen += 1
                        p = item["answer"]["probabilities"][1]
                        count[f"{part}_decisions"] += 1
                        kind = "positive" if p == 1 else "negative" if p == 0 else "soft"
                        count[f"{part}_{kind}"] += 1
                        buffers[part].append(item)
                        if len(buffers[part]) >= 1024:
                            flush(part)
                    if not seen:
                        count[f"{part}_states_without_labels"] += 1
            for part in patients:
                flush(part)
                if not count[f"{part}_decisions"]:
                    raise ValueError(f"No known decisions for the {part} phase")
                count[f"{part}_patients"] = len(patients[part])
        report = {"target": target, "rl_patient_fraction": rl_fraction, "state_fields": list(STATE_FIELDS),
                  "counts": dict(count)}
        (dataset / "intake.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        dataset.rename(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target", choices=("intent", "documented"), required=True)
    parser.add_argument("--rl-patient-fraction", type=float, default=0.30)
    args = parser.parse_args()
    print(json.dumps(export(args.states, args.out, rl_fraction=args.rl_patient_fraction, target=args.target), indent=2))
