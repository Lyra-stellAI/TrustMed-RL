"""Trace each fitted turn to the kept SFT episode, JSONL export and trainer Parquet."""
import csv
import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "analysis/order_sets_20261203"
SFT = ROOT / "ICLR_Submission/split/sft_v1"


def response_reasoning(text):
    start, opening, rest = text.partition("<reasoning>")
    value, closing, _ = rest.partition("</reasoning>")
    return value if opening and closing and not start.strip() else None


def main():
    turns = {}
    with (DATA / "train.jsonl").open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            r = json.loads(line)
            key = r["pmcid"], r["turn"]
            if key in turns:
                raise ValueError(f"Duplicate training decision {key}")
            turns[key] = {"training_row": n, "pmcid": key[0], "turn": key[1],
                          "reasoning": r["reasoning"], "published_case": f"https://pmc.ncbi.nlm.nih.gov/articles/{key[0]}/",
                          "episode_file": "", "episode_line": "", "doctor_model": "", "patient_model": "",
                          "sft_jsonl_line": "", "jsonl_reasoning_match": "", "sft_parquet_row": "", "parquet_reasoning_match": ""}

    for path in sorted((SFT / "records").glob("kept_*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                episode = json.loads(line)
                for t in episode["turns"]:
                    row = turns.get((episode["meta"]["pmcid"], t["turn"]))
                    if row is None:
                        continue
                    if row["episode_file"] or row["reasoning"] != t["think"]:
                        raise ValueError(f"Ambiguous or altered source reasoning for training row {row['training_row']}")
                    row.update(episode_file=path.name, episode_line=n, doctor_model=episode["models"]["doctor"],
                               patient_model=episode["models"]["patient"])

    def join(n, data, index_field, match_field):
        row = turns.get((data["pmcid"], data["turn"]))
        if row is not None:
            if row[index_field]:
                raise ValueError(f"Duplicate export record for {row['pmcid']} turn {row['turn']}")
            row[index_field] = n
            row[match_field] = row["reasoning"] == response_reasoning(data["response"])

    with (SFT / "sft_train.jsonl").open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            join(n, json.loads(line), "sft_jsonl_line", "jsonl_reasoning_match")
    parquet = pq.ParquetFile(SFT / "sft_train.parquet")
    n = 0
    for batch in parquet.iter_batches(columns=["pmcid", "turn", "response"], batch_size=1024):
        for data in batch.to_pylist():
            n += 1
            join(n, data, "sft_parquet_row", "parquet_reasoning_match")

    counts = Counter()
    for row in turns.values():
        if not row["episode_file"]:
            raise ValueError(f"Missing source for training row {row['training_row']}")
        del row["reasoning"]
        counts["kept_episode_exact"] += 1
        for field in ("jsonl_reasoning_match", "parquet_reasoning_match"):
            counts[field] += int(row[field] is True)
    path = DATA / "training_provenance.csv"
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(turns.values())).keys())
        writer.writeheader()
        writer.writerows(turns.values())
    temp.replace(path)
    print(json.dumps(counts))
    print(json.dumps(turns["PMC5177716", 11]))


if __name__ == "__main__":
    main()
