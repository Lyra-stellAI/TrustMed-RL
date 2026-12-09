"""Parse a verl SFT console log into tidy CSVs for the ICLR plots.

    python parse_sft_log.py <run.log> [--out-dir DIR] [--label seed1]

The trainer's console logger is the source of truth (the tee'd log survives
the box; nothing else needs to be installed on it). One row per training
step and one per validation point:

    <out>/train_metrics.csv   step, train_loss, grad_norm, lr,
                              global_tokens, max_mem_gb, label
    <out>/val_metrics.csv     step, val_loss, label

Robust to the two shapes the logger emits: the per-step metrics line and the
standalone `step:N - val/loss:X` line, plus the final-validation dict.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

STEP_RE = re.compile(
    r"step:(?P<step>\d+)\s*-\s*(?=.*train/loss)(?P<rest>.*)$")
VAL_RE = re.compile(r"step:(?P<step>\d+)\s*-\s*val/loss:(?P<loss>[\d.eE+-]+)")
FINAL_VAL_RE = re.compile(
    r"Final validation metrics:.*?'val/loss':\s*([\d.eE+-]+)")
FIELD_RE = {
    "train_loss": re.compile(r"train/loss:([\d.eE+-]+)"),
    "grad_norm": re.compile(r"train/grad_norm:([\d.eE+-]+)"),
    "lr": re.compile(r"train/lr:([\d.eE+-]+)"),
    "global_tokens": re.compile(r"train/global_tokens:(\d+)"),
    "max_mem_gb": re.compile(r"perf/max_memory_allocated_gb:([\d.eE+-]+)"),
}


def parse(log: Path, label: str) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    last_step = 0
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        mv = VAL_RE.search(line)
        if mv and "train/loss" not in line:
            val.append({"step": int(mv["step"]),
                        "val_loss": float(mv["loss"]), "label": label})
            last_step = max(last_step, int(mv["step"]))
            continue
        ms = STEP_RE.search(line)
        if ms:
            row = {"step": int(ms["step"]), "label": label}
            for name, rx in FIELD_RE.items():
                f = rx.search(ms["rest"])
                row[name] = float(f.group(1)) if f else None
            train.append(row)
            last_step = max(last_step, row["step"])
            continue
        mf = FINAL_VAL_RE.search(line)
        if mf and not any(v["step"] == last_step for v in val):
            val.append({"step": last_step, "val_loss": float(mf.group(1)),
                        "label": label})
    return train, val


def write(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("log", type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--label", default=None,
                    help="run label written into every row (default: log stem)")
    a = ap.parse_args()
    out = a.out_dir or a.log.parent
    out.mkdir(parents=True, exist_ok=True)
    label = a.label or a.log.stem
    train, val = parse(a.log, label)
    write(train, out / "train_metrics.csv")
    write(val, out / "val_metrics.csv")
    print(f"{a.log.name}: {len(train)} train steps, {len(val)} val points "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
