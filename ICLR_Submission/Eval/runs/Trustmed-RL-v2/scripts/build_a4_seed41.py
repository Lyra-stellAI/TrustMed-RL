#!/usr/bin/env python
"""build_a4_seed41.py -- the decision model "A4 · seed 41 · BCE + 0.5×Brier" as one checkpoint file of this folder.

Amber 2026-12-08 00:16 EST: "decision model用这个 A4，seed 41，BCE＋0.5×Brier" -- the row of that name in
analysis/order_tools_semantic_recovery_20261207/model_ranking/results.md (test threshold 0.5).

What that row is (model_ranking/replay_scores.py, loss_comparison/train_heads.py, both read, not changed):
  * the released A4 model, analysis/order_tools_semantic_recovery_20261207/mention/A4_mention.pt -- PairHead, the
    six-view RLCD selector, the semantic encoder, the RSI rules and the calibration, all as released;
  * with its last part, the MentionReadout head (it corrects the score of a tool the doctor's reasoning names), taken
    from loss_comparison/heads.pt, entry "41_bce_brier": same training pairs, seed 41, loss BCE + 0.5×Brier,
    correction weight 1.0. The released file carries entry "73_bce_brier" (seed 73, same loss).
Thresholds written into the file:
  * a test category is ordered at probability >= 0.5: the ranking's "检查阈值 0.5", the cut the released head is
    used with (order_tools_semantic_legacy42_20261207/compare_82/threshold_050/operating_point.json);
  * an examination system at >= the head's own development threshold (loss_comparison/operating_points.json),
    as that operating point does for the released head. The ranking covers the 82 test categories only.

    python -B scripts/build_a4_seed41.py     -> models/A4_seed41_bce_brier.pt, models/A4_seed41_bce_brier.json
    python -B scripts/check_a4_seed41.py     -> the file gives the scores the ranking was made with
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import torch

V2 = Path(__file__).resolve().parents[1]
REPO = V2.parents[3]
RUN = REPO / "analysis" / "order_tools_semantic_recovery_20261207"
SRC, HEADS = RUN / "mention" / "A4_mention.pt", RUN / "loss_comparison" / "heads.pt"
OUT = V2 / "models"
ENTRY, RELEASED = "41_bce_brier", "73_bce_brier"
TEST_CUT = 0.5


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    training = json.loads((RUN / "loss_comparison" / "training.json").read_text(encoding="utf-8"))
    points = json.loads((RUN / "loss_comparison" / "operating_points.json").read_text(encoding="utf-8"))
    if sha(SRC) != training["published_checkpoint_sha256"]:
        raise SystemExit(f"{SRC.name} is not the file the heads were trained beside")
    if sha(HEADS) != training["heads_sha256"]:
        raise SystemExit(f"{HEADS.name} is not the file of loss_comparison/training.json")
    ck = torch.load(SRC, map_location="cpu", weights_only=True)
    heads = torch.load(HEADS, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    print("checkpoint keys:", sorted(ck), "| mode", cfg.get("mode"), "| arm", cfg.get("arm"), "| tools", len(cfg["actions"]),
          "| threshold", cfg.get("threshold"), "| test_threshold", cfg.get("test_threshold"), "| mention_weight", cfg.get("mention_weight"))
    print("heads:", sorted(heads))
    released, head = ck["mention_state"], heads[ENTRY]
    if set(released) != set(heads[RELEASED]) or set(released) != set(head):
        raise SystemExit("the heads do not have the parameters of the released head")
    if not all(torch.equal(released[k], heads[RELEASED][k]) for k in released):
        raise SystemExit(f"the released head is not entry {RELEASED} of heads.pt, weight for weight")
    if not all(head[k].shape == released[k].shape and head[k].dtype == released[k].dtype for k in released):
        raise SystemExit("shape or type of the new head differs")
    if all(torch.equal(released[k], head[k]) for k in released):
        raise SystemExit(f"entry {ENTRY} equals the released head")
    point = points[ENTRY]
    if not point["promoted"] or float(point["weight"]) != float(cfg["mention_weight"]):
        raise SystemExit("the head's development setting is not the released correction weight")
    if abs(points[RELEASED]["threshold"] - cfg["threshold"]) > 2e-6:
        raise SystemExit("the released threshold is not the development threshold of its head")
    new_cfg = {**cfg, "threshold": float(point["threshold"]), "test_threshold": TEST_CUT,
               "mention_head": {"entry": ENTRY, "seed": 41, "loss": "BCE + 0.5*Brier", "correction_weight": float(point["weight"]),
                                "heads_sha256": training["heads_sha256"], "upstream_sha256": training["published_checkpoint_sha256"],
                                "released_threshold": float(cfg["threshold"])}}
    out = {**ck, "config": new_cfg, "mention_state": {k: v.clone() for k, v in head.items()}}
    OUT.mkdir(exist_ok=True)
    dst = OUT / "A4_seed41_bce_brier.pt"
    torch.save(out, dst)
    back = torch.load(dst, map_location="cpu", weights_only=True)
    same_rest = all(torch.equal(v, back[part][k]) for part in ("state_dict", "intent_reference") for k, v in ck[part].items())
    if not same_rest or not all(torch.equal(head[k], back["mention_state"][k]) for k in head):
        raise SystemExit("the written file does not read back as built")
    record = {"name": "A4 · seed 41 · BCE + 0.5×Brier", "file": dst.name, "sha256": sha(dst), "bytes": dst.stat().st_size,
              "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "upstream": {"path": SRC.relative_to(REPO).as_posix(), "sha256": sha(SRC), "kept": "every weight but the MentionReadout head"},
              "head": {"path": HEADS.relative_to(REPO).as_posix(), "sha256": sha(HEADS), "entry": ENTRY, "seed": 41,
                       "loss": "BCE + 0.5*Brier", "correction_weight": float(point["weight"]),
                       "parameters": int(sum(v.numel() for v in head.values())),
                       "largest change of a weight against the released head": float(max((head[k].float() - released[k].float()).abs().max() for k in head))},
              "thresholds": {"test category": TEST_CUT, "examination system": float(point["threshold"]),
                             "released file": float(cfg["threshold"]),
                             "head's development threshold (tests and examinations)": float(point["threshold"])},
              "tools": {"test categories": sum(1 for a in cfg["actions"] if not a.startswith("Physical examination/")),
                        "examination systems": sum(1 for a in cfg["actions"] if a.startswith("Physical examination/"))},
              "request": "Amber 2026-12-08 00:16 EST: decision model用这个 A4，seed 41，BCE＋0.5×Brier",
              "ranking": "analysis/order_tools_semantic_recovery_20261207/model_ranking/results.md"}
    (OUT / "A4_seed41_bce_brier.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
