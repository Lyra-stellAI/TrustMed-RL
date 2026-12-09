#!/usr/bin/env python
"""check_a4_seed41.py -- does models/A4_seed41_bce_brier.pt give the scores the ranking was made with?

    python -B scripts/check_a4_seed41.py                       the whole check, with the repository's inference code
    python -B scripts/check_a4_seed41.py --order-sets DIR --states FILE --against FILE.npy
                                                               the same states through another copy of the code

1. Both RL validation cohorts of the ranking (431 patients, 8,976 complete turns): the probabilities of the 82 test
   categories from this file against the archived matrix "41_bce_brier" of
   analysis/order_tools_semantic_recovery_20261207/model_ranking/work/*_scores.npz, and the counts of the ranking's
   row at threshold 0.5 (ordered 7,812; in the doctor's plan 6,778; extra 1,034; missed 732).
2. The live path -- one state at a time through `tool_policy.probabilities`, what the launcher's decision.py calls --
   on a sample of the same turns, against the same archive.
3. The sample's states and probabilities are written to the scratch file given with --dump, so that a second copy of
   the inference code (the run's code/ folder) can be asked the same states: --order-sets, --states, --against.
The validation cases are validation cases of the decision model; no test case is read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

V2 = Path(__file__).resolve().parents[1]
REPO = V2.parents[3]
RUN = REPO / "analysis" / "order_tools_semantic_recovery_20261207"
CK = V2 / "models" / "A4_seed41_bce_brier.pt"
PE = "Physical examination/"
EXPECT = {"ordered": 7812, "in the doctor's plan": 6778, "extra": 1034, "missed": 732}


@torch.inference_mode()
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--order-sets", type=Path, default=REPO / "ICLR_Submission" / "Training" / "order_sets")
    ap.add_argument("--states", type=Path, help="states dumped by an earlier run of this script")
    ap.add_argument("--against", type=Path, help="their probabilities from that run (.npy)")
    ap.add_argument("--dump", type=Path, help="where the sample's states go (jsonl; probabilities beside it as .npy)")
    ap.add_argument("--sample", type=int, default=300)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.path.insert(0, str(a.order_sets))
    torch.set_num_threads(4)
    from experiment import OrderSetAgent
    policy = OrderSetAgent(CK, "cpu").tool_policy
    cfg = policy.cfg
    actions = cfg["actions"]
    print(f"code: {a.order_sets}\nfile: {CK.name} | served by {type(policy).__name__} | tools {len(actions)} | "
          f"test cut {cfg.get('test_threshold')} | examination cut {cfg['threshold']} | head {cfg.get('mention_head', {}).get('entry')}")
    if a.states:
        states = []
        with a.states.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    states.append(json.loads(line))
        p = np.stack([policy.probabilities(s).numpy() for s in states])
        ref = np.load(a.against)
        diff = np.abs(p - ref)
        print(f"{len(states)} states through this copy of the code: largest difference of a probability {diff.max():.3g}; "
              f"decisions that differ at the cuts: {int(((p >= 0.5) != (ref >= 0.5)).sum())} of {p.size}")
        return 0 if diff.max() < 1e-5 else 1
    from semantic_router import intent_probability
    from skip_order_data import DATA
    from train_semantic_router import VALIDATION, held_out
    cols = [j for j, name in enumerate(actions) if not name.startswith(PE)]
    tot = dict.fromkeys(EXPECT, 0)
    worst = worst_live = 0.0
    turns = patients = 0
    sample_states, sample_p = [], []
    for group in VALIDATION:
        rows, _ = held_out(DATA, group)
        rows = [r for r in rows if r["intent_complete"]]
        with np.load(RUN / "model_ranking" / "work" / f"{group}_scores.npz") as z:
            assert list(z["ids"]) == [r["row_id"] for r in rows], group
            assert list(z["actions"]) == [actions[j] for j in cols], group
            ref = z["41_bce_brier"]
        truth = np.array([[actions[j] in r["intent_target"] for j in cols] for r in rows])
        parts = []
        for i in range(0, len(rows), 128):
            chunk = rows[i:i + 128]
            texts = [policy.encoder.clinical.clean.reasoning(r["reasoning"]) for r in chunk]
            batch = {k: v for k, v in policy.encoder.batch(chunk).items() if k != "parent"}
            raw, _, _ = policy.intent_views(batch, policy.net(batch), texts)
            parts.append(intent_probability(raw, texts, cfg)[:, cols].numpy())
        p = np.concatenate(parts)
        worst = max(worst, float(np.abs(p - ref).max()))
        chosen = p >= cfg["test_threshold"]
        tot["ordered"] += int(chosen.sum())
        tot["in the doctor's plan"] += int((chosen & truth).sum())
        tot["extra"] += int((chosen & ~truth).sum())
        tot["missed"] += int((~chosen & truth).sum())
        turns += len(rows)
        patients += len({r["pmcid"] for r in rows})
        step = max(1, len(rows) // max(1, a.sample // len(VALIDATION)))
        for k in range(0, len(rows), step):
            one = policy.probabilities(rows[k]).numpy()
            worst_live = max(worst_live, float(np.abs(one[cols] - ref[k]).max()))
            sample_states.append(rows[k])
            sample_p.append(one)
        print(f"{group}: {len(rows)} turns; largest difference from the archive so far {worst:.3g}", flush=True)
    print(f"{patients} patients, {turns} turns, 82 test categories")
    print("largest difference of a probability from the archived scores:", f"{worst:.3g}",
          "| one state at a time (the launcher's path), sample of", len(sample_states), ":", f"{worst_live:.3g}")
    # the batched replay differs from the archived matrix by float32 batching alone (measured 1.1e-4 on 2026-12-08);
    # what decides is that the four counts are the ranking's and that the path the launcher calls agrees to 1e-4
    ok = worst < 5e-4 and worst_live < 1e-4
    for k, v in EXPECT.items():
        print(f"   {k:<22} {tot[k]:>6}   ranking {v:>6}   {'same' if tot[k] == v else 'DIFFERENT'}")
        ok = ok and tot[k] == v
    if a.dump:
        with a.dump.open("w", encoding="utf-8", newline="\n") as f:
            for s in sample_states:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        np.save(a.dump.with_suffix(".npy"), np.stack(sample_p))
        print("sample written:", a.dump)
    print("CHECK PASSED" if ok else "CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
