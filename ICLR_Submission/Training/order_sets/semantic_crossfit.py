"""Rebuild patient-held-out PairHead logits from the semantic router's decision-time inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from decision_context import combine, digest
from experiment import labelled
from rsi_feedback import FOLDS, FOLD_EPOCHS, SEED, case_bucket, crossfit_logits, run_lock
from semantic_router import SemanticEvidenceEncoder
from skip_order_data import DATA
from skip_order_features import PARENT


def aligned_logits(path, rows, actions, parent_sha, train_sha):
    with np.load(path, allow_pickle=False) as pack:
        meta = json.loads(pack["metadata"].item())
        if meta["actions"] != actions:
            raise ValueError("Fold score menu differs from the checkpoint catalog")
        if meta["parent_sha256"] != parent_sha or meta["train_sha256"] != train_sha:
            raise ValueError("Fold scores belong to a different checkpoint or training index")
        ids, hashes, raw = pack["row_id"], pack["state_sha256"], pack["logits"]
        index = {rid: i for i, rid in enumerate(ids)}
        if len(index) != len(ids) or len(hashes) != len(ids) or raw.shape != (len(ids), len(actions)):
            raise ValueError("Invalid row or tool dimensions in the fold score archive")
        indices = np.array([index.get(row["row_id"], -1) for row in rows], dtype=np.int64)
        if (indices < 0).any() or not np.array_equal(hashes[indices], [r["state_sha256"] for r in rows]):
            raise ValueError("Missing or changed decision state in the fold score archive")
        expected = [case_bucket(r["pmcid"], "rsi-training-v1", FOLDS) for r in rows]
        if (meta.get("folds") != FOLDS or "fold" not in pack or pack["fold"].shape != ids.shape
                or not np.array_equal(pack["fold"][indices], expected)):
            raise ValueError("Fold score archive assigns a state to the wrong patient fold")
        raw = raw[indices].astype(np.float32, copy=False)
        if not np.isfinite(raw).all():
            raise ValueError("Invalid parent logits in the fold score archive")
        return raw


def prepare(args):
    from train_semantic_router import indexed, load_training
    ref = torch.load(args.parent, weights_only=True, map_location="cpu")
    encoder = SemanticEvidenceEncoder(ref["parent"], args.device)
    cfg = encoder.cfg
    ann, visits = indexed(args.annotations, annotations=True), indexed(args.visited)
    archive, extra, _, _, _ = load_training(args.data, ann, visits, encoder.clinical.clean, encoder.menu, None)
    rows = archive + extra
    meta = {"parent_sha256": digest(args.parent), "train_sha256": digest(args.data/"train.jsonl"),
            "actions": cfg["actions"], "seed": SEED, "folds": FOLDS, "epochs": FOLD_EPOCHS,
            "archive_rows": len(archive), "visited_rows": len(extra)}
    if args.out.exists():
        aligned_logits(args.out, rows, cfg["actions"], meta["parent_sha256"], meta["train_sha256"])
        print("Reused verified fold scores", flush=True)
        return
    cases = np.array([r["pmcid"] for r in rows])
    fold = np.array([case_bucket(case, "rsi-training-v1", FOLDS) for case in cases])
    y, c = labelled([{"target": r["intent_target"], "complete": r["intent_complete"]} for r in archive], cfg["actions"])
    q = torch.empty(len(rows), cfg["width"])
    matches = torch.empty(len(rows), len(cfg["actions"]), 3, dtype=torch.uint8)
    for i in range(0, len(rows), 256):
        batch = rows[i:i+256]
        fields, texts = encoder.clinical.transform(batch)
        q[i:i+len(batch)] = combine(fields, cfg["context_weight"], cfg["context_weight"])
        matches[i:i+len(batch)] = encoder.terms.transform(texts)
    print(f"Cross-fitting {len(archive)} archive states and scoring {len(extra)} visits", flush=True)
    raw = crossfit_logits(q, matches, encoder.tools, y, c, fold, args.device)
    meta["held_cases"] = [len(np.unique(cases[fold == k])) for k in range(FOLDS)]
    temp = args.out.with_suffix(".part")
    with temp.open("wb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta), row_id=[r["row_id"] for r in rows],
                            state_sha256=[r["state_sha256"] for r in rows], fold=fold, logits=raw.numpy())
    temp.replace(args.out)
    print("Wrote", args.out, meta["held_cases"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parent", type=Path, default=PARENT)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--annotations", type=Path, nargs="*", default=[])
    cli.add_argument("--visited", type=Path, nargs="*", default=[])
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    with run_lock(args.out.parent):
        prepare(args)
