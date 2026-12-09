"""Prepare native patient-disjoint training and evaluation, with a local A4 teacher on visited states."""
import argparse
from pathlib import Path

import torch

from experiment import write_json
from mimic_decision_model import NativeEncoder
from semantic_router import SemanticOrderAgent
from semantic_supervision import targets
from train_mimic_decision import save
from train_semantic_router import held_out, indexed, load_training


@torch.inference_mode()
def teacher_prob(agent, rows):
    return agent.batch_intent(rows)


def prepare(args):
    torch.set_num_threads(3)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.catalog, weights_only=True, map_location="cpu")
    teacher = SemanticOrderAgent(ck, torch.device("cpu"))
    cfg = ck["parent"]["config"]
    encoder = NativeEncoder(cfg["tools"], cfg["legacy_arguments"])
    visits = indexed([args.visits/"round1_seed1.jsonl", args.visits/"round1_seed2.jsonl"])
    annotations = indexed([args.visits/"teacher_annotations.jsonl"], annotations=True)
    base, extra, train_cases, duplicates, labels = load_training(args.data, annotations, visits, encoder.clinical.clean, cfg["tools"], None)
    groups = {"train": base+extra}
    cases_seen = set(train_cases)
    for group in ("calibration", "rl_validation", "rl_validation_extended"):
        rows, cases = held_out(args.data, group)
        if cases & cases_seen:
            raise ValueError("Patient overlap across native data splits")
        cases_seen.update(cases)
        groups[group] = [r for r in rows if r["intent_complete"]]
    extra_ids = {r["row_id"] for r in extra}
    info = {"visited_eligible": len(extra), "visited_distinct_patients": len({r["pmcid"] for r in extra}),
            "visited_duplicate_archive": duplicates, "training_cases_in_source": len(train_cases), "groups": {}}
    for group, rows in groups.items():
        pieces, case_ids = [], set()
        is_train = group == "train"
        for start in range(0, len(rows), 96):
            part = rows[start:start+96]
            y = targets(part, labels if is_train else {}, cfg["actions"])["intent"]
            if is_train:
                ix = [i for i,r in enumerate(part) if r["row_id"] in extra_ids]
                if ix:
                    soft = teacher_prob(teacher, [part[i] for i in ix])
                    y[ix] = torch.where(y[ix].isfinite(), .8*y[ix]+.2*soft, soft)
            take = torch.where(y.isfinite().any(1))[0]
            if not len(take):
                continue
            visible = [part[i] for i in take.tolist()]
            case_ids.update(r["pmcid"] for r in visible)
            features = encoder.batch(visible)
            y = y[take]
            features.update(y=y.nan_to_num(), known=y.isfinite())
            if not is_train:
                features["a4"] = teacher_prob(teacher, visible)
            pieces.append(features)
        data = {k:torch.cat([v[k] for v in pieces]) for k in pieces[0]}
        info["groups"][group] = {"states": len(data["y"]), "patients": len(case_ids),
                                 "known_pairs": int(data["known"].sum())}
        save(out/(group+".pt"), data)
        print(group, info["groups"][group], flush=True)
        del data, pieces
    info["a4_thresholds"] = [ck["config"].get("test_threshold", ck["config"]["threshold"]), ck["config"]["threshold"]]
    write_json(out/"groups.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "catalog", "visits", "data"):
        cli.add_argument("--"+name, type=Path, required=True)
    prepare(cli.parse_args())
