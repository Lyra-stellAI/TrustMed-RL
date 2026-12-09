"""Matched-volume tool selection and paired fixed-spend hospital evaluation of three encoders."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from brier_action_hospital import CATALOG, PROFILES, DiagnosisScorer, LocalDoctor, hospital, make_case, read_lines
from brier_action_original import (DEST as BASELINE, DIR, GUARD_REF, OFFICIAL, RELEASE, CacheOnlyDoctor,
                                   LoggedDoctor, intent_metrics, verify_policy)
from brier_action_supervised import OUT as SUPERVISED, VALIDATION, ToolReadout, probabilities
from brier_action_trial import TURN_CAP, SetPolicy, compare, rollout, summary, write_trace
from context_inputs import state_events
from decision_context import combine, digest
from embedding_inputs import GUARD, MODES, OUT, REFITS, MedicalVectors, VectorInputs, joined, load, rows_from
from embedding_train import CACHE, HEADS, ClinicalHead
from experiment import read_json, write_json
from report_context_gru import paired_f1
from rlcd_data import KEYS, parent_path
from rlcd_model import affine
from rsi_feedback import run_lock
from tool_selector import PairHead


LOOP = OUT / "closed_loop"
COHORTS = ("rl_val", "rl_val_extended")


def hash_predictions(split, data):
    ids = data["row_id"]
    with np.load(RELEASE / "scores.npz", allow_pickle=False) as archive:
        index = {s: i for i, s in enumerate(archive[f"{split}_ids"])}
        scores = {"hash_original": archive[f"{split}_{GUARD_REF['seed']}_medium_rsi"][[index[s] for s in ids]]}
    cuts = {"hash_original": GUARD_REF["threshold"]}
    for arm in HEADS[1:]:
        ck = load(SUPERVISED / f"seed41_{arm}.pt")
        net = ToolReadout(103).eval()
        net.load_state_dict(ck["weights"])
        key = f"hash_{arm}"
        scores[key] = affine(probabilities(net, data["common"], "cpu"), **ck["affine"]).numpy()
        cuts[key] = ck["threshold"]
    return scores, cuts


def comparisons():
    pairs = {(f"{m}_{a}", f"hash_{a}") for m in REFITS for a in HEADS}
    pairs |= {(f"{m}_{a}", "hash_original") for m in REFITS for a in HEADS}
    pairs |= {(f"concat_{a}", f"semantic_{a}") for a in HEADS}
    pairs |= {(f"{m}_{a}", f"hash_refit_{a}") for m in MODES for a in HEADS}
    return sorted(pairs)


def intents(hash_only=False):
    baseline = read_json(BASELINE / "intent.json")
    inp = None if hash_only else VectorInputs(MedicalVectors(), load(parent_path()))
    report, parts = {}, []
    for split in VALIDATION:
        data = load(GUARD / "work" / f"{split}.pt")
        y, seen = data["y"].numpy(), data["seen"].numpy()
        scores, cuts = hash_predictions(split, data)
        checks = {}
        if inp:
            sample = np.linspace(0, len(y)-1, num=12, dtype=int)
            positions = set(sample.tolist())
            probes, text = [], []
            for i,row in enumerate(rows_from(split)):
                text.append(inp.legacy.clinical.clean.reasoning(row["reasoning"]).strip())
                if i in positions:
                    probes.append(row)
            for mode in REFITS:
                pack = load(CACHE / f"{mode}_{split}.pt")
                assert pack["ids"] == data["row_id"] and torch.equal(pack["seen"], data["seen"])
                assert torch.equal(pack["y"], data["y"]) and pack["patients"] == data["pmcid"]
                live = LiveRepresentation(mode, inp)
                for arm in HEADS:
                    head = ClinicalHead(mode, arm, inp)
                    chunks = []
                    for start in range(0, len(y), 128):
                        sl = slice(start, start+128)
                        chunks.append(head.scores({k: pack[k][sl] for k in KEYS}, text[sl]))
                    key = f"{mode}_{arm}"
                    scores[key] = torch.cat(chunks).numpy()
                    cuts[key] = head.threshold
                    served = live.scores(probes, arm).sigmoid().numpy()
                    delta = float(np.max(np.abs(served-scores[key][sample])))
                    checks[key] = {"states": len(sample), "max_abs_probability_difference": delta,
                                   "threshold_bit_disagreements": int(((served >= head.threshold) !=
                                                                       (scores[key][sample] >= head.threshold)).sum())}
                    if delta > .002:
                        raise ValueError(f"Offline and online scores diverged for {split} {key}: {delta}")
        n = baseline[split]["matched_volume"]["original"]["orders"]
        native, same, extra = {}, {}, {}
        for name, p in scores.items():
            assert p.shape == y.shape and np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            native[name] = (p >= cuts[name]) & ~seen
            indices = np.argsort(-np.where(seen, -np.inf, p).ravel(), kind="stable")[:n]
            matched = np.zeros_like(y)
            matched.flat[indices] = True
            assert matched.sum() == n and not (matched & seen).any()
            same[name] = matched
            extra[name] = {"threshold": cuts[name], "eligible_brier": float(np.square(p[~seen]-y[~seen]).mean())}
        for arm in HEADS:
            assert intent_metrics(y, same["hash_"+arm]) == baseline[split]["matched_volume"][arm]
            assert intent_metrics(y, native["hash_"+arm]) == baseline[split]["native"][arm]
        report[split] = {"cases": len(set(data["pmcid"])), "turns": len(y), "equal_orders": n, "calibration": extra,
                         "online_checks": checks,
                         "matched": {k: intent_metrics(y,v) for k,v in same.items()},
                         "native": {k: intent_metrics(y,v) for k,v in native.items()}}
        parts.append((y, data["pmcid"], same, native))
    y = np.concatenate([part[0] for part in parts])
    patients = np.concatenate([part[1] for part in parts])
    pooled = {"patients": len(set(patients)), "turns": len(y)}
    for i, decoding in ((2, "matched"), (3, "native")):
        pred = {k: np.concatenate([part[i][k] for part in parts]) for k in parts[0][i]}
        pooled[decoding] = {k: intent_metrics(y,v) for k,v in pred.items()}
        pairs = {}
        if not hash_only:
            for a,b in comparisons():
                pairs[a+"_minus_"+b] = {"delta": pooled[decoding][a]["f1"] - pooled[decoding][b]["f1"],
                                        "paired_patient_95": paired_f1(y, pred[a], pred[b], patients)}
        pooled[decoding+"_pairs"] = pairs
    report["pooled"] = pooled
    write_json(OUT / ("hash_control.json" if hash_only else "intent.json"), report)
    print("Matched volume", {k: round(v["f1"],5) for k,v in pooled["matched"].items()}, flush=True)


class LiveRepresentation:
    def __init__(self, mode, inp):
        self.mode, self.inp = mode, inp
        self.actions = inp.actions
        pair = load(OUT / mode / "pairhead.pt")
        assert pair["actions"] == self.actions and pair["mode"] == mode
        self.pair = PairHead(pair["width"]).eval()
        self.pair.load_state_dict(pair["state"])
        self.tools = inp.tools_for(mode)
        self.heads = {arm: ClinicalHead(mode, arm, inp) for arm in HEADS}
        self.memo = {}

    @torch.inference_mode()
    def scores(self, rows, arm):
        # Use the same sanitized reasoning and chronological events as training and hospital inference.
        keys = [(reasoning, tuple(events)) for reasoning,events in
                (state_events(r, self.inp.legacy.clinical.clean) for r in rows)]
        missing = {k: row for k,row in zip(keys, rows, strict=True) if k not in self.memo}
        if missing:
            active = list(missing.values())
            text = [self.inp.legacy.clinical.clean.reasoning(r["reasoning"]).strip() for r in active]
            if self.mode == "hash_refit":
                parts, _ = self.inp.legacy.clinical.transform(active)
                weight = self.inp.legacy.cfg["context_weight"]
                q, m = combine(parts, weight, weight), self.inp.legacy.terms.transform(text)
            elif self.mode == "semantic":
                q, m = self.inp.semantic_queries(active), self.inp.legacy.terms.transform(text)
            else:
                h, s, m = self.inp.pair_inputs(active)
                q = joined(h, s, self.mode)
            raw = self.pair(q, self.tools, m).numpy()
            features = self.inp.features(active, raw, self.mode)
            scores = {}
            for key, head in self.heads.items():
                if key == "original":
                    p = head.scores(features, text)
                    scores[key] = torch.logit(p.clamp(1e-7, 1-1e-7))
                else:
                    scores[key] = head.net(features["common"])*head.affine["slope"] + head.affine["intercept"]
            for i,k in enumerate(missing):
                self.memo[k] = {key: val[i] for key,val in scores.items()}
        return torch.stack([self.memo[k][arm] for k in keys])


class SelectedReadout:
    def __init__(self, rep, head):
        self.rep, self.head, self.actions = rep, head, rep.actions

    def batch(self, rows):
        return {"common": self.rep.scores(rows, self.head)}


def baseline_file(split, arm, off):
    if arm == "bce_brier":
        return OFFICIAL / f"{split}_supervised_{off:03}.jsonl"
    return BASELINE / f"{split}_{arm}_{off:03}.jsonl"


def outcomes(arms):
    return {"arms": {k: summary(rows) for k, rows in arms.items()},
            "pairs": {a+"_minus_"+b: compare(arms[b], arms[a]) for a,b in comparisons()}}


def episodes(verify=False):
    protocol = read_json(OFFICIAL / "protocol.json")
    training = read_json(OUT / "frozen_models.json")
    assert all(digest(OUT / name) == h for name,h in training["models"].items())
    assert digest(OUT / "training_protocol.json") == training["training_protocol"]
    assert read_json(BASELINE/"verification.json")["scores_and_paired_results_reproduced"]
    settings = {"cohort_protocol": digest(OFFICIAL / "protocol.json"), "previous_comparison": digest(BASELINE/"protocol.json"),
                "frozen_models": digest(OUT / "frozen_models.json"), "rounds": 2, "exact_orders": 3,
                "modes": list(REFITS), "heads": list(HEADS)}
    lock = LOOP / "protocol.json"
    if lock.exists() and read_json(lock) != settings:
        raise ValueError("Closed-loop design changed")
    write_json(lock, settings)
    hospital.install(later_hint=False, order_level="hospital", catalog=CATALOG, max_categories=TURN_CAP, max_tests=1)
    cfg = hospital.S.Config(profiles=PROFILES, out=LOOP, prompt_version=3, prompt_contract=3,
                            menu_version=2, panel_assets=None, corrupt_rate=0.0, post_baseline=False)
    ids = set(itertools.chain.from_iterable(protocol["cohorts"].values()))
    cases = {r["case_id"]: make_case(r, None, cfg) for r in read_lines(PROFILES) if r["case_id"] in ids}
    assert set(cases) == ids and len(ids) == 431
    inp = VectorInputs(MedicalVectors(), load(parent_path()))
    old_ck = load(SUPERVISED / "seed41_bce.pt")
    policies = {}
    for mode in REFITS:
        rep = LiveRepresentation(mode, inp)
        for arm, head in rep.heads.items():
            decoder = SetPolicy(old_ck, inp.actions)
            decoder.net, decoder.slope = torch.nn.Identity(), 1.
            decoder.offset = -torch.logit(torch.tensor(head.threshold)).item()
            policies[f"{mode}_{arm}"] = SelectedReadout(rep,arm), decoder
    doctor = CacheOnlyDoctor() if verify else LocalDoctor()
    recorder, scorer = LoggedDoctor(doctor.cache), DiagnosisScorer()
    pooled = {k: [] for k in [*("hash_"+a for a in HEADS), *policies]}
    result, max_error = {}, 0.
    for split in COHORTS:
        members = protocol["cohorts"][split]
        arms = {k: [] for k in pooled}
        for off in range(0, len(members), 8):
            batch = [cases[i] for i in members[off:off+8]]
            for arm in HEADS:
                rows = list(read_lines(baseline_file(split, arm, off)))
                for row, case in zip(rows, batch, strict=True):
                    recorder.replay(row, case, cfg, inp.actions, scorer, True)
                arms["hash_"+arm].extend(rows)
            for name, (enc, policy) in policies.items():
                dest = LOOP / f"{split}_{name}_{off:03}.jsonl"
                if dest.exists() or verify:
                    rows = list(read_lines(dest))
                else:
                    rows, _ = rollout(batch, cfg, doctor, scorer, enc, policy, None, sample=False, exact=True)
                    write_trace(dest, rows)
                for row, case in zip(rows, batch, strict=True):
                    recorder.replay(row, case, cfg, inp.actions, scorer, True)
                if verify:
                    max_error = max(max_error, verify_policy(rows,batch,cfg,doctor,scorer,enc,policy,True))
                arms[name].extend(rows)
            print("Replay" if verify else "Hospital", split, min(off+8,len(members)), "/", len(members), flush=True)
        assert all([r["case_id"] for r in v] == members for v in arms.values())
        for k,v in arms.items():
            pooled[k].extend(v)
        result[split] = outcomes(arms)
    result["pooled"] = outcomes(pooled)
    ref = read_json(BASELINE/"closed_loop.json")["pooled_official"]["arms"]
    for arm in HEADS:
        assert result["pooled"]["arms"]["hash_"+arm] == ref[arm]
    if verify:
        assert result == read_json(LOOP / "results.json")
        write_json(LOOP / "verification.json", {"patients": len(ids), "native_episodes_replayed": len(pooled)*len(ids),
                    "new_policy_actions_reselected": 2*len(policies)*len(ids), "max_abs_logprob_error": max_error,
                    "confirmed_old_baselines": True, "all_metrics_reproduced": True})
    else:
        write_json(LOOP / "results.json", result)
    print("Diagnostic hits", {k:v["correct"] for k,v in result["pooled"]["arms"].items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("endpoint", choices=("hash", "intent", "episodes", "verify"))
    endpoint = p.parse_args().endpoint
    torch.set_num_threads(1)
    if endpoint in ("hash", "intent"):
        intents(endpoint == "hash")
    else:
        with run_lock(LOOP):
            episodes(endpoint == "verify")
