"""Compare the archived six-view clinical router and the two new readouts on identical patients."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from brier_action_hospital import (
    CATALOG, PROFILES, RUBRICS, DiagnosisScorer, LocalDoctor, Workup, hospital, make_case, read_lines, shortlist,
)
from brier_action_supervised import OUT, VALIDATION, ToolReadout, probabilities
from brier_action_trial import BUDGET, DIR, ROUNDS, TURN_CAP, SetPolicy, compare, rollout, summary, write_trace
from decision_context import digest
from experiment import read_json, write_json
from report_context_gru import paired_f1
from rlcd_data import ROOT, parent_path
from rlcd_model import EvidenceEncoder, affine
from rlcd_refinement import RefinedOrderAgent
from rsi_feedback import run_lock
from tool_catalog import PE


DEST = OUT / "original_comparison"
GUARD = ROOT / "analysis/order_tools_skip_20261205"
RELEASE = ROOT / "analysis/order_tools_large_rsi_20261205/menu82/release"
GUARD_REF = read_json(GUARD / "guard_reference.json")
GUARD_FILE = GUARD / GUARD_REF["file"]
OFFICIAL = DIR / "official"
NEW_ARMS = ("original", "bce")
PRIOR_ARMS = {"bce_brier": "supervised", "action_grpo": "action_grpo"}


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def intent_metrics(y, pred):
    hits = int((y & pred).sum())
    orders = int(pred.sum())
    targets = int(y.sum())
    return {"orders": orders, "targets": targets, "true_positives": hits, "false_positives": orders - hits,
            "false_negatives": targets - hits, "f1": 2 * hits / (orders + targets),
            "exact": float((y == pred).all(axis=1).mean())}


def intent_evaluation():
    ref = read_json(RELEASE / "selection.json")["medium_comparator"]
    assert ref["sha256"] == GUARD_REF["original_sha256"] and ref["threshold"] == GUARD_REF["threshold"]
    archived_baseline = read_json(GUARD / "metrics.json")["groups"]
    model_inputs = {name: load(OUT / f"seed41_{name}.pt") for name in ("bce", "bce_brier")}
    output = {}
    pieces = []
    with np.load(RELEASE / "scores.npz", allow_pickle=False) as scores:
        for split in VALIDATION:
            path = GUARD / "work" / f"{split}.pt"
            assert digest(path) == read_json(path.with_name(f"{split}_features.json"))["cache_sha256"]
            data = load(path)
            y, seen = data["y"].numpy(), data["seen"].numpy()
            assert not (y & seen).any()
            ids = scores[split + "_ids"].tolist()
            index = {key: i for i, key in enumerate(ids)}
            assert len(index) == len(ids) and len(set(data["row_id"])) == len(y)
            rows = [index[key] for key in data["row_id"]]
            p = {"original": scores[f"{split}_{ref['seed']}_medium_rsi"][rows]}
            cuts = {"original": ref["threshold"]}
            for arm, ck in model_inputs.items():
                model = ToolReadout(ck["num_tools"]).eval()
                model.load_state_dict(ck["weights"])
                p[arm] = affine(probabilities(model, data["common"], "cpu"), **ck["affine"]).numpy()
                cuts[arm] = ck["threshold"]
            predictions = {k: (v >= cuts[k]) & ~seen for k, v in p.items()}
            count = int(predictions["original"].sum())
            matched = {}
            for arm, score in p.items():
                order = np.argsort(-np.where(seen, -np.inf, score).ravel(), kind="stable")[:count]
                pred = np.zeros(y.shape, dtype=bool)
                pred.flat[order] = True
                assert not (pred & seen).any()
                matched[arm] = pred
            np.testing.assert_array_equal(matched["original"], predictions["original"])
            item = {"cases": len(set(data["pmcid"])), "turns": len(y), "cutoffs": cuts,
                    "native": {k: intent_metrics(y, v) for k, v in predictions.items()},
                    "matched_volume": {k: intent_metrics(y, v) for k, v in matched.items()}}
            old = archived_baseline[split]["baselines"]["old_medium_masked"]
            assert item["native"]["original"]["true_positives"] == old["tp"]
            assert item["native"]["original"]["false_positives"] == old["extra"]
            assert item["native"]["original"]["false_negatives"] == old["missed"]
            output[split] = item
            pieces.append((y, data["pmcid"], predictions, matched))
    y = np.concatenate([part[0] for part in pieces])
    patients = np.concatenate([part[1] for part in pieces])
    assert len(set(patients)) == sum(r["cases"] for r in output.values())
    total = {"cases": len(set(patients)), "turns": len(y)}
    for idx, rule in ((2, "native"), (3, "matched_volume")):
        pred = {arm: np.concatenate([part[idx][arm] for part in pieces]) for arm in pieces[0][idx]}
        metrics = {arm: intent_metrics(y, p) for arm, p in pred.items()}
        for arm in model_inputs:
            metrics[arm]["original_minus_arm_f1"] = metrics["original"]["f1"] - metrics[arm]["f1"]
            metrics[arm]["original_minus_arm_95"] = paired_f1(y, pred["original"], pred[arm], patients)
        total[rule] = metrics
    output["pooled"] = total
    write_json(DEST / "intent.json", output)
    print("Deduplicated intent, pooled:", total, flush=True)


class OriginalScores:
    """Use the original serving implementation for calibrated intent scores; rollout supplies its repeat mask."""

    def __init__(self, guard, actions):
        self.model = RefinedOrderAgent(guard["original"], "cpu")
        self.actions = self.model.cfg["actions"]
        assert self.actions == actions and self.model.cfg["threshold"] == GUARD_REF["threshold"]

    def batch(self, rows):
        p = torch.stack([self.model.probabilities(row) for row in rows])
        return {"common": torch.logit(p.clamp(1e-7, 1 - 1e-7))}


class LoggedDoctor(LocalDoctor):
    """Rebuild the exact frozen doctor's prompt-to-answer cache and validate each hospital receipt."""

    def __init__(self, cache):
        self.cache = cache

    def answer(self, prompts, mode, choices=None):
        keys = list(zip(prompts, choices if choices is not None else [0] * len(prompts), strict=True))
        assert len(keys) == len(self.recorded)
        for (prompt, n), answer in zip(keys, self.recorded, strict=True):
            key = (mode, prompt, n)
            assert self.cache.setdefault(key, answer) == answer, "Conflicting answers to an identical prompt"
        return self.recorded

    def replay(self, row, case, cfg, actions, scorer, exact):
        env = Workup(case, cfg)
        assert env.case.ep.pmcid == row["case_id"] and env.case.history == row["history"]
        assert env.measurement() == row["baseline_evidence"] and len(row["decisions"]) == ROUNDS
        for step in row["decisions"]:
            self.recorded = [step["plan"]]
            plans = self.plans([env])
            idx = tuple(actions.index(a) for a in step["categories"])
            assert len(idx) <= TURN_CAP and len(idx) == len(step["payload"]) and tuple(sorted(idx)) == idx
            assert step["budget_before"] == BUDGET - len(env.used)
            self.recorded = [shortlist(env.env.catalog.tests(a), plans[0]).index(payload.removeprefix(a + ": "))
                             for a, payload in zip(step["categories"], step["payload"], strict=True)
                             if not a.startswith(PE)]
            names = self.fill([env], plans, [idx], actions)[0]
            receipt = env.execute(idx, actions, names)
            assert all(step[k] == value for k, value in receipt.items())
        self.recorded = [row["generated_diagnosis"]]
        raw = self.diagnoses([env])[0]
        assert scorer.score(raw, case.aliases) == (row["scored_diagnosis"], row["correct"], row["matched_by"])
        assert case.aliases == row["reference"] and env.measurement() == row["terminal_evidence"]
        assert len(env.used) == row["orders"] <= BUDGET and (not exact or len(env.used) == BUDGET)


class CacheOnlyDoctor(LocalDoctor):
    """Replay a frozen doctor's exact answers; any unseen prompt fails verification."""

    def __init__(self):
        self.cache = {}

    def answer(self, prompts, mode, choices=None):
        sizes = choices if choices is not None else [0] * len(prompts)
        return [self.cache[mode, prompt, size] for prompt, size in zip(prompts, sizes, strict=True)]


def verify_policy(rows, cases, cfg, doctor, scorer, encoder, policy, exact):
    replayed, _ = rollout(cases, cfg, doctor, scorer, encoder, policy, None, sample=False, exact=exact)
    max_error = 0.0
    for expected, actual in zip(rows, replayed, strict=True):
        for saved, step in zip(expected["decisions"], actual["decisions"], strict=True):
            delta = abs(saved["log_probability"] - step["log_probability"])
            assert delta < 0.00015, (expected["case_id"], delta)
            max_error = max(max_error, delta)
            step["log_probability"] = saved["log_probability"]
        assert actual == expected, (expected["case_id"], expected["decisions"], actual["decisions"])
    return max_error


def describe(arms):
    pairs = {f"{b}_minus_{a}": compare(arms[a], arms[b]) for a, b in combinations(arms, 2)}
    return {"arms": {k: summary(rows) for k, rows in arms.items()}, "pairs": pairs}


def episodes(verify=False):
    official = read_json(OFFICIAL / "protocol.json")
    primary = read_json(DIR / "protocol.json")
    spec = {**{split: (ids, OFFICIAL, True) for split, ids in official["cohorts"].items()},
            **{rule: (primary["test"], DIR, rule == "exact_budget") for rule in ("exact_budget", "budget_cap")}}
    assert digest(DIR / "protocol.json") == official["protocol_sha256"]
    assert digest(OUT / "seed41_bce_brier.pt") == official["sft_sha256"]
    assert digest(DIR / "action_policy.pt") == official["policy_sha256"]
    assert digest(parent_path()) == primary["sha256"][parent_path().name]
    assert digest(CATALOG) == primary["sha256"][CATALOG.name]
    provenance = {"original": digest(GUARD_FILE), "bce": digest(OUT / "seed41_bce.pt"),
                  "source": digest(Path(__file__)), "official_protocol": digest(OFFICIAL / "protocol.json"),
                  "hospital_protocol": official["protocol_sha256"], "test_cutoff": GUARD_REF["threshold"],
                  "primary_supervised_seed": 41, "original_seed": GUARD_REF["seed"]}
    assert provenance["original"] == GUARD_REF["sha256"]
    protocol_path = DEST / "protocol.json"
    frozen = read_json(protocol_path) if protocol_path.is_file() else None
    if frozen is not None:
        # A code revision must reproduce every saved action and result before it can replace the verified digest.
        expected = {**frozen, "source": provenance["source"]} if verify else frozen
        if expected != provenance:
            raise ValueError("The existing comparison used different frozen inputs or unverified code")
    elif verify:
        raise FileNotFoundError(protocol_path)
    else:
        write_json(protocol_path, provenance)
    hospital.install(later_hint=False, order_level="hospital", catalog=CATALOG, max_categories=TURN_CAP, max_tests=1)
    cfg = hospital.S.Config(profiles=PROFILES, out=DEST, prompt_version=3, prompt_contract=3, menu_version=2,
                            panel_assets=None, corrupt_rate=0.0, post_baseline=False)
    ids = {i for members, _, _ in spec.values() for i in members}
    rubrics = {r["case_id"]: r for r in read_lines(RUBRICS) if r["case_id"] in primary["test"]}
    cases = {r["case_id"]: make_case(r, rubrics.get(r["case_id"]), cfg) for r in read_lines(PROFILES)
             if r["case_id"] in ids}
    assert set(cases) == ids
    encoder = EvidenceEncoder(load(parent_path()))
    assert len(encoder.actions) == 103 and set(encoder.actions) == set(hospital._catalog().pairs) | {
        PE + system for system in hospital.S.PE_MENU_MAP}
    bce = load(OUT / "seed41_bce.pt")
    original = OriginalScores(load(GUARD_FILE), encoder.actions)
    original_policy = SetPolicy(bce, encoder.actions)
    original_policy.net = torch.nn.Identity()
    original_policy.slope = 1.0
    original_policy.offset = -torch.logit(torch.tensor(GUARD_REF["threshold"])).item()
    policies = {"original": (original, original_policy), "bce": (encoder, SetPolicy(bce, encoder.actions))}
    if verify:
        source = load(OUT / "seed41_bce_brier.pt")
        for arm in PRIOR_ARMS:
            pol = SetPolicy(source, encoder.actions)
            if arm == "action_grpo":
                pol.net.load_state_dict(load(DIR / "action_policy.pt")["weights"])
            policies[arm] = encoder, pol
        for source_file in (PROFILES, RUBRICS, Path(__file__).with_name("brier_action_hospital.py"),
                            Path(__file__).with_name("brier_action_trial.py")):
            assert digest(source_file) == primary["sha256"][source_file.name]
    doctor, scorer = (CacheOnlyDoctor() if verify else LocalDoctor()), DiagnosisScorer()
    recorder = LoggedDoctor(doctor.cache)
    report, pooled = {}, {arm: [] for arm in (*NEW_ARMS, *PRIOR_ARMS)}
    max_logprob_error = 0.0
    for split, (members, directory, exact) in spec.items():
        arms = {arm: [] for arm in pooled}
        for off in range(0, len(members), 8):
            batch = [cases[i] for i in members[off:off + 8]]
            if verify:
                # Recreate the CPU reduction order used in the archived two-arm validation.
                torch.set_num_threads(4)
            for arm, archive_name in PRIOR_ARMS.items():
                saved = list(read_lines(directory / f"{split}_{archive_name}_{off:03}.jsonl"))
                for row, case in zip(saved, batch, strict=True):
                    recorder.replay(row, case, cfg, encoder.actions, scorer, exact)
                if verify:
                    err = verify_policy(saved, batch, cfg, doctor, scorer, *policies[arm], exact)
                    max_logprob_error = max(max_logprob_error, err)
                arms[arm].extend(saved)
            if verify:
                torch.set_num_threads(1)
            for arm in NEW_ARMS:
                enc, pol = policies[arm]
                path = DEST / f"{split}_{arm}_{off:03}.jsonl"
                if path.exists() or verify:
                    rows = list(read_lines(path))
                else:
                    rows, _ = rollout(batch, cfg, doctor, scorer, enc, pol, None, sample=False, exact=exact)
                    write_trace(path, rows)
                for row, case in zip(rows, batch, strict=True):
                    recorder.replay(row, case, cfg, encoder.actions, scorer, exact)
                if verify:
                    err = verify_policy(rows, batch, cfg, doctor, scorer, enc, pol, exact)
                    max_logprob_error = max(max_logprob_error, err)
                arms[arm].extend(rows)
            print(f"{split}: {min(off + 8, len(members))}/{len(members)}", flush=True)
        assert all([r["case_id"] for r in rows] == members for rows in arms.values())
        report[split] = describe(arms)
        if split in official["cohorts"]:
            for arm, rows in arms.items():
                pooled[arm].extend(rows)
            if all(group in report for group in official["cohorts"]):
                report["pooled_official"] = describe(pooled)
        if not verify:
            write_json(DEST / "closed_loop.json", report)
        print(split, {arm: v["correct"] for arm, v in report[split]["arms"].items()}, flush=True)
    if verify:
        assert report == read_json(DEST / "closed_loop.json")
        receipt = DEST / "verification.json"
        initial_source = read_json(receipt)["generation_source"] if receipt.exists() else frozen["source"]
        n = sum(len(v[0]) * len(pooled) for v in spec.values())
        write_json(receipt, {"generation_source": initial_source, "verified_source": provenance["source"],
                             "verified_episodes": n, "verified_policy_actions": n * ROUNDS,
                             "max_abs_log_probability_error": max_logprob_error,
                             "scores_and_paired_results_reproduced": True})
        write_json(protocol_path, provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", choices=("intent", "episodes", "verify"))
    endpoint = parser.parse_args().endpoint
    torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    if endpoint == "intent":
        intent_evaluation()
    else:
        with run_lock(DEST):
            episodes(verify=endpoint == "verify")
