"""Paired, closed-loop workup trial with set-level GRPO and a frozen local doctor."""
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from brier_action_hospital import (CATALOG, DOCTOR, DX_TOKENS, HISTORY_LIMIT, OBSERVATION_CHARS,
    PLAN_TOKENS, PROFILES, RUBRICS, DiagnosisScorer, LocalDoctor, Workup, hospital, key_evidence,
    make_case, sample_ids)
from brier_action_supervised import OUT, ToolReadout
from decision_context import digest
from experiment import read_json, write_json
from rlcd_data import parent_path, save_pt
from rlcd_model import EvidenceEncoder
from rsi_feedback import run_lock
from tool_catalog import PE


TRAIN_CASES, TEST_CASES, GROUP, CASE_BATCH = 48, 64, 8, 4
ROUNDS, TURN_CAP, BUDGET = 2, 2, 3
TEMPERATURE, LR, KL_WEIGHT, PPO_EPOCHS = 1.6, 0.005, 0.02, 4
DIR = OUT / "closed_loop"


class SetPolicy:
    """Condition independent Bernoulli logits on the exact legal set of native calls."""

    def __init__(self, checkpoint, actions):
        self.net = ToolReadout(len(actions))
        self.net.load_state_dict(checkpoint["weights"])
        self.slope = checkpoint["affine"]["slope"]
        self.offset = checkpoint["affine"]["intercept"] - torch.logit(torch.tensor(checkpoint["threshold"])).item()
        ids = [tuple()]
        for n in range(1, TURN_CAP + 1):
            for exams in (False, True):
                eligible = [i for i, a in enumerate(actions) if a.startswith(PE) == exams]
                ids.extend(itertools.combinations(eligible, n))
        self.sets = ids
        self.sizes = torch.tensor([len(s) for s in ids])
        sentinel = len(actions)
        self.indices = torch.tensor([(*s, *([sentinel] * (TURN_CAP - len(s)))) for s in ids])

    def log_probs(self, features, eligible, lower, upper):
        logits = (self.net(features) * self.slope + self.offset) / TEMPERATURE
        weights = F.pad(logits, (0, 1))[:, self.indices].sum(-1)
        feasible = F.pad(eligible, (0, 1), value=True)[:, self.indices].all(-1)
        feasible &= (self.sizes >= lower[:, None]) & (self.sizes <= upper[:, None])
        if not feasible.any(1).all():
            raise ValueError("No admissible set")
        return weights.masked_fill(~feasible, -torch.inf).log_softmax(1), feasible


def reward(row):
    before = row["baseline_evidence"]["coverage"] or 0.0
    after = row["terminal_evidence"]["coverage"] or 0.0
    return float(row["correct"]) + 0.25 * (after - before) - 0.02 * row["orders"]


def rollout(cases, cfg, doctor, scorer, encoder, policy, generator, *, sample, exact=False):
    envs = [Workup(c, cfg) for c in cases]
    initial = [e.measurement() for e in envs]
    transitions = []
    for turn in range(ROUNDS):
        plans = doctor.plans(envs)
        x = encoder.batch([e.state(plan) for e, plan in zip(envs, plans)])["common"]
        eligible = torch.tensor([[j not in e.used for j in range(len(encoder.actions))] for e in envs])
        remaining = torch.tensor([BUDGET - len(e.used) for e in envs])
        lo = (remaining - TURN_CAP * (ROUNDS - turn - 1)).clamp_min(0) if exact else torch.zeros_like(remaining)
        hi = remaining.clamp_max(TURN_CAP)
        with torch.no_grad():
            lp, valid = policy.log_probs(x, eligible, lo, hi)
            chosen = torch.multinomial(lp.exp(), 1, generator=generator).squeeze(1) if sample else lp.argmax(1)
            old = lp.gather(1, chosen[:, None]).squeeze(1)
        picks = [policy.sets[j] for j in chosen.tolist()]
        names = doctor.fill(envs, plans, picks, encoder.actions)
        transitions.append((x, eligible, lo, hi, chosen, old))
        for i, e in enumerate(envs):
            receipt = e.execute(picks[i], encoder.actions, names[i])
            receipt.update(plan=plans[i], categories=[encoder.actions[j] for j in picks[i]],
                           set_id=int(chosen[i]), log_probability=float(old[i]), support_size=int(valid[i].sum()),
                           budget_before=int(remaining[i]))
            e.decisions.append(receipt)
    predictions = doctor.diagnoses(envs)
    output = []
    for e, baseline, raw in zip(envs, initial, predictions, strict=True):
        name, correct, matched_by = scorer.score(raw, e.case.aliases)
        terminal = e.measurement()
        orders = len(e.used)
        if orders > BUDGET or (exact and orders != BUDGET):
            raise ValueError("Executed order count disagrees with protocol")
        if orders != sum(len(d["payload"]) for d in e.decisions):
            raise ValueError("Category sample did not match actual hospital calls")
        row = {"case_id": e.case.ep.pmcid, "history": e.case.history, "reference": e.case.aliases,
               "decisions": e.decisions, "generated_diagnosis": raw, "scored_diagnosis": name, "correct": correct,
               "matched_by": matched_by, "orders": orders, "baseline_evidence": baseline,
               "terminal_evidence": terminal, "v2_diagnosis_score": int(correct) * key_evidence.multiplier(terminal, version=2)}
        row["training_reward"] = reward(row)
        output.append(row)
    return output, [torch.cat(col) for col in zip(*transitions)]


def improve(policy, ref, optimizer, data, returns):
    grouped = torch.tensor(returns, dtype=torch.float32).reshape(-1, GROUP)
    sd = grouped.std(1, unbiased=False, keepdim=True)
    advantages = ((grouped - grouped.mean(1, keepdim=True)) / sd.clamp_min(1e-8)).masked_fill(sd == 0, 0)
    adv = advantages.flatten().repeat(ROUNDS)
    x, mask, lo, hi, chosen, old = data
    with torch.no_grad():
        reference, feasible = ref.log_probs(x, mask, lo, hi)
    clipped_fraction = 0.0
    for epoch in range(PPO_EPOCHS):
        lp, _ = policy.log_probs(x, mask, lo, hi)
        selected = lp.gather(1, chosen[:, None]).squeeze(1)
        if epoch == 0:
            torch.testing.assert_close(selected, old, atol=1e-5, rtol=1e-5)
        ratio = (selected - old).exp()
        kl = (lp.exp() * (lp.masked_fill(~feasible, 0) - reference.masked_fill(~feasible, 0))).sum(1).mean()
        surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.28) * adv)
        loss = -surrogate.mean() + KL_WEIGHT * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        clipped_fraction = float(((ratio.detach() < 0.8) | (ratio.detach() > 1.28)).float().mean())
    return {"varying_groups": int((sd > 0).sum()), "training_groups": len(grouped), "mean_reward": float(grouped.mean()),
            "kl_before_last_update": float(kl.detach()), "clipped_fraction": clipped_fraction}


def write_trace(path, rows):
    temp = path.with_suffix(".part")
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for r in rows:
            stream.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    temp.replace(path)


def summary(rows):
    covered = [r["terminal_evidence"]["coverage"] for r in rows if r["terminal_evidence"]["coverage"] is not None]
    return {"patients": len(rows), "correct": sum(r["correct"] for r in rows),
            "accuracy": float(np.mean([r["correct"] for r in rows])),
            "orders": sum(r["orders"] for r in rows), "mean_orders": float(np.mean([r["orders"] for r in rows])),
            "scorable_coverage_patients": len(covered), "key_coverage": float(np.mean(covered)) if covered else None,
            "skip_rounds": sum(not step["payload"] for r in rows for step in r["decisions"]),
            "mean_reward": float(np.mean([r["training_reward"] for r in rows]))}


def compare(a, b):
    if [r["case_id"] for r in a] != [r["case_id"] for r in b]:
        raise ValueError("Patient pairing changed between arms")
    d = np.array([int(y["correct"]) - int(x["correct"]) for x, y in zip(a, b)])
    gain, loss = int((d > 0).sum()), int((d < 0).sum())
    n = gain + loss
    sign_p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(gain, loss) + 1)) / (2 ** n))
    draws = np.random.default_rng(41).integers(len(d), size=(10000, len(d)))
    # Bonferroni simultaneous 95% interval for P(improved)-P(worsened) using
    # exact binomial marginal intervals. Remains informative with zero discordances.
    def bounds(hits):
        def cdf(k, p):
            return sum(math.comb(len(d), i) * p ** i * (1 - p) ** (len(d) - i) for i in range(k + 1))
        def root(k, tail):
            left, right = 0.0, 1.0
            for _ in range(54):
                mid = (left + right) / 2
                if cdf(k, mid) > tail:
                    left = mid
                else:
                    right = mid
            return (left + right) / 2
        return (root(hits - 1, 0.9875) if hits else 0.0,
                root(hits, 0.0125) if hits < len(d) else 1.0)
    g, l = bounds(gain), bounds(loss)
    changed = sum(any(x["categories"] != y["categories"] for x, y in zip(r["decisions"], s["decisions"]))
                  for r, s in zip(a, b))
    return {"accuracy_difference": float(d.mean()), "gained": gain, "lost": loss, "exact_mcnemar_p": sign_p,
            "paired_bootstrap_95": np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist(),
            "conservative_paired_95": [g[0] - l[1], g[1] - l[0]], "patients_with_changed_orders": changed}


def main():
    torch.set_num_threads(4)
    torch.manual_seed(41)
    hospital.install(later_hint=False, order_level="hospital", catalog=CATALOG, max_categories=TURN_CAP, max_tests=1)
    cfg = hospital.S.Config(profiles=PROFILES, out=DIR, prompt_version=3, prompt_contract=3, menu_version=2,
                            panel_assets=None, corrupt_rate=0.0, post_baseline=False)
    train, test, rows, rubrics = sample_ids(TRAIN_CASES, TEST_CASES)
    cases = {i: make_case(rows[i], rubrics[i], cfg) for i in train + test}
    checkpoint = OUT / "seed41_bce_brier.pt"
    parent = parent_path()
    protocol = {"train": train, "test": test, "group": GROUP, "case_batch": CASE_BATCH, "rounds": ROUNDS,
                "budget": BUDGET, "turn_cap": TURN_CAP, "train_temperature": TEMPERATURE, "learning_rate": LR,
                "kl_weight": KL_WEIGHT, "ppo_epochs": PPO_EPOCHS, "clip": [0.2, 0.28], "seed": 41,
                "history_facts": HISTORY_LIMIT, "observation_chars": OBSERVATION_CHARS,
                "generation_tokens": {"plan": PLAN_TOKENS, "diagnosis": DX_TOKENS}, "doctor": DOCTOR.name,
                "reward": "top1_correct + 0.25 * (final_key_coverage - initial_key_coverage) - 0.02 * executed_orders",
                "sha256": {p.name: digest(p) for p in (checkpoint, parent, PROFILES, RUBRICS, CATALOG,
                    DOCTOR / "model.safetensors", Path(__file__), Path(__file__).with_name("brier_action_hospital.py"))}}
    protocol_path = DIR / "protocol.json"
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError("Existing closed-loop run has different inputs")
    write_json(protocol_path, protocol)
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    encoder = EvidenceEncoder(torch.load(parent, weights_only=True, map_location="cpu"))
    if set(encoder.actions) != set(hospital._catalog().pairs) | {PE + s for s in hospital.S.PE_MENU_MAP}:
        raise ValueError("Policy support differs from the live hospital menu")
    ref, policy = (SetPolicy(ck, encoder.actions) for _ in range(2))
    ref.net.requires_grad_(False)
    optimizer = torch.optim.Adam(policy.net.parameters(), lr=LR)
    progress = DIR / "action_policy.pt"
    start, updates = 0, []
    if progress.exists():
        saved = torch.load(progress, weights_only=True, map_location="cpu")
        if saved["protocol_sha256"] != digest(protocol_path):
            raise ValueError("Snapshot protocol mismatch")
        policy.net.load_state_dict(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        start, updates = saved["next_case"], saved["updates"]
    doctor, scorer = LocalDoctor(), DiagnosisScorer()
    print(f"Frozen doctor ready. Training {len(train)} patients; paired holdout {len(test)}.", flush=True)
    for offset in range(start, TRAIN_CASES, CASE_BATCH):
        t0 = time.monotonic()
        batch = [cases[i] for i in train[offset:offset + CASE_BATCH] for _ in range(GROUP)]
        gen = torch.Generator().manual_seed(41000 + offset)
        traces, data = rollout(batch, cfg, doctor, scorer, encoder, policy, gen, sample=True)
        stats = improve(policy, ref, optimizer, data, [r["training_reward"] for r in traces])
        updates.append(stats)
        write_trace(DIR / f"train_{offset:03}.jsonl", traces)
        save_pt(progress, {"weights": policy.net.state_dict(), "optimizer": optimizer.state_dict(),
                           "next_case": offset + CASE_BATCH, "updates": updates, "protocol_sha256": digest(protocol_path)})
        print(f"Trained {offset + CASE_BATCH}/{TRAIN_CASES} patients; {stats}; {time.monotonic()-t0:.1f}s", flush=True)
    distance = sum((x.detach() - y.detach()).square().sum() for x, y in zip(policy.net.parameters(), ref.net.parameters()))
    if float(distance) == 0:
        raise RuntimeError("Action-level training left every weight unchanged")
    frozen_hash = digest(progress)
    results = {"training_episodes": TRAIN_CASES * GROUP, "weight_delta_l2": math.sqrt(float(distance)),
               "progress_sha256": frozen_hash, "updates": updates, "evaluation": {}}
    for mode in ("budget_cap", "exact_budget"):
        arms = {}
        for arm, net in (("supervised", ref), ("action_grpo", policy)):
            arms[arm] = []
            for off in range(0, TEST_CASES, 8):
                subset = test[off:off + 8]
                dest = DIR / f"{mode}_{arm}_{off:03}.jsonl"
                if dest.exists():
                    out = [json.loads(s) for s in dest.read_text(encoding="utf-8").splitlines()]
                    if [r["case_id"] for r in out] != subset:
                        raise ValueError(f"Invalid evaluation checkpoint {dest}")
                else:
                    out, _ = rollout([cases[i] for i in subset], cfg, doctor, scorer, encoder, net, None,
                                     sample=False, exact=(mode == "exact_budget"))
                    write_trace(dest, out)
                arms[arm].extend(out)
                print(f"Held-out {mode} {arm}: {off + len(out)}/{TEST_CASES}", flush=True)
        results["evaluation"][mode] = {arm: summary(traces) for arm, traces in arms.items()}
        results["evaluation"][mode]["paired"] = compare(arms["supervised"], arms["action_grpo"])
    if digest(progress) != frozen_hash:
        raise ValueError("Policy changed during held-out evaluation")
    write_json(DIR / "results.json", results)


if __name__ == "__main__":
    with run_lock(DIR):
        main()
