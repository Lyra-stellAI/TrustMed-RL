"""Replay actor-visible test orders, examinations and deliveries for the workup study."""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import anchor_rollouts as ar
import replay_distributional_reward as reward
from diagnostic_sufficiency import has_finding

ROOT = reward.ROOT
OLD = ROOT / "analysis/anchor_advantage_replay_20261208/features"
OUT = ROOT / "analysis/workup_diagnosis_anchor_20261208"
SEEDS = [f"{arm}-{seed}" for arm in ("gigpo", "grpo") for seed in (1, 2, 3)]
KEY = ["case", "task", "checkpoint", "generation", "attempt", "roll"]
CLASSES = tuple(ar.L1)
PE = CLASSES.index("Physical_Examination")
# Literal report wording, including explicit negation if present. This is not clinical adjudication.
CUE = re.compile(r"\b(?:elevated|increased|decreased|reduced|abnormal|positive|absent|enlarged)\b", re.I)
EP_COLS = ["decisions", "order_actions", "test_order_actions", "exam_order_actions",
           "test_items", "exam_items", "repeat_items", "orders_no_new", "orders_written",
           "orders_picture_only", "consults", "searches", "invalid", "new_test_reports",
           "new_exam_reports", "new_pictures", "new_defining", "new_major",
           "first2_test_items", "first2_exam_items", "first2_test_reports", "first2_exam_reports",
           "first2_defining", "first2_major", "final_reports_id"]
LIST_COLS = ["test_orders", "exam_orders", "test_reports", "exam_reports"]
STEP_COLS = ["visit", "roll", "ordinal", "observation", "written_mask", "orders_mask",
             "cue_mask", "last_yield", "last_bundle", "all_reports", "has_rubric", "rtg"]


def input_paths(stem):
    base = ROOT / "analysis/anchor_search_v5_20261207/features" if stem.startswith("gigpo") else OLD
    return base, json.loads((base / f"{stem}.json").read_text())["sources"]


def ledger(stem):
    arm, seed = stem.split("-")
    cols = ["article", "task", "step", "generation", "attempt", "rollout", "case_id", "outcome",
            "diagnosis_score", "defining_observed", "major_observed", "defining_available", "major_available",
            "v6_env_rewards", "local_action_penalties", "kept_turn_indices"]
    filters = [(k, "=", v) for k, v in dict(algorithm=arm, seed=int(seed), variant="main",
                                             stage="training", status="scored").items()]
    rew = pd.read_parquet(reward.DEFAULT_OUT / "episode_rewards.parquet", columns=cols, filters=filters)
    rew.rename(columns=dict(article="case", step="checkpoint", rollout="roll"), inplace=True)
    states = pd.read_parquet(OLD / f"{stem}-states.parquet",
                             columns=KEY + ["visit", "source", "byte_offset", "ordinal", "phase_index"])
    states = states[states.checkpoint >= 0]
    roster = states[states.ordinal == 0].drop(columns=["ordinal", "phase_index"])
    merged = roster.merge(rew, on=KEY, how="outer", indicator=True, validate="1:1")
    if not merged._merge.eq("both").all():
        raise ValueError(f"Reward and action roster differ for {stem}: {merged._merge.value_counts()}")
    return (merged.drop(columns="_merge").sort_values(["source", "byte_offset"]),
            int((states.phase_index == 1).sum()))


def report_info(chart, token, klass):
    if token >= 0:
        rec = chart.ep.records[token]
        name, finding = rec.name, rec.findings or ""
    else:
        if not hasattr(chart, "reverse_tokens") or len(chart.tokens) != len(chart.reverse_tokens):
            chart.reverse_tokens = {v: k for k, v in chart.tokens.items()}
        _, label, *_ = chart.reverse_tokens[-1 - token]
        name, _, finding = label.partition(": ")
    if not has_finding(finding):
        return None
    name, finding = ar.norm(name), ar.norm(finding)
    return (klass, name, finding), bool(CUE.search(finding))


def episode(record, ep, chart, cache, ids, audit):
    state = ar.VisitState(record, chart)
    # A corrupt or changed fact text cannot match this patient's extraction. This filter only
    # affects the independent evidence evaluation. None of the candidate features use facts.
    valid_facts = {f["fact_id"] for f in record["deck_final"]["known_facts"]
                   if f["fact_id"] in chart.ep.fact_index and
                   ar.norm(f["atomic_fact"]) == ar.norm(chart.ep.fact_index[f["fact_id"]]["atomic_fact"])}
    state.facts.intersection_update(valid_facts)
    counts, items = Counter(), defaultdict(set)
    steps, seen_orders, reported, pics = [], set(), set(), set()
    written_mask = orders_mask = cue_mask = last_yield = 0
    empty = ar.intern(ids["bundles"], frozenset())
    last_bundle = all_reports = empty
    entry = None
    turns = record["turns"]
    non_gate = [i for i, t in enumerate(turns) if t["phase"] != "gate"]
    if non_gate != list(ep.kept_turn_indices):
        raise ValueError("Archived turn identities disagree with the v6 reward ledger")
    rtg = np.empty(len(non_gate))
    remainder = 0.0
    for i in reversed(range(len(rtg))):
        remainder = ep.v6_env_rewards[i] + .99 * remainder
        rtg[i] = remainder + ep.local_action_penalties[i]
    for ordinal, ti in enumerate(non_gate):
        t = turns[ti]
        phase, verb = t["phase"], t["verb"]
        work = phase == "workup"
        if work:
            obs = state.clinical_observation()
            if entry is None:
                entry = obs[1:3]
            steps.append((ep.visit, ep.roll, ordinal, ar.intern(ids["obs"], obs), written_mask,
                          orders_mask, cue_mask, last_yield, last_bundle, all_reports,
                          bool(chart.rubric), rtg[ordinal]))
            counts["decisions"] += 1
        placed = work and verb in ar.ORDER
        if placed:
            requested = ar.action_kind(t)[1]
            counts["order_actions"] += 1
            counts["repeat_items"] += len(seen_orders.intersection(requested))
            seen_orders.update(requested)
            has_test = has_exam = False
            for item in requested:
                prefix = item.partition("/")[0]
                exam = prefix == ar.norm(ar.sc.PE_VIRTUAL_L1)
                cls = PE if exam else next(j for j, name in enumerate(CLASSES) if ar.norm(name) == prefix)
                orders_mask |= 1 << cls
                side = "exam" if exam else "test"
                items[side + "_orders"].add(item)
                counts[side + "_items"] += 1
                if counts["decisions"] <= 2:
                    counts["first2_" + side + "_items"] += 1
                has_exam |= exam
                has_test |= not exam
            counts["exam_order_actions"] += has_exam
            counts["test_order_actions"] += has_test
        if work:
            counts["consults"] += verb == "consult_specialist"
            counts["searches"] += verb == "search"
            counts["invalid"] += verb == "invalid"
        before = set(state.written)
        state.observe(t, audit)
        if verb == "ask":
            state.facts.intersection_update(valid_facts)
        stop = non_gate[ordinal + 1] if ordinal + 1 < len(non_gate) else len(turns)
        for gate in turns[ti + 1:stop]:
            state.observe(gate, audit)
        state.flush_pictures(audit)
        batch = set()
        for token in state.written.keys() - before:
            klass = state.written[token]
            if token not in cache:
                cache[token] = report_info(chart, token, klass)
            info = cache[token]
            if info is None:
                continue
            triple, cue = info
            if triple in reported or triple in batch:
                continue
            batch.add(triple)
            j = CLASSES.index(klass)
            written_mask |= 1 << j
            if cue:
                cue_mask |= 1 << int(j == PE)
            if work:
                side = "exam" if j == PE else "test"
                items[side + "_reports"].add(triple[1])
                counts["new_" + side + "_reports"] += 1
                if counts["decisions"] <= 2:
                    counts["first2_" + side + "_reports"] += 1
        if batch:
            reported.update(batch)
            all_reports = ar.intern(ids["bundles"], frozenset(reported))
        new_pic = state.pictures.keys() - pics
        pics.update(new_pic)
        if work:
            counts["new_pictures"] += len(new_pic)
        if placed:
            # Most recent order and its immediately following gate, before the next decision.
            last_yield = 1 + int(bool(batch)) + 2 * int(bool(new_pic))
            last_bundle = ar.intern(ids["bundles"], frozenset(batch))
            counts["orders_no_new"] += not batch and not new_pic
            counts["orders_picture_only"] += not batch and bool(new_pic)
            counts["orders_written"] += bool(batch)
        if work and counts["decisions"] <= 2:
            _, d, m, _ = state.clinical_observation()
            counts["first2_defining"] = (d & ~entry[0]).bit_count()
            counts["first2_major"] = (m & ~entry[1]).bit_count()
    _, d, m, _ = state.clinical_observation()
    if entry is not None:
        counts["new_defining"] = (d & ~entry[0]).bit_count()
        counts["new_major"] = (m & ~entry[1]).bit_count()
    if ep.outcome == "dx":
        for bits, expected in [(d, ep.defining_observed), (m, ep.major_observed)]:
            if bits.bit_count() != expected:
                raise ValueError(f"Final evidence and locked v6 reward disagree on {ep.case} {ep.visit} {ep.roll}: {bits.bit_count()} vs {expected}")
    if counts["orders_no_new"] + counts["orders_written"] + counts["orders_picture_only"] != counts["order_actions"]:
        raise ValueError("Order delivery bookkeeping disagrees")
    counts["final_reports_id"] = all_reports
    return steps, [counts[c] for c in EP_COLS] + [sorted(items[c]) for c in LIST_COLS]


def run(stem, charts, identities, out):
    _, sources = input_paths(stem)
    roster, expected = ledger(stem)
    ids, details, output, audit, cache = defaultdict(dict), [], [], Counter(), defaultdict(dict)
    for source, group in roster.groupby("source", sort=False):
        src = sources[source]
        with (reward.DEFAULT_ARCHIVE / src["file"]).open("rb") as stream:
            for ep in group.itertuples():
                stream.seek(ep.byte_offset)
                rec = ar.load_json(stream.readline())
                m = rec["meta"]
                identity = [m["pmcid"], m["task_kind"], m["global_step"] + src["effective_step_offset"],
                            m["run_generation"], m["attempt"], m["rollout_idx"]]
                if identity != [getattr(ep, k) for k in KEY] or identities[ep.case][0] != ep.case_id:
                    raise ValueError(f"Source mismatch at {stem} {ep.byte_offset}")
                steps, values = episode(rec, ep, charts[ep.case], cache[ep.case], ids, audit)
                output.extend(steps)
                details.append(values)
    if len(output) != expected:
        raise ValueError(f"{stem}: {len(output)} workup states instead of {expected}")
    episode_meta = roster.drop(columns=["v6_env_rewards", "local_action_penalties", "kept_turn_indices"]).reset_index(drop=True)
    pd.concat([episode_meta, pd.DataFrame(details, columns=EP_COLS + LIST_COLS)], axis=1).to_parquet(out / f"{stem}-episodes.parquet", index=False)
    pd.DataFrame(output, columns=STEP_COLS).to_parquet(out / f"{stem}-workup.parquet", index=False)
    ar.store_observations(out, stem, ids["obs"])
    (out / f"{stem}-audit.json").write_text(json.dumps(dict(episodes=len(roster), decisions=expected, **audit), indent=2))
    print(stem, len(roster), expected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stems", nargs="+", default=SEEDS)
    parser.add_argument("--out", type=Path, default=OUT / "features")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    charts, identities, audit, _ = reward.load_references(reward.GRPO / "data", reward.DEFAULT_RELEASE, reward.DEFAULT_REPORTS)
    (args.out / "references.json").write_text(json.dumps(audit, indent=2))
    print("Patient references verified", audit["matched_charts_with_reference"], flush=True)
    for stem in args.stems:
        run(stem, charts, identities, args.out)
