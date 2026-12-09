"""Select clinically interpretable GiGPO anchors on patient-disjoint training rollouts."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from anchor_rollouts import FEATURE_SCHEMA, L1, PHASES, feature_hashes
BASELINE = {"history": ("asks",), "workup": ("held3", "reports3", "unread"), "conclude": ("held3", "reports3", "unread")}


def l1_subsets():
    for size in range(1, len(L1)):
        yield from combinations(range(len(L1)), size)


def subset_term(stem, cap, subset):
    return f"{stem}{cap}[{','.join(L1[j] for j in subset)}]"


def candidates(phase):
    options = {(), BASELINE[phase]}
    if phase == "history":
        for depth in ("", "asks", "asks2"):
            for facts in ("", "facts2", "facts3", "hist1", "hist2", "history", "clinicalFacts2", "clinicalFacts3",
                          "clinicalFacts4", "clinicalFacts6", "clinicalFacts8", "clinicalFacts12", "clinicalFactsExact", "clinicalFactsBand"):
                for unknown in ("", "unknown"):
                    options.add(tuple(x for x in (depth, facts, unknown) if x))
    else:
        # Cross attempted orders, written results, the image reading backlog, and history resolution.
        for orders in ("", "orders1", "orders2", "orders3"):
            for written in ("", "written1", "written2", "written3"):
                for image in ((), ("reports2", "unread")):
                    for facts in ((), ("hist2",), ("history",)):
                        options.add(tuple(x for x in (orders, written) if x) + image + facts)
        for x in (("findings",), ("ordered",), ("budget",), ("reports3", "unread"),
                  ("held1", "reports2", "unread"), ("held2", "reports2", "unread"),
                  ("history", "findings"), ("hist2", "findings"), ("history", "ordered"),
                  ("findings", "ordered"), ("history", "findings", "ordered"),
                  ("held3", "reports3", "unread", "budget"), ("held3", "reports3", "unread", "hist2"),
                  ("orders2", "written2", "reports2", "unread", "budget"),
                  ("orders2", "written2", "reports2", "unread", "searched")):
            options.add(x)
        for cap in (1, 2):
            for subset in l1_subsets():
                order = subset_term("orders", cap, subset)
                written = subset_term("written", cap, subset)
                options.update(((order,), (written,), (order, written)))
            for i in range(len(L1)):
                for j in range(len(L1)):
                    options.add((subset_term("orders", cap, (i,)), subset_term("written", cap, (j,))))
        for cap in (1, 2, 3, 6):
            total = "writtenTotal" + str(cap)
            options.update(((total,), (total, "unread"), ("orders2", total), (total, "reports2", "unread")))
    return sorted(options, key=lambda x: (len(x), x))


def name(parts):
    return " + ".join(parts) or "phase only"


def clinical_candidate(phase, parts):
    if phase == "history":
        return any(x.startswith(("facts", "hist", "clinicalFacts")) for x in parts)
    return any(x.startswith(("orders", "written", "held", "reports")) or x in ("ordered", "findings", "unread")
               for x in parts)


def feature_values(frame, phase, bank):
    terms = {k: frame[k].to_numpy(np.int64) for k in
             ("asks", "hist1", "hist2", "history", "findings", "ordered", "unread", "unknown", "searched")}
    terms["budget"] = np.digitize(frame["left"].to_numpy(), [2, 6]).astype(np.int64)
    terms["asks2"] = np.minimum(terms["asks"], 2)
    if phase == "history":
        # During the interview the public concept bits contain only delivered nondemographic facts.
        # Neither defining nor major rubric labels are consulted to construct these features.
        byte_counts = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
        count = byte_counts[bank["public"].view(np.uint8)].sum(axis=1).astype(np.int64)[frame["observation"].to_numpy()]
        terms["clinicalFactsExact"] = count
        terms["clinicalFactsBand"] = np.digitize(count, [1, 3, 6, 10])
        for cap in (2, 3, 4, 6, 8, 12):
            terms["clinicalFacts" + str(cap)] = np.minimum(count, cap)
    for cap in (1, 2, 3):
        terms["facts" + str(cap)] = np.minimum(frame["facts_n"].to_numpy(), cap)
        if phase == "history":
            continue
        terms["reports" + str(cap)] = np.minimum(frame["reports"].to_numpy(), cap)
        for stem, token in (("orders", "o"), ("written", "w"), ("held", "h")):
            packed = np.zeros(len(frame), np.int64)
            for j in range(len(L1)):
                packed = packed * (cap + 1) + np.minimum(frame[token + str(j)].to_numpy(), cap)
            terms[stem + str(cap)] = packed.astype(np.uint16)
            if stem in ("orders", "written") and cap < 3:
                by_l1 = [np.minimum(frame[token + str(j)].to_numpy(), cap).astype(np.uint16) for j in range(len(L1))]
                for subset in l1_subsets():
                    value = np.zeros(len(frame), np.uint16)
                    for j in subset:
                        value = value * (cap + 1) + by_l1[j]
                    terms[subset_term(stem, cap, subset)] = value
    if phase != "history":
        total = frame[[f"w{j}" for j in range(len(L1))]].sum(axis=1).to_numpy()
        for cap in (1, 2, 3, 6):
            terms["writtenTotal" + str(cap)] = np.minimum(total, cap)
    return terms


def encode(parts, features, size):
    """Collision-free integer encoding; compact observed tuples if a product would overflow."""
    code = np.zeros(size, np.int64)
    for key in parts:
        vals = features[key]
        radix = int(vals.max()) + 1
        if (int(code.max()) + 1) * radix > np.iinfo(np.int64).max:
            code = np.unique(code, return_inverse=True)[1]
        code = code * radix + vals
    return code


@njit
def popcount(value):
    count = 0
    while value:
        value &= value - np.uint64(1)
        count += 1
    return count


@njit
def counts(bits, i, j):
    common = union = 0
    for k in range(bits.shape[1]):
        a, b = bits[i, k], bits[j, k]
        common += popcount(a & b)
        union += popcount(a | b)
    return common, union


@njit
def similarity_matrix(starts, stops, observations, public, defining, major, available):
    widths = stops - starts
    scores = np.empty(np.sum(widths * widths), dtype=np.float32)
    offsets = np.empty(len(observations), np.int64)
    columns = np.empty(len(observations), np.int64)
    pos = 0
    for s in range(len(starts)):
        start, stop, width = starts[s], stops[s], widths[s]
        for i in range(start, stop):
            u = observations[i]
            offsets[i] = pos + (i - start) * width
            columns[i] = i - start
            for j in range(i, stop):
                v = observations[j]
                pi, pu = counts(public, u, v)
                di, du = counts(defining, u, v)
                mi, mu = counts(major, u, v)
                denom = max(1, available[u])
                mass = pu + 15 * du + mu / denom
                similarity = (pi + 15 * di + mi / denom) / mass if mass else 1.
                scores[pos + (i - start) * width + j - start] = similarity
                scores[pos + (j - start) * width + i - start] = similarity
        pos += width * width
    return scores, offsets, columns


def clinical_lookup(visit, obs, bank):
    # Only compare within a visit. Many rows have the same observed evidence, so store one
    # similarity per pair of unique states in each visit and reuse it for every candidate.
    pairs, index = np.unique(np.column_stack([visit, obs]), axis=0, return_inverse=True)
    index = index.ravel()
    starts = np.r_[0, np.flatnonzero(np.diff(pairs[:, 0])) + 1]
    stops = np.r_[starts[1:], len(pairs)]
    sims, offsets, columns = similarity_matrix(starts, stops, pairs[:, 1], bank["public"], bank["defining"],
                                                bank["major"], bank["available"])
    return sims, offsets[index], columns[index]


@njit
def evaluate(permutation, visit, key, roll, action, legal, terminal, returns, histories, findings, orders, test,
             similarities, offsets, columns):
    """Exact pair comparisons, with every supported decision receiving one observation-agreement vote."""
    sums = np.zeros((2, 11), dtype=np.float64)
    start = 0
    while start < len(permutation):
        end = start + 1
        first = permutation[start]
        while end < len(permutation):
            j = permutation[end]
            if visit[j] != visit[first] or key[j] != key[first]:
                break
            end += 1
        acc = sums[test[first]]
        n = end - start
        acc[0] += n
        acc[1] += 1
        mean = 0.
        for p in range(start, end):
            mean += returns[permutation[p]]
        mean /= n
        sq = 0.
        for p in range(start, end):
            sq += (returns[permutation[p]] - mean) ** 2
        scale = max(0.125, np.sqrt(sq / max(n - 1, 1))) + 1e-6
        for p in range(start, end):
            i = permutation[p]
            advantage = abs((returns[i] - mean) / scale)
            acc[8] += advantage
            acc[9] += advantage > 1e-6
            siblings = same_clinical = same_findings = same_orders = 0
            similarity_sum = 0.
            signal = matched = False
            for q in range(start, end):
                j = permutation[q]
                if roll[i] == roll[j]:
                    continue
                siblings += 1
                same_f = findings[i] == findings[j]
                same_c = same_f and histories[i] == histories[j]
                same_clinical += same_c
                same_findings += same_f
                same_orders += orders[i] == orders[j]
                sim = similarities[offsets[i] + columns[j]]
                similarity_sum += sim
                if (legal[i] and legal[j] and action[i] != action[j]
                        and abs(terminal[i] - terminal[j]) > 1e-6 and abs(returns[i] - returns[j]) > 1e-6):
                    signal = True
                    if sim >= 0.75:
                        matched = True
            if siblings:
                acc[2] += 1
                acc[3] += signal and advantage > 1e-6
                acc[4] += matched and advantage > 1e-6
                acc[5] += same_clinical / siblings
                acc[6] += same_findings / siblings
                acc[7] += same_orders / siblings
                acc[10] += similarity_sum / siblings
        start = end
    return sums


def summarize(raw):
    n, keys, supported, useful, matched, exact, reports, orders, adv, nonzero, clinical = raw
    signal = useful / n if n else 0.
    fidelity = clinical / supported if supported else 0.
    return dict(rows=int(n), distinct_keys=int(keys), sibling_share=supported / n if n else 0.,
                signal_share=signal, clinical_agreement=fidelity, matched_signal_share=matched / n if n else 0.,
                exact_observation_agreement=exact / supported if supported else 0.,
                report_agreement=reports / supported if supported else 0.,
                order_agreement=orders / supported if supported else 0.,
                mean_abs_step_advantage=adv / n if n else 0., nonzero_advantage_share=nonzero / n if n else 0.,
                score=2 * signal * fidelity / (signal + fidelity) if signal + fidelity else 0.)


def score_phase(frame, phase, seed, bank, specs=None):
    features = feature_values(frame, phase, bank)
    # The visit already includes model step, generation, sampler attempt, case, task and corruption seed.
    visit = frame["visit"].to_numpy() * 2 + frame["retry"].to_numpy()
    arrays = [frame[k].to_numpy() for k in ("roll", "action", "legal", "terminal", "return", "history", "findings", "ordered")]
    test = (frame["fold"].to_numpy() == 0).astype(np.int64)
    lookup = clinical_lookup(visit, frame["observation"].to_numpy(), bank)
    rows = []
    for parts in (candidates(phase) if specs is None else specs):
        key = encode(parts, features, len(visit))
        perm = np.lexsort((key, visit))
        scores = evaluate(perm, visit, key, *arrays, test, *lookup)
        for split, values in zip(("development", "holdout", "all"), [scores[0], scores[1], scores.sum(axis=0)]):
            rows.append(dict(seed=seed, phase=phase, candidate=name(parts), split=split,
                             selectable=clinical_candidate(phase, parts), components=len(parts), **summarize(values)))
    return rows


def rank(frame):
    eligible = frame.selectable | (frame.candidate == "phase only")
    return (frame[eligible].groupby("candidate", as_index=False).agg(score=("score", "mean"), components=("components", "first"))
            .sort_values(["score", "components", "candidate"], ascending=[False, True, True], kind="stable"))


def macro(frame, phase, candidate, split):
    subset = frame[(frame.phase == phase) & (frame.candidate == candidate) & (frame.split == split)]
    return subset[["sibling_share", "signal_share", "clinical_agreement", "matched_signal_share", "mean_abs_step_advantage", "score"]].mean()


def candidate_ranking(scores):
    metrics = ["signal_share", "clinical_agreement", "matched_signal_share", "score"]
    keys = ["phase", "candidate", "selectable", "components"]
    avg = scores.groupby(keys + ["split"])[metrics].mean()
    ranking = avg.xs("development", level="split").add_prefix("development_").join(
        avg.xs("holdout", level="split").add_prefix("holdout_")).reset_index()
    ranking["eligible_for_selection"] = ranking.selectable | (ranking.candidate == "phase only")
    ranking = ranking.sort_values(["phase", "eligible_for_selection", "development_score", "components", "candidate"],
                                  ascending=[True, False, False, True, True])
    ranking["development_rank"] = pd.array([None] * len(ranking), dtype="Int64")
    ranking["on_development_frontier"] = False
    for _, phase in ranking[ranking.eligible_for_selection].groupby("phase", sort=False):
        points = phase[["development_signal_share", "development_clinical_agreement"]].to_numpy()
        frontier = [not ((points >= point).all(axis=1) & (points > point).any(axis=1)).any() for point in points]
        ranking.loc[phase.index, "on_development_frontier"] = frontier
        ranking.loc[phase.index, "development_rank"] = range(1, len(phase) + 1)
    return ranking


def write_outputs(scores, audits, out):
    out.mkdir(parents=True, exist_ok=True)
    # The published per-model precision is also the input to selection, so the CSV reproduces the ranking.
    scores = scores.round(8).sort_values(["seed", "phase", "components", "candidate", "split"], kind="stable")
    scores.to_csv(out / "candidates.csv", index=False, float_format="%.8f")
    ranking = candidate_ranking(scores)
    ranking.to_csv(out / "ranking.csv", index=False, float_format="%.8f")
    winners = {}
    for phase in PHASES:
        dev = scores[(scores.phase == phase) & (scores.split == "development")]
        ranked = rank(dev)
        winner = ranked.iloc[0].candidate
        components = next(parts for parts in candidates(phase) if name(parts) == winner)
        raw_best = (ranking[(ranking.phase == phase) & ranking.selectable]
                    .sort_values(["development_signal_share", "components", "candidate"], ascending=[False, True, True]).iloc[0])
        winners[phase] = dict(components=list(components), development_score=float(ranked.iloc[0].score),
                              holdout=macro(scores, phase, winner, "holdout").to_dict(),
                              runner_up=ranked.iloc[1].candidate, runner_up_score=float(ranked.iloc[1].score),
                              highest_development_signal_key=raw_best.candidate,
                              best_clinical_candidate=ranked[ranked.candidate != "phase only"].iloc[0].candidate,
                              leave_one_seed_out={str(seed): rank(dev[dev.seed != seed]).iloc[0].candidate
                                                  for seed in sorted(dev.seed.unique())})
    result = {"arm": audits[0]["arm"], "key_evidence_version": 5, "always_include": ["phase", "conclude_retry"],
              "bucket_caps": "A numeric suffix caps each count independently at that integer.",
              "signal": "Independent legal actions, distinct v5 terminal and discounted returns, nonzero step advantage",
              "clinical_similarity": "Weighted Jaccard of delivered evidence. Public concept 1, defining annotation 15, major annotation 1/M.",
              "objective": "Mean across seeds of harmonic mean of signal share and clinical overlap in development",
              "l1_order": L1, "selection_split": "sha256(pmcid) first 4 bytes big-endian modulo 5 != 0",
              "held_out_split": "modulo 5 == 0", "winners": winners, "models": audits}
    (out / "selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_report(scores, audits, winners, out)


DESCRIPTION = {
    "asks": "exact number of interview turns spent", "asks2": "interview turns spent, capped at two",
    "facts2": "number of revealed patient facts, capped at two", "facts3": "number of revealed patient facts, capped at three",
    "hist1": "which patient-history sections have supplied a fact", "hist2": "revealed fact counts per history section, capped at two",
    "history": "set of revealed patient fact IDs and patient-declared unknown topics",
    "findings": "sets of distinct written findings and still-unread image studies in hand",
    "ordered": "set of previously accepted test categories and exam items",
    "unread": "whether an image study in hand still awaits its written report",
    "budget": "remaining workup turns in bands of 0–1, 2–5 and 6 or more",
    "searched": "whether a search has already been performed", "unknown": "whether the patient has reported any unknown topic",
}


def describe(token):
    if token in DESCRIPTION:
        return DESCRIPTION[token]
    if token.startswith("clinicalFacts"):
        suffix = token[len("clinicalFacts"):]
        if suffix == "2":
            return "the count of revealed nondemographic patient facts in three bins (0, 1, 2 or more)"
        if suffix == "Exact":
            return "exact count of revealed nondemographic patient facts"
        if suffix == "Band":
            return "revealed nondemographic patient facts in bins 0, 1–2, 3–5, 6–9 and 10+"
        return f"number of revealed nondemographic patient facts, capped at {suffix}"
    base, _, subset = token.partition("[")
    stem, cap = base[:-1], base[-1]
    label = {"orders": "accepted order turns per L1 category", "written": "distinct written results received per L1 category",
             "writtenTotal": "total number of distinct written results received",
             "held": "distinct results held per L1 category, including pictures", "reports": "image-linked written reports received"}[stem]
    if subset:
        label += " (" + ", ".join(subset.rstrip("]").replace("_", " ").split(",")) + ")"
    if stem == "written" and cap == "1":
        categories = subset.rstrip("]").replace("_", " ").split(",") if subset else L1
        return "one yes/no flag per category for having received a written result (" + ", ".join(categories) + ")"
    return f"{label}, capped at {cap}"


def write_report(scores, audits, winners, out):
    arm = audits[0]["arm"]
    total_episodes = sum(a["totals"]["episodes_read"] for a in audits)
    eligible_episodes = sum(a["totals"]["eligible_episodes"] for a in audits)
    eligible_turns = sum(a["totals"]["eligible_turns"] for a in audits)
    lines = ["# Clinical anchor search across three " + ("GiGPO" if arm == "gigpo" else "GRPO") + " training models", "",
             f"The search read {total_episodes:,} training rollouts. The v5 reward applied to {eligible_episodes:,} of them, "
             f"yielding {eligible_turns:,} decisions for comparing {sum(len(candidates(p)) for p in PHASES)} candidate–phase combinations.", "",
             "## Selected pre-action keys", "",
             "Every key includes the phase. A concluding turn also includes whether the policy is retrying its final action. "
             "The five L1 categories are laboratory, pathology, imaging, physiologic tests and physical examination.", ""]
    for phase in PHASES:
        parts = winners[phase]["components"]
        lines.append(f"- **{phase.capitalize()}** uses " + (", plus ".join(map(describe, parts)) if parts else
                     ("phase and the conclusion-retry flag" if phase == "conclude" else "phase alone")) + ".")
    lines += ["", "### Closest alternatives on development articles", "",
              "| Phase | Selected key | Balanced score | Next eligible key | Balanced score |",
              "| --- | --- | ---: | --- | ---: |"]
    for phase, winner in winners.items():
        lines.append(f"| {phase} | {name(winner['components'])} | {winner['development_score']:.6f} | "
                     f"{winner['runner_up']} | {winner['runner_up_score']:.6f} |")
    if winners["history"]["development_score"] == winners["history"]["runner_up_score"]:
        lines += ["", "The two leading history keys tied at the precision used for ranking. "
                  "The deterministic tie rule selected the first of them."]
    lines += ["", "## Held-out comparisons", "",
              "Percentages below give each model equal weight. Signal is the share of all decisions with a qualifying comparison. "
              "Clinical overlap is the average similarity of evidence held by cross-rollout partners. The high-overlap column counts a signal only if at least one qualifying partner has 75% weighted evidence overlap.", "",
              "| Phase | Key | Has sibling | Signal | Clinical overlap | High-overlap signal | Mean absolute step advantage | Balanced score |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for phase in PHASES:
        mandatory = "Phase and retry flag" if phase == "conclude" else "Phase only"
        comparisons = [(mandatory, "phase only")] if winners[phase]["components"] else []
        comparisons.append(("Reconstructed v8", name(BASELINE[phase])))
        if phase != "history":
            comparisons.extend([("L1 orders, capped at 2", "orders2"),
                                ("All written reports, capped at 2", "writtenTotal2"),
                                ("Written results by L1, capped at 2", "written2"),
                                ("L1 orders and written results, both capped at 2", "orders2 + written2"),
                                ("Image reports and unread flag", "reports3 + unread")])
        raw = winners[phase]["highest_development_signal_key"]
        if raw != name(winners[phase]["components"]):
            comparisons.append(("Highest development signal among clinical keys (" + raw + ")", raw))
        selected = "Selected" if winners[phase]["components"] else "Selected (" + mandatory.lower() + ")"
        for label, candidate in comparisons + [(selected, name(winners[phase]["components"]))]:
            s = macro(scores, phase, candidate, "holdout")
            lines.append(f"| {phase} | {label} | {s.sibling_share:.1%} | {s.signal_share:.1%} | {s.clinical_agreement:.1%} | "
                         f"{s.matched_signal_share:.1%} | {s.mean_abs_step_advantage:.3f} | {s.score:.3f} |")
    lines += ["", "### Selected key by model on held-out articles", "",
              "| Seed | Phase | Decisions | Signal | Clinical overlap | Balanced score | Winner when this seed was excluded from development |",
              "| ---: | --- | ---: | ---: | ---: | ---: | --- |"]
    for phase in PHASES:
        for r in scores[(scores.phase == phase) & (scores.split == "holdout") &
                        (scores.candidate == name(winners[phase]["components"]))].itertuples():
            other = winners[phase]["leave_one_seed_out"][str(r.seed)]
            lines.append(f"| {r.seed} | {phase} | {r.rows:,} | {r.signal_share:.1%} | {r.clinical_agreement:.1%} | {r.score:.3f} | {other} |")
    lines += ["", "## Training archive coverage", "",
              "| Seed | Raw episodes | Raw turns | Effective episodes | Corruption | Mismatch exit | Eligible episodes | Gate turns in eligible episodes | Ranked decisions |",
              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for audit in audits:
        s = audit["totals"]
        lines.append(f"| {audit['seed']} | {s['episodes_read']:,} | {s['turns_read']:,} | {audit['effective_episodes']:,} | "
                     f"{s.get('incompatible_corruption',0):,} | {s.get('incompatible_mismatch_exit',0):,} | {s['eligible_episodes']:,} | "
                     f"{s['legacy_gate_turns_in_eligible_episodes']:,} | {s['eligible_turns']:,} |")
    prefix = ("Seed 1 was initialized from an additional 32-step GiGPO checkpoint. Its 4,608 parent rollouts are included once, with separate visit IDs. "
              if audits[0]["steps"] == 288 else "")
    def total(field):
        return sum(a["totals"].get(field, 0) for a in audits)
    lines += ["", "All 256 steps in each main v7 training run were read, including the recorded continuation generations. " + prefix +
              "The extractor checks 144 unique effective episodes per step. V5 supports answerable and out-of-knowledge visits. "
              "Historical corruption tasks and mismatch exits are counted above. Legacy gate turns can deliver previously pending images. "
              "The extractor updates the evidence when those deliveries occur and omits the gate decisions from the v5 comparison.", "",
              f"The replay joined {total('pictures_joined_to_batch'):,} displayed study pictures to their delivered batch. "
              f"Of {total('visible_result_events'):,} order-result events, {total('ambiguous_visible_results'):,} retained an ambiguous chart binding "
              f"and {total('unmatched_visible_results'):,} had no chart match. Their public descriptions are retained. Crediting every plausible "
              f"ambiguous written binding changed coverage in {total('positive_dx_sensitive_to_ambiguous_text'):,} positive diagnoses. "
              f"Of positive diagnoses, {total('positive_dx_scored'):,} had obtainable reference evidence, "
              f"{total('positive_dx_no_obtainable_evidence'):,} had none obtainable and {total('positive_dx_no_case_reference'):,} had no case reference.", "",
              "## How candidates were selected", "",
              f"The search evaluated {len(candidates('history'))} history keys and {len(candidates('workup'))} keys each for workup and conclusion. "
              "They cover five-way L1 order counts, written results, all returned results, image reports, unread pictures, "
              "patient-history granularity and remaining workup budget. The search also tests every nonempty L1 subset for orders and written results "
              "at presence and 2-or-more resolution, and pairs individual order categories with individual result categories. "
              "Each accepted order turn increments each represented L1 category once, "
              "including orders returning no results. Written findings appear only on delivery. A specialist’s written report changes an unread study into a reported finding.", "",
              "Rows can share an anchor only within the same training visit, phase and conclusion-retry state. A signal opportunity requires a legal action, "
              "a different legal action in another rollout, different v5 terminal rewards and different discounted returns (absolute difference above 1e-6), "
              "and a nonzero step advantage for the row. Order decisions use sorted accepted categories or exam items, and consults use specialist type. "
              "Free-text questions, searches and diagnoses are each grouped by verb to avoid counting rewordings as different decisions. "
              "Repeated turns from one rollout cannot supply their own comparison.", "",
              "Clinical overlap uses weighted Jaccard similarity (weight shared divided by weight present in either observation). "
              "Each revealed nondemographic history fact, written finding and unread study contributes 1. An obtained rubric-defined defining finding "
              "adds 15, and each obtained major adds 1 divided by the number of obtainable majors for that case. When both observations contain no evidence, "
              "their overlap is 1. Rubric labels influence evaluation only. Demographics are constant within a visit. Unknown-topic wording is excluded from "
              "the overlap score. Exact equality, including unknown-topic wording, and exact order-set agreement are also reported in the CSV. "
              "Each supported decision contributes the mean similarity across its cross-rollout partners, regardless of how many it has.", "",
              "The balanced score is the harmonic mean of signal share and clinical overlap. Eligible history keys contain a patient-fact feature. "
              "Workup and concluding candidates add an order or received-evidence feature. The mandatory phase/retry key is also eligible so a near-constant "
              "clinical field must earn its place by improving development performance. A pure depth or budget key is a control. "
              "The winner maximizes the mean development score across seeds, "
              "with ties going to fewer components and then lexical order. A fifth of article hash buckets was reserved before ranking, identically across seeds. "
              "The per-model table also shows the choice obtained by withholding that model from development.", "",
              "V5 terminal prices are recomputed from the submitted diagnosis, observable evidence and visit-specific abstention price. "
              "Only evaluation uses terminal scores. Step returns discount the recomputed terminal by 0.99 per remaining nongate decision and charge a local "
              "0.01 for a recorded forfeited action. The step advantage uses the within-anchor mean and sample standard deviation, floored at 0.125, "
              "with epsilon 1e-6. These are counterfactual signals on fixed trajectories collected under the historical integrity-check environment. "
              "An on-policy comparison would be needed to measure changes in diagnostic accuracy.", "",
              "The complete [candidate ranking](ranking.csv) includes the development Pareto frontier. Each frontier key offers a trade-off "
              "for which improving signal or clinical overlap requires giving up some of the other. Per-seed development, holdout and all-row metrics "
              "are in [candidates.csv](candidates.csv). "
              "The chosen components, fold rule and input hashes are in [selection.json](selection.json).", "",
              "## Reproduce", "", "From the GRPO directory, set the three paths to the archive root, feature cache and output directory.", "",
              "```bash", f'python tools/anchor_rollouts.py --archive "$ARCHIVE" --arm {arm} --out "$FEATURES"',
              f'python tools/search_anchor_keys.py --features "$FEATURES" --arm {arm} --out "$RESULTS"', "```", "",
              "The extractor accepts `--seed1-prefix` when the 32-step parent archive has been moved. "
              "[Rollout extraction](../../tools/anchor_rollouts.py) · [Key search](../../tools/search_anchor_keys.py) · [V5 reward](../key-evidence-reward-v5.md)", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--arm", choices=["grpo", "gigpo"], required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows, audits = [], []
    for seed in (1, 2, 3):
        stem = f"{args.arm}-{seed}"
        audit = json.loads((args.features / f"{stem}.json").read_text(encoding="utf-8"))
        if (audit["arm"], audit["seed"]) != (args.arm, seed):
            raise ValueError(f"Wrong cohort for {stem}")
        if audit.get("schema") != FEATURE_SCHEMA or audit.get("feature_sha256") != feature_hashes(args.features, stem):
            raise ValueError(f"Incomplete or incompatible feature cache for {stem}; rerun anchor_rollouts.py")
        if audits and audits[0]["input_sha256"] != audit["input_sha256"]:
            raise ValueError("The seed archives were extracted against different clinical references")
        frame = pd.read_parquet(args.features / f"{stem}.parquet")
        if len(frame) != audit["totals"]["eligible_turns"]:
            raise ValueError(f"Incomplete extracted decisions for {stem}")
        audits.append(audit)
        with np.load(args.features / f"{stem}-observations.npz") as data:
            bank = dict(data)
        for i, phase in enumerate(PHASES):
            rows.extend(score_phase(frame[frame.phase == i], phase, seed, bank))
            print(stem, phase, "scored", flush=True)
    write_outputs(pd.DataFrame(rows), audits, args.out)


if __name__ == "__main__":
    main()
