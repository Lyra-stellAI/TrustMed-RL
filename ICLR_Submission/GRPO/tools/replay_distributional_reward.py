"""Rescore the archived GiGPO and GRPO training visits against patient-specific evidence."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import anchor_rollouts as archive
from anchor_rollouts import gx, ke, load_json


GRPO = archive.GRPO
ROOT = GRPO.parents[1]
DEFAULT_RELEASE = GRPO / "data/rl_reextracted_20261208"
DEFAULT_ARCHIVE = ROOT / "runs/hf_telemetry_v7_seed1_seed2"
DEFAULT_REPORTS = ROOT / "Dataset/RareArena_parquet/case_reports.parquet"
DEFAULT_OUT = ROOT / "analysis/rl_distributional_reward_20261208"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_references(data, release, reports):
    index = release / "case_index.csv"
    with index.open(encoding="utf-8-sig", newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["dataset_split"] == "rl_train"]
    by_patient = {(r["pmcid"], r["rarearena_case_id"]): r for r in cases if r["rarearena_case_id"]}
    if len(by_patient) != sum(bool(r["rarearena_case_id"]) for r in cases):
        raise ValueError("Duplicate RareArena patient in training index")
    bank_file = release / "reward_references_20261206/key_evidence_rl_train.jsonl"
    charts, hashes = archive.load_charts(data, rubric_path=bank_file)
    bank = charts.bank
    papers = {r["pmcid"] for r in cases}
    profiles = pq.read_table(data / "profiles.parquet", columns=["pmcid", "case_report"]).to_pylist()
    texts = {r["pmcid"]: " ".join(r["case_report"].split()) for r in profiles if r["pmcid"] in papers}
    selected, identities = {}, {}
    by_article = defaultdict(list)
    for patient in cases:
        by_article[patient["pmcid"]].append(patient)
    patient_map = {}
    for batch in pq.ParquetFile(reports).iter_batches(columns=["pmcid", "case_records"], batch_size=128):
        for paper in batch.to_pylist():
            pmcid = paper["pmcid"]
            if pmcid not in papers:
                continue
            matches = [p["case_id"] for p in (paper["case_records"] or [])
                       if " ".join((p["case_report"] or "").split()) == texts[pmcid]]
            if len(matches) != 1 or pmcid in identities:
                raise ValueError(f"Archived chart must identify exactly one RareArena patient: {pmcid}")
            case = by_patient[pmcid, matches[0]]
            reference = case["historical_reward_case_id"]
            siblings = by_article[pmcid]
            if len(siblings) > 1 or case["case_id"] != pmcid or reference != pmcid:
                patient_map[pmcid] = dict(report_sha256=ke.report_digest(texts[pmcid]), archived_patient=case["case_id"],
                                          patients={r["case_id"]: r["historical_reward_case_id"] or None for r in siblings})
            if reference:
                rubric = ke.rubric_for_chart(bank, {"pmcid": pmcid, "case_report": texts[pmcid]}, patient_map)
                if not rubric or rubric["evidence"] != bank[reference]["evidence"] or rubric["pmcid"] != pmcid:
                    raise ValueError(f"Live and archived patient references disagree for {pmcid}")
                selected[pmcid] = rubric
            identities[pmcid] = (case["case_id"], matches[0], reference or None)
    if identities.keys() != papers or len({v[0] for v in identities.values()}) != len(identities):
        raise ValueError("Missing or duplicate match for an archived chart")
    charts.bank = selected
    hashes.update(patient_index=file_hash(index), rarearena_case_reports=file_hash(reports))
    audit = dict(release_patients=len(cases), evidence_references=len(bank), article_charts=len(identities),
                 release_patients_without_reference=sum(not r["historical_reward_case_id"] for r in cases),
                 matched_charts_with_reference=len(selected), inputs=hashes)
    return charts, identities, audit, {"rubric_sha256": hashes["rubric"], "articles": patient_map}


def observe(record, chart, audit):
    """Replay public deliveries up to the final decision and verify facts against the archived deck."""
    state = archive.VisitState(record, chart)
    for turn in record["turns"]:
        if turn["phase"] != "gate":
            state.flush_pictures(audit)
        if turn["verb"] in ("final_diagnosis", "defer_to_human"):
            break
        state.observe(turn, audit)
    facts = {f["fact_id"] for f in record["deck_final"]["known_facts"]
             if f["fact_id"] in chart.ep.fact_index and
             archive.norm(f["atomic_fact"]) == archive.norm(chart.ep.fact_index[f["fact_id"]]["atomic_fact"])}
    rubric = chart.rubric
    cid = rubric["case_id"] if rubric else record["meta"]["pmcid"]
    def measurement(delivered):
        return ke.measure_chart(rubric, cid, chart.ep.records, delivered, chart.ep.fact_index, facts, version=6)
    lower = measurement(state.delivered_rids)
    upper = measurement(state.delivered_rids | state.ambiguous_rids) if state.ambiguous_rids else lower
    return lower, upper


def ablation_sources(directory):
    paths = sorted(directory.glob("telemetry*/episodes/trajectories.jsonl"))
    chunks = []
    last_lineage = None
    for path in paths:
        telemetry = path.parents[1]
        knobs = load_json((telemetry / "launch_knobs.json").read_bytes())
        if (knobs["ALGO"], int(knobs["SEED_IDX"])) != ("gigpo", 2):
            raise ValueError(f"Wrong ablation identity at {path}")
        lineage = load_json((telemetry / "lineage.json").read_bytes())["lineage"]
        lineage = sorted((r["from_step"], r["generation"]) for r in lineage)
        checkpoint = re.search(r"/global_step_(\d+)$", knobs["SFT_CKPT"])
        offset = int(checkpoint[1]) if checkpoint else 0
        if not offset:
            last_lineage = lineage
        chunks.append((path, offset, lineage))
    if not chunks:
        raise FileNotFoundError(directory)
    # Two ablations exported a checkpoint and restarted their local step counter at zero.
    restart = next((offset for _, offset, _ in chunks if offset), None)
    return [(p, offset, lin if offset else last_lineage, None if offset else restart)
            for p, offset, lin in chunks]


def cohorts(location, include_ablations):
    for arm in ("gigpo", "grpo"):
        for seed in (1, 2, 3):
            sources, first_step, _ = archive.training_sources(location, arm, seed)
            yield arm, seed, "main", first_step, [(p, offset, lin, None) for p, offset, lin in sources]
    if include_ablations:
        for directory in sorted(location.glob("gigpo-seed2-v7-*")):
            yield "gigpo", 2, directory.name.removeprefix("gigpo-seed2-v7-"), 0, ablation_sources(directory)


def final_step_blocks(path):
    """Find the surviving step blocks when a restarted checkpoint kept its generation number."""
    starts, rewinds = {}, []
    previous = None
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream):
            if not line.strip():
                continue
            step = int(load_json(line)["meta"]["global_step"])
            if step != previous:
                if previous is not None and step < previous:
                    rewinds.append({"line": line_no + 1, "from_step": previous, "restart_step": step})
                    for superseded in [s for s in starts if s >= step]:
                        del starts[superseded]
                starts[step] = line_no
                previous = step
    return starts, rewinds


def replay_episode(rec, chart, row, rho, pen_coef, audit):
    meta, mt = rec["meta"], rec["metrics"]
    prices = mt["reward_matrix"]
    kind, task = mt["outcome_kind"], meta["task_kind"]
    historical = float(mt["terminal_reward"])
    row.update(historical_terminal=historical, historical_episode_return=historical + mt["step_reward_sum"],
               diagnosis_score=float(mt["outcome_reward"]) if kind == "dx" else None)
    if task == "corrupt" or mt.get("corruption_armed") or mt.get("corruption_exposed") or rec.get("corruption"):
        row["status"] = "legacy_corruption"
        return
    if kind in ("defer_mismatch", "defer_mismatch_claimed"):
        row["status"] = "legacy_mismatch_exit"
        return
    if task not in ("answer", "ook") or kind not in ("dx", "defer_ook", "format_failure"):
        raise ValueError(f"Unexpected clean task or outcome: {task}, {kind}")
    board = gx.validate_rewards(dict(coverage_mode="key_evidence", key_evidence_version=6, key_evidence_rho=rho,
                                     ook=prices["ook"], false_ook=prices.get("false_ook", prices.get("false_exit", 0.0)),
                                     format_failure=prices.get("format_failure", 0.0)))
    metrics = {k: mt.get(k) for k in ("outcome_kind", "outcome_reward", "workup_turns")}
    projected = {"meta": meta, "metrics": metrics}
    if kind == "dx":
        if chart is None:
            lower = upper = ke.measure_sources(None, meta["pmcid"], (), (), version=6)
        else:
            lower, upper = observe(rec, chart, audit)
        for tier in ke.TIERS:
            for field in ("available", "observed"):
                key = f"{tier}_{field}"
                row[key] = lower[key]
            row[tier + "_observed_upper"] = upper[tier + "_observed"]
        row.update(evidence_status=lower["status"], coverage=lower["coverage"], coverage_upper=upper["coverage"])
        metrics["key_evidence"] = upper
        row["terminal_upper"] = gx.terminal_reward(projected, board)
        metrics["key_evidence"] = lower
    terminal = gx.terminal_reward(projected, board)
    row["terminal_lower"] = terminal
    row.setdefault("terminal_upper", terminal)
    if row["terminal_upper"] != terminal:
        row["status"] = "ambiguous_evidence"
        return

    kept = [(i, t) for i, t in enumerate(rec["turns"]) if t["phase"] != "gate"]
    costs = [float(t.get("reward") or 0) for _, t in kept]
    local = rec["budgets"].get("local_penalty", False)
    # In local-penalty mode the trainer deducts an invalid action only on its own row.
    local_cost = [-pen_coef if local and v < 0 else 0.0 for v in costs]
    stream = [0.0 if local and v < 0 else v for v in costs]
    stream[-1] += terminal
    row.update(status="scored", v6_terminal=terminal, kept_turn_indices=[i for i, _ in kept],
               v6_env_rewards=stream, local_action_penalties=local_cost,
               v6_env_return=sum(stream), v6_episode_return=sum(stream) + sum(local_cost))


STRINGS = ("algorithm", "variant", "stage", "article", "case_id", "rarearena_case_id", "reference_case_id",
           "task", "corrupt_seed", "outcome", "status", "evidence_status")
INTS = ("seed", "step", "generation", "attempt", "rollout", "defining_available", "major_available",
        "defining_observed", "major_observed", "defining_observed_upper", "major_observed_upper")
NUMBERS = ("diagnosis_score", "historical_terminal", "historical_episode_return", "coverage", "coverage_upper",
           "terminal_lower", "terminal_upper", "v6_terminal", "v6_env_return", "v6_episode_return")
SCHEMA = pa.schema([(k, pa.string()) for k in STRINGS] + [(k, pa.int32()) for k in INTS]
                   + [(k, pa.float64()) for k in NUMBERS]
                   + [("kept_turn_indices", pa.list_(pa.int32())), ("v6_env_rewards", pa.list_(pa.float64())),
                      ("local_action_penalties", pa.list_(pa.float64()))])


def score_run(arm, seed, variant, first_step, sources, charts, identities, writer, rho):
    seen, steps, inputs, buffer = set(), Counter(), [], []
    for path, offset, lineage, stop in sources:
        stats, digest = Counter(), hashlib.sha256()
        knobs = load_json((path.parents[1] / "launch_knobs.json").read_bytes())
        pen_coef = float(knobs.get("PEN_COEF") or abs(float(knobs.get("FORFEIT_PENALTY") or -0.1)))
        starts, rewinds = final_step_blocks(path) if offset > 0 else ({}, [])
        with path.open("rb") as stream:
            for line_no, line in enumerate(stream):
                digest.update(line)
                if not line.strip():
                    continue
                rec = load_json(line)
                meta, b = rec["meta"], rec["budgets"]
                local_step, gen = int(meta["global_step"]), int(meta["run_generation"])
                stats["raw_episodes"] += 1
                if (rewinds and (local_step not in starts or line_no < starts[local_step])
                        or (stop is not None and local_step >= stop)
                        or gen != max((s, g) for s, g in lineage if s <= local_step)[1]):
                    stats["superseded"] += 1
                    continue
                step = local_step + offset
                article, task = meta["pmcid"], meta["task_kind"]
                attempt, roll = int(meta["attempt"]), int(meta["rollout_idx"])
                corrupt_seed = str(b.get("corrupt_seed"))
                uid = (step, gen, article, task, corrupt_seed, attempt, roll)
                if uid in seen:
                    raise ValueError(f"Duplicate effective rollout {uid} in {path}")
                seen.add(uid)
                steps[step] += 1
                case, rarearena, reference = identities.get(article, (None, None, None))
                row = dict(algorithm=arm, seed=seed, variant=variant, stage="warm_start" if step < 0 else "training",
                           step=step, generation=gen, attempt=attempt,
                           rollout=roll, article=article, case_id=case, rarearena_case_id=rarearena,
                           reference_case_id=reference, task=task, corrupt_seed=corrupt_seed,
                           outcome=rec["metrics"]["outcome_kind"])
                replay_episode(rec, charts[article] if reference else None, row, rho, pen_coef, stats)
                stats[row["status"]] += 1
                buffer.append(row)
                if len(buffer) >= 2048:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                    buffer.clear()
        inputs.append(dict(path=str(path), step_offset=offset, stop_before_local_step=stop, lineage=lineage, rewinds=rewinds,
                           sha256=digest.hexdigest(), counts=dict(stats)))
        print(arm, seed, variant, path.parents[1].name, dict((k, stats[k]) for k in
              ("raw_episodes", "superseded", "scored", "ambiguous_evidence")), flush=True)
    if buffer:
        writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
    if set(steps) != set(range(first_step, 256)) or set(steps.values()) != {144}:
        raise ValueError(f"Incomplete training lineage for {arm}/{seed}/{variant}: {dict(sorted(steps.items()))}")
    return dict(algorithm=arm, seed=seed, variant=variant, effective_episodes=len(seen), steps=len(steps), files=inputs)


def summarize(group):
    scored = group[group.status == "scored"]
    dx = scored[scored.outcome == "dx"]
    graded = dx[(dx.diagnosis_score > 0) & (dx.evidence_status == "scored")]
    referenced = scored[scored.reference_case_id.notna()]
    return dict(episodes=len(group), scored=len(scored), patients=scored.case_id.nunique(),
                legacy_corruption=(group.status == "legacy_corruption").sum(),
                legacy_mismatch_exit=(group.status == "legacy_mismatch_exit").sum(),
                ambiguous_reward=(group.status == "ambiguous_evidence").sum(),
                scored_with_patient_reference=len(referenced),
                mean_v6_return_with_patient_reference=referenced.v6_episode_return.mean(),
                diagnoses=len(dx), diagnoses_with_obtainable_evidence=(dx.evidence_status == "scored").sum(),
                diagnoses_without_obtainable_evidence=(dx.evidence_status == "no_obtainable_evidence").sum(),
                diagnoses_without_reference=(dx.evidence_status == "no_case_reference").sum(),
                positive_diagnoses_with_obtainable_evidence=len(graded), mean_coverage_positive_obtainable=graded.coverage.mean(),
                mean_dx_terminal=dx.v6_terminal.mean(), mean_historical_terminal=scored.historical_terminal.mean(),
                mean_v6_terminal=scored.v6_terminal.mean(), mean_historical_episode_return=scored.historical_episode_return.mean(),
                mean_v6_episode_return=scored.v6_episode_return.mean(), mean_v6_env_return=scored.v6_env_return.mean())


def summarize_patients(df, index):
    """One row per released training patient, including patients with no historical rollout."""
    cases = pd.read_csv(index, dtype=str, keep_default_na=False)
    patients = cases.loc[cases.dataset_split == "rl_train",
                         ["case_id", "pmcid", "rarearena_case_id", "historical_reward_case_id"]].set_index("case_id")
    main = df[(df.variant == "main") & (df.stage == "training") & df.case_id.notna()]
    for arm in ("gigpo", "grpo"):
        per_case = main[main.algorithm == arm].groupby("case_id").agg(
            episodes=("outcome", "size"), scored=("v6_terminal", "count"),
            mean_terminal=("v6_terminal", "mean"), mean_episode_return=("v6_episode_return", "mean"))
        patients = patients.join(per_case.add_prefix(arm + "_"), validate="one_to_one")
        counts = [arm + "_episodes", arm + "_scored"]
        patients[counts] = patients[counts].fillna(0).astype(int)
    return patients.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=GRPO / "data")
    parser.add_argument("--release", type=Path, default=DEFAULT_RELEASE)
    parser.add_argument("--rarearena", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rho", type=ke.validate_rho, default=ke.DEFAULT_RHO)
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--write-patient-map", type=Path, help="Publish the verified identity map for live chart lookup")
    args = parser.parse_args()
    charts, identities, refs, patient_map = load_references(args.data, args.release, args.rarearena)
    if args.write_patient_map:
        with TemporaryDirectory(dir=args.write_patient_map.parent) as temp:
            path = Path(temp) / args.write_patient_map.name
            path.write_bytes((json.dumps(patient_map, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            path.replace(args.write_patient_map)
        refs["inputs"]["patient_map"] = file_hash(args.write_patient_map)
    print("Matched archived charts", refs["article_charts"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as scratch:
        stage = Path(scratch)
        episodes = stage / "episode_rewards.parquet"
        with pq.ParquetWriter(episodes, SCHEMA, compression="zstd") as writer:
            runs = [score_run(*cohort, charts, identities, writer, args.rho)
                    for cohort in cohorts(args.archive, args.include_ablations)]
        df = pq.read_table(episodes, columns=list(STRINGS + INTS + NUMBERS)).to_pandas()
        tables = []
        for keys, dest in [(("variant", "stage", "algorithm"), "by_algorithm.csv"),
                           (("variant", "stage", "algorithm", "seed"), "by_seed.csv")]:
            rows = [dict(zip(keys, values), **summarize(group)) for values, group in df.groupby(list(keys))]
            pd.DataFrame(rows).to_csv(stage / dest, index=False)
            tables.append(dest)
        summarize_patients(df, args.release / "case_index.csv").to_csv(stage / "by_patient.csv", index=False)
        tables.append("by_patient.csv")
        manifest = dict(reward_version=6, rho=args.rho, episode_rows=len(df), reference=refs, runs=runs,
                        archives=str(args.archive), release=str(args.release), rarearena=str(args.rarearena),
                        definitions={
                            "diagnosis_score": "Archived outcome_reward for a submitted diagnosis.",
                            "coverage": "Unique prediagnosis defining and major findings matched to the served chart. Null for no obtainable evidence or non-diagnoses.",
                            "terminal_lower_upper": "Confirmed and maximum possible terminal rewards under ambiguous visible report text. Exact columns are null if these differ.",
                            "historical_episode_return": "Original logged terminal plus the original recorded step reward sum, including historical gate steps.",
                            "v6_env_return": "Undiscounted sum of the returned environment rewards, including the v6 terminal on the last retained action.",
                            "v6_episode_return": "Environment return plus row-local invalid action charges. Legacy integrity-gate actions are removed.",
                            "kept_turn_indices": "Zero-based indices in the source episode, aligned with v6_env_rewards and local_action_penalties.",
                            "status": "scored means an exact compatible price. Corruption and mismatch outcomes are outside the v6 action space.",
                            "aggregation": "Means are trajectory-weighted on the same scored rows within each group. Main seeds and ablations are reported separately.",
                            "by_patient": "One row per training-release patient. Counts and means use the six main 256-step runs. Empty means have zero scored rollouts."},
                        outputs={name: file_hash(stage / name) for name in [episodes.name, *tables]})
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        for name in [episodes.name, *tables, "manifest.json"]:
            (stage / name).replace(args.out / name)


if __name__ == "__main__":
    main()
