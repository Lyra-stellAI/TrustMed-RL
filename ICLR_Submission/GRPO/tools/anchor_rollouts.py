"""Extract pre-action observations and counterfactual v5 rewards from archived RL training visits."""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    from orjson import loads as load_json
except ImportError:
    from json import loads as load_json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

GRPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRPO / "core"))
import export_gigpo as gx
import key_evidence as ke
import sp_consult as sc
import sp_consult_gym as gym
from diagnostic_sufficiency import bound_evidence
from required_tests import load_rubrics

L1 = sc.ANCHOR_RESULT_CLASSES
PHASES = ("history", "workup", "conclude")
ORDER = ("order_tests", "physical_examination")
PROFILE_COLUMNS = ["pmcid", "OSCE_Examination", "Physical_Examination_Findings", "Laboratory_Test_Results",
                   "Physiologic_Test_Results", "Imaging_Results", "Pathology_Results", "Post_Baseline_Findings", "images"]
PICTURE = re.compile(r": \[(?P<kind>same image as |image pending|image not delivered|image )")
BOARD = gx.validate_rewards({"coverage_mode": "key_evidence", "key_evidence_version": 5})
FEATURE_SCHEMA = "clinical_anchor_features/v1"


def norm(text):
    return " ".join(text.casefold().split())


def intern(table, value):
    return table.setdefault(value, len(table))


def order_class(item, verb):
    if verb == "physical_examination" or item.startswith(sc.PE_VIRTUAL_L1 + "/"):
        return "Physical_Examination"
    return item.partition("/")[0]


def public_results(items, observation):
    """Multiline UI observations, including later delivered batches; empty orders have no result."""
    categories = set(items)
    current = None
    for line in observation.splitlines():
        category, sep, result = line.partition(" — ")
        if sep and category in categories:
            if current:
                yield current[0], "\n".join(current[1])
            current = (category, [result])
        elif line.endswith(": Not available in record.") or (line.startswith("[") and line.endswith("]")):
            if current:
                yield current[0], "\n".join(current[1])
            current = None
        elif current and line.strip():
            current[1].append(line)
    if current:
        yield current[0], "\n".join(current[1])


class Chart:
    def __init__(self, row, config, bank, panels):
        self.ep = sc.parse_profile(row, config)
        self.rubric = bank.get(row["pmcid"])
        self.by_name, self.by_result = defaultdict(list), defaultdict(list)
        self.tokens, self.concepts, self.assets = {}, {}, {}
        for r in self.ep.records:
            self.by_name[norm(r.name)].append(r)
            self.by_result[norm(f"{r.name}: {r.findings or '(no findings text)'}")].append(r)
            panel = panels.get((r.parent_image_id or r.asset_id, r.panel_id), {})
            self.assets[r.rid] = {panel[k] for k in ("panel_asset_id", "group_asset_id") if panel.get(k)}
        self.facts_tags, self.result_tags, self.major_available = {}, {}, 0
        if self.rubric:
            available, _ = bound_evidence(self.rubric, self.ep.records, set(), self.ep.fact_index, set())
            keys = self.rubric["evidence"]
            tier_ids = {tier: {eid: n for n, eid in enumerate(sorted(e for e in available if keys[e]["importance"] == tier))}
                        for tier in ke.TIERS}
            self.major_available = len(tier_ids["major"])
            def tags(rids, fids):
                _, found = bound_evidence(self.rubric, self.ep.records, rids, self.ep.fact_index, fids)
                return tuple(sum(1 << index[e] for e in found if e in index) for index in tier_ids.values())
            bindings = [b for e in available for b in keys[e]["bindings"]]
            for fid in {b["fact_id"] for b in bindings if "fact_id" in b}:
                self.facts_tags[fid] = tags(set(), {fid})
            names = {norm(b["name"]) for b in bindings if "name" in b}
            for r in self.ep.records:
                if norm(r.original_name or r.name) in names:
                    self.result_tags[r.rid] = tags({r.rid}, set())

    def match(self, category, text, picture, audit, asset=None):
        index = self.by_name if picture else self.by_result
        matches = index.get(norm(text), ())
        if len(matches) > 1:
            sub = category.partition("/")[2] or category
            matches = [r for r in matches if norm(r.category) == norm(sub)] or matches
        if asset and len(matches) > 1:
            matches = ([r for r in matches if asset in self.assets[r.rid]]
                       or [r for r in matches if r.asset_id == asset.partition("#")[0]] or matches)
        if len(matches) == 1:
            return matches[0], matches
        if picture and matches and asset and all(asset in self.assets[r.rid] for r in matches):
            # The serving loop emits one line for duplicate (category, study name, asset) rows.
            audit["visually_identical_chart_rows"] += 1
            return matches[0], matches
        audit["ambiguous_visible_results" if matches else "unmatched_visible_results"] += 1
        return None, matches


class ChartIndex(dict):
    def __init__(self, profiles, config, bank, panels):
        super().__init__()
        self.profiles, self.config, self.bank, self.panels = profiles, config, bank, panels

    def __missing__(self, case):
        if case not in self.profiles:
            raise KeyError(f"Training rollout references a missing chart: {case}")
        self[case] = Chart(self.profiles.pop(case), self.config, self.bank, self.panels)
        return self[case]


def load_charts(data, rubric_path=None):
    bank, sha = load_rubrics(rubric_path or data / "key_evidence_rl_train.jsonl")
    profiles = data / "profiles.parquet"
    config = gym.kwargs_to_config(dict(max_asks=4, max_workup_turns=6, max_searches=0, search_enabled=False),
                                  profiles=profiles, images_dir=data, out=data, post_baseline=True, menu_version=2)
    rows = {}
    panels = sc.load_panel_assets(data / "panel_assets.parquet")["map"]
    for batch in pq.ParquetFile(profiles).iter_batches(columns=PROFILE_COLUMNS, batch_size=256):
        for row in batch.to_pylist():
            rows[row["pmcid"]] = row
    hashes = dict(rubric=sha, profiles=hashlib.sha256(profiles.read_bytes()).hexdigest(),
                  panel_assets=hashlib.sha256((data / "panel_assets.parquet").read_bytes()).hexdigest())
    return ChartIndex(rows, config, bank, panels), hashes


def action_kind(turn):
    verb = turn["verb"]
    payload = turn.get("payload")
    if verb in ORDER:
        # A physical exam is the same decision whether issued via its verb or the virtual menu.
        items = payload if isinstance(payload, list) else [payload]
        items = [f"{sc.PE_VIRTUAL_L1}/{i}" if verb == "physical_examination" else str(i) for i in items]
        return "order", tuple(sorted(set(map(norm, items))))
    if verb in ("consult_specialist", "defer_to_human"):
        return verb, norm(str(payload))
    return verb, ""


class VisitState:
    """Only opening information and *past* public events enter snapshot()."""
    def __init__(self, record, chart):
        self.chart = chart
        opening = record.get("opening") or {}
        self.facts = set(opening.get("used_fact_ids") or [])
        self.facts.update(f["fact_id"] for f in chart.ep.patient_facts if f["section"] == "Demographics")
        self.unknown = set(map(norm, opening.get("unknown_topics") or []))
        self.written, self.pictures, self.image_reports = {}, {}, set()
        self.waiting, self.picture_alias = [], {}
        self.delivered_rids, self.ambiguous_rids = set(), set()
        self.ordered = set()
        self.n_order = Counter()
        self.asks = self.workup = self.searches = self.retries = 0
        self.max_workup = int(record["budgets"]["max_workup_turns"])

    def clinical_observation(self):
        # Gold tags are held out of the candidate keys. They only weight observation overlap.
        chart = self.chart
        public = defining = major = 0
        for fid in self.facts:
            if chart.ep.fact_index.get(fid, {}).get("section") != "Demographics":
                public |= 1 << intern(chart.concepts, ("fact", fid))
            d, m = chart.facts_tags.get(fid, (0, 0))
            defining |= d
            major |= m
        for token in self.written:
            public |= 1 << intern(chart.concepts, ("written", token))
        for rid in self.delivered_rids:
            d, m = chart.result_tags.get(rid, (0, 0))
            defining |= d
            major |= m
        for token in self.pictures.keys() - self.written.keys():
            public |= 1 << intern(chart.concepts, ("picture", token))
        return public, defining, major, chart.major_available

    def snapshot(self, phase, ids):
        count_w = Counter(self.written.values())
        held = self.pictures | self.written
        count_h = Counter(held.values())
        histories = tuple(sorted(self.facts)), tuple(sorted(self.unknown))
        by_section = Counter(self.chart.ep.fact_index.get(fid, {}).get("section", fid.partition("-")[0])
                             for fid in self.facts)
        def bucket_sections(cap):
            return tuple(sorted((s, min(n, cap)) for s, n in by_section.items()))
        result = {
            "phase": PHASES.index(phase), "retry": int(phase == "conclude" and self.retries > 0),
            "asks": self.asks, "left": self.max_workup - self.workup, "searched": int(self.searches > 0),
            "facts_n": len(self.facts), "unknown": int(bool(self.unknown)),
            "hist1": intern(ids["sections"], bucket_sections(1)), "hist2": intern(ids["sections"], bucket_sections(2)),
            "history": intern(ids["history"], histories),
            "observation": intern(ids["observation"], self.clinical_observation()),
            "findings": intern(ids["findings"], (frozenset(self.written), frozenset(self.pictures.keys() - self.written.keys()))),
            "ordered": intern(ids["ordered"], frozenset(self.ordered)),
            "reports": len(self.image_reports), "unread": int(bool(self.pictures.keys() - self.written.keys())),
        }
        for j, klass in enumerate(L1):
            result[f"o{j}"] = self.n_order[klass]
            result[f"w{j}"] = count_w[klass]
            result[f"h{j}"] = count_h[klass]
        return result

    def receive(self, verb, items, obs, audit):
        for cat, text in public_results(items, obs):
            match = PICTURE.search(text)
            picture = match is not None and text.rstrip().endswith("]")
            if picture and match["kind"] in ("image pending", "image not delivered"):
                continue
            label = text[:match.start()] if picture else text
            if picture:
                self.waiting.append((cat, label, verb))
                continue
            rec, matches = self.chart.match(cat, label, False, audit)
            if not rec:
                self.ambiguous_rids.update(r.rid for r in matches)
            klass = rec.l1 if rec else order_class(cat, verb)
            if klass not in L1:
                raise ValueError(f"Unknown delivered category {klass} for {cat}")
            token = rec.rid if rec else -1 - intern(self.chart.tokens, (cat, norm(label)))
            self.written[token] = klass
            if rec:
                self.delivered_rids.add(rec.rid)
                if self.chart.assets[rec.rid] and (rec.findings or "").strip():
                    self.image_reports.add(token)
            audit["visible_result_events"] += 1

    def flush_pictures(self, audit, records=()):
        if records and (len(records) != len(self.waiting) or
                        any(norm(pair[1]) != norm(item[1]) for pair, item in zip(records, self.waiting))):
            raise ValueError("Public picture lines disagree with the recorded delivery batch")
        for i, (cat, label, verb) in enumerate(self.waiting):
            asset = records[i][0] if records else None
            rec, matches = self.chart.match(cat, label, True, audit, asset)
            token = rec.rid if rec else -1 - intern(self.chart.tokens, (cat, norm(label), asset))
            self.pictures[token] = rec.l1 if rec else order_class(cat, verb)
            for match in matches:
                self.picture_alias[match.rid] = token
            audit["visible_result_events"] += 1
            audit["pictures_joined_to_batch" if asset else "pictures_without_batch"] += 1
        self.waiting.clear()

    def observe(self, turn, audit):
        phase, verb = turn["phase"], turn["verb"]
        if phase == "gate":
            batch = (turn.get("gate") or {}).get("batch") or {}
            if batch.get("delivery_obs"):
                self.receive("order_tests", batch["ordered"], batch["delivery_obs"], audit)
            self.flush_pictures(audit, batch.get("records") or ())
            return
        if verb in ORDER:
            items = turn["payload"] if isinstance(turn["payload"], list) else [turn["payload"]]
            classes = {order_class(item, verb) for item in items}
            if not classes.issubset(L1):
                raise ValueError(f"Unknown ordered L1 classes {classes - set(L1)}")
            self.n_order.update(classes)
            self.ordered.update(action_kind(turn)[1])
            self.receive(verb, items, turn.get("observation") or "", audit)
        elif verb == "consult_specialist":
            for release in turn.get("released") or []:
                rec = self.chart.ep.records[release["rid"]]
                if norm(rec.name) != norm(release["name"]):
                    raise ValueError("Specialist report does not match the archived chart")
                self.pictures.pop(self.picture_alias.get(rec.rid, rec.rid), None)
                self.written[rec.rid] = rec.l1
                self.delivered_rids.add(rec.rid)
                self.image_reports.add(rec.rid)
        elif verb == "ask":
            self.facts.update(turn.get("new_fact_ids") or [])
            self.unknown.update(map(norm, turn.get("new_unknown_topics") or []))
        elif verb == "search":
            self.searches += 1
        if phase == "history" and verb not in ("begin_workup", "final_diagnosis", "defer_to_human"):
            self.asks += 1
        if phase == "workup":
            self.workup += 1
        if phase == "conclude" and verb == "invalid":
            self.retries += 1


def terminal_v5(record, state, audit):
    meta, metrics = record["meta"], record["metrics"]
    kind = metrics["outcome_kind"]
    prices = metrics["reward_matrix"]
    board = dict(BOARD, ook=prices["ook"])
    mt = {k: metrics.get(k) for k in ("outcome_kind", "outcome_reward", "workup_turns")}
    if kind == "dx" and float(mt["outcome_reward"] or 0) > 0:
        chart = state.chart
        facts = {f["fact_id"] for f in record["deck_final"]["known_facts"]
                 if f["fact_id"] in chart.ep.fact_index and
                 norm(f["atomic_fact"]) == norm(chart.ep.fact_index[f["fact_id"]]["atomic_fact"])}
        mt["key_evidence"] = ke.measure_chart(chart.rubric, meta["pmcid"], chart.ep.records,
                                              state.delivered_rids, chart.ep.fact_index, facts, version=5)
        if state.ambiguous_rids:
            upper = ke.measure_chart(chart.rubric, meta["pmcid"], chart.ep.records,
                                     state.delivered_rids | state.ambiguous_rids, chart.ep.fact_index, facts, version=5)
            if upper["coverage"] != mt["key_evidence"]["coverage"]:
                audit["positive_dx_sensitive_to_ambiguous_text"] += 1
        audit["positive_dx_" + mt["key_evidence"]["status"]] += 1
    return gx.terminal_reward({"meta": meta, "metrics": mt}, board)


def phase_rows(record, chart, ids, audit):
    state = VisitState(record, chart)
    rows = []
    for turn in record["turns"]:
        if turn["phase"] != "gate":
            state.flush_pictures(audit)
            row = state.snapshot(turn["phase"], ids)
            row["action"] = intern(ids["action"], action_kind(turn))
            row["cost"] = int(float(turn.get("reward") or 0) < 0)
            row["legal"] = int(turn["verb"] != "invalid" and not turn.get("fallback") and not row["cost"])
            rows.append(row)
        state.observe(turn, audit)
    terminal = terminal_v5(record, state, audit)
    for i, row in enumerate(rows):
        row["terminal"] = terminal
        row["return"] = 0.99 ** (len(rows) - 1 - i) * terminal - 0.01 * row["cost"]
    return rows


def store_observations(out, stem, observations):
    def words(bits):
        width = max(1, (max(bits).bit_length() + 63) // 64)
        return np.array([[(n >> (64 * j)) & ((1 << 64) - 1) for j in range(width)] for n in bits], dtype=np.uint64)
    public, defining, major, available = zip(*observations)
    np.savez_compressed(out / f"{stem}-observations.npz", public=words(public), defining=words(defining),
                        major=words(major), available=np.array(available, dtype=np.int32))


def feature_hashes(out, stem):
    return {name: hashlib.sha256((out / name).read_bytes()).hexdigest()
            for name in (f"{stem}.parquet", f"{stem}-observations.npz")}


def archive_sources(archive, arm, seed):
    name = "hf_seed1_v7_8B" if (arm, seed) == ("gigpo", 1) else f"{arm}-seed{seed}-v7"
    directory = archive / name
    paths = sorted(directory.glob("telemetry*/episodes/trajectories.jsonl"))
    if not paths:
        raise FileNotFoundError(directory)
    for path in paths:
        knobs = load_json((path.parents[1] / "launch_knobs.json").read_bytes())
        if (knobs["ALGO"], int(knobs["SEED_IDX"])) != (arm, seed):
            raise ValueError(f"Archive model identity differs at {path}")
    lineage = load_json((paths[-1].parents[1] / "lineage.json").read_bytes())["lineage"]
    return paths, sorted((e["from_step"], e["generation"]) for e in lineage)


def training_sources(archive, arm, seed, seed1_prefix=None):
    paths, lineage = archive_sources(archive, arm, seed)
    sources = [(p, 0, lineage) for p in paths]
    first_step = 0
    if (arm, seed) == ("gigpo", 1):
        init = load_json((paths[0].parents[1] / "launch_knobs.json").read_bytes())["SFT_CKPT"]
        if Path(init).as_posix().endswith("/gigpo8b_first32_seed1/merged"):
            prefix = seed1_prefix or archive.parent / "gigpo8b_first32_v6b_seed1/telemetry/episodes/trajectories.jsonl"
            knobs = load_json((prefix.parents[1] / "launch_knobs.json").read_bytes())
            if (knobs["ALGO"], int(knobs["SEED_IDX"])) != ("gigpo", 1):
                raise ValueError(f"Wrong model for the 32-step seed-1 parent: {prefix}")
            first_step = -32
            sources.insert(0, (prefix, first_step, [(0, 0)]))
    return sources, first_step, lineage


def extract(archive, arm, seed, charts, hashes, out, seed1_prefix=None):
    sources, first_step, lineage = training_sources(archive, arm, seed, seed1_prefix)
    ids = defaultdict(dict)
    visits, seen, steps = {}, set(), Counter()
    totals, inputs, buffer = Counter(), [], []
    writer = None
    tmp = out / f"{arm}-{seed}.parquet.tmp"
    try:
        for path, offset, source_lineage in sources:
            stats, digest = Counter(), hashlib.sha256()
            with path.open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    if not line.strip():
                        continue
                    rec = load_json(line)
                    meta, b, mt = rec["meta"], rec["budgets"], rec["metrics"]
                    step, gen = int(meta["global_step"]), int(meta["run_generation"])
                    stats["episodes_read"] += 1
                    stats["turns_read"] += len(rec["turns"])
                    if gen != max((s, g) for s, g in source_lineage if s <= step)[1]:
                        stats["superseded"] += 1
                        continue
                    if offset and not 0 <= step < -offset:
                        raise ValueError(f"Unexpected update {step} in the seed-1 parent")
                    step += offset
                    case, task = meta["pmcid"], meta["task_kind"]
                    group = step, gen, meta["attempt"], case, task, b.get("corrupt_seed")
                    roll = meta["rollout_idx"]
                    identity = group, roll
                    if identity in seen:
                        raise ValueError(f"Duplicate effective rollout at {path}: {identity}")
                    seen.add(identity)
                    steps[step] += 1
                    if task == "corrupt" or mt.get("corruption_armed") or rec.get("corruption"):
                        stats["incompatible_corruption"] += 1
                        continue
                    if mt["outcome_kind"] in ("defer_mismatch", "defer_mismatch_claimed"):
                        stats["incompatible_mismatch_exit"] += 1
                        continue
                    if task not in ("answer", "ook"):
                        raise ValueError(f"Unexpected task {task}")
                    visit = intern(visits, group)
                    # Hold out whole articles across all seeds. No patient can cross this split.
                    fold = int.from_bytes(hashlib.sha256(case.encode()).digest()[:4], "big") % 5
                    rows = phase_rows(rec, charts[case], ids, stats)
                    for row in rows:
                        row.update(visit=visit, roll=roll, fold=fold)
                    buffer.extend(rows)
                    stats["eligible_episodes"] += 1
                    stats["legacy_gate_turns_in_eligible_episodes"] += len(rec["turns"]) - len(rows)
                    stats["eligible_turns"] += len(rows)
                    if len(buffer) >= 8192:
                        table = pa.Table.from_pylist(buffer)
                        if writer is None:
                            writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                        writer.write_table(table)
                        buffer.clear()
            inputs.append({"file": Path(os.path.relpath(path, archive)).as_posix(), "effective_step_offset": offset,
                           "sha256": digest.hexdigest(), **stats})
            totals.update(stats)
            print(arm, seed, path.parents[1].name, stats["episodes_read"], "episodes", flush=True)
        if buffer:
            table = pa.Table.from_pylist(buffer)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    if set(steps) != set(range(first_step, 256)) or set(steps.values()) != {144}:
        raise ValueError(f"Incomplete or unexpected main training lineage: {dict(sorted(steps.items()))}")
    if totals["eligible_episodes"] + totals["incompatible_mismatch_exit"] + totals["incompatible_corruption"] != len(seen):
        raise ValueError("Unaccounted rollout")
    tmp.replace(out / f"{arm}-{seed}.parquet")
    store_observations(out, f"{arm}-{seed}", ids["observation"])
    audit = dict(schema=FEATURE_SCHEMA, arm=arm, seed=seed, input_sha256=hashes, feature_sha256=feature_hashes(out, f"{arm}-{seed}"),
                 lineage=lineage, sources=inputs, totals=totals,
                 effective_episodes=len(seen), steps=len(steps), eligible_visits=len(visits))
    (out / f"{arm}-{seed}.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path, help="root of the three v7 telemetry archives")
    p.add_argument("--arm", choices=["grpo", "gigpo"], required=True)
    p.add_argument("--data", type=Path, default=GRPO / "data")
    p.add_argument("--seed1-prefix", type=Path, help="trajectory file for GiGPO seed 1's 32-step initialization")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    charts, hashes = load_charts(args.data)
    for seed in args.seeds:
        stem = f"{args.arm}-{seed}"
        with TemporaryDirectory(prefix=stem + "-", dir=args.out) as temp:
            stage = Path(temp)
            extract(args.archive, args.arm, seed, charts, hashes, stage, args.seed1_prefix)
            # Publish the manifest last. A reader can verify that the pair of feature files belongs together.
            for filename in (f"{stem}.parquet", f"{stem}-observations.npz", f"{stem}.json"):
                (stage / filename).replace(args.out / filename)


if __name__ == "__main__":
    main()
