"""Recover pre-decision states for the complete v6-scoreable archive."""

import argparse
import json
import tarfile
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ordered_results_extract import Chart as OrderChart, EVENT_RUN, Visit as OrderVisit
from prepare import PackedImages, configuration, supplemental, sft
from workup_extract import CLASSES, OLD, ROOT, ar, reward

OUT = ROOT / "analysis/all_phase_evidence_metrics_20261209"
CACHE = Path(tempfile.gettempdir()) / "trustmed-all-phase-evidence-20261209"
EP = reward.DEFAULT_OUT / "episode_rewards.parquet"
MANIFEST = reward.DEFAULT_OUT / "manifest.json"
EXTRA = ["capabilities", "pending", "budget", "searches_left"]
ROW = [
    "visit",
    "roll",
    "ordinal",
    "phase",
    "retry",
    "v8",
    "logged",
    "evidence",
    "unbound",
    "observation",
    "has_rubric",
    "rtg",
    "score",
    "boost",
    "checkpoint",
    "case",
    *EXTRA,
]


def stem(run):
    return f"{run['algorithm']}-{run['seed']}" + ("" if run["variant"] == "main" else "-" + run["variant"])


class OrderBindings(OrderChart):
    def __init__(self, public, ids):
        self.public, self.ids, self.cache = public, ids, {}


class Supplemental:
    """Use the same archived-prompt renderer and capability parser as the locked reference."""

    def __init__(self):
        data = reward.GRPO / "data"
        with tarfile.open(data / "full_images_v4.tar") as pack:
            self.images = PackedImages({m.name.removeprefix("./") for m in pack if m.isfile()})
        self.profiles = {
            row["pmcid"]: row
            for b in pq.ParquetFile(data / "profiles.parquet").iter_batches(
                columns=ar.PROFILE_COLUMNS, batch_size=256
            )
            for row in b.to_pylist()
        }
        self.configs = {}
        original, cache = sft.parse_profile, {}

        def parse(row, cfg):
            if self.profiles.get(row["pmcid"]) is not row:
                return original(row, cfg)
            key = (
                row["pmcid"],
                cfg.menu_version,
                cfg.prompt_contract,
                cfg.post_baseline,
                cfg.panel_assets,
                cfg.panel_policy,
                cfg.serving_version,
            )
            if key not in cache:
                cache[key] = original(row, cfg)
            return cache[key]

        sft.parse_profile = parse

    def rows(self, rec, case, rubric):
        b = rec["budgets"]
        key = tuple(
            sorted(
                (k, str(v))
                for k, v in b.items()
                if k in ar.sc.Config.__dataclass_fields__ or k == "search_enabled"
            )
        )
        if key not in self.configs:
            self.configs[key] = configuration(b, reward.GRPO / "data", self.images)
        return supplemental(rec, self.profiles[case], self.configs[key], rubric)


def rows(rec, ep, visit, chart, order_chart, ids, audit, extras):
    state = ar.VisitState(rec, chart)
    facts = {
        f["fact_id"]
        for f in rec["deck_final"]["known_facts"]
        if f["fact_id"] in chart.ep.fact_index
        and ar.norm(f["atomic_fact"]) == ar.norm(chart.ep.fact_index[f["fact_id"]]["atomic_fact"])
    }
    state.facts.intersection_update(facts)
    obs_id, evidence_id, logged_id = (ids[k] for k in ("observation", "evidence", "logged"))
    ordered = OrderVisit(order_chart, ids, audit)
    turns = rec["turns"]
    indices = [i for i, t in enumerate(turns) if t["phase"] != "gate"]
    if indices != list(ep.kept_turn_indices):
        raise ValueError("v6 action identities differ from archive")
    stream, costs = ep.v6_env_rewards, ep.local_action_penalties
    rtg = np.empty(len(indices))
    future = 0.0
    for j in reversed(range(len(indices))):
        future = stream[j] + 0.99 * future
        rtg[j] = future + costs[j]
    total = sum(stream)
    won = ep.outcome == "dx" and ep.task != "ook" and ep.diagnosis_score >= 1
    for j, i in enumerate(indices):
        t = turns[i]
        phase = ar.PHASES.index(t["phase"])
        retry = int(phase == 2 and state.retries > 0)
        if phase == 0:
            # Frozen v8 ask-count control. history_anchor_facts replays the live fact-ID key.
            signature = state.asks
        else:
            count = Counter((state.pictures | state.written).values())
            signature = min(3, len(state.image_reports))
            for cls in CLASSES:
                signature = 4 * signature + min(3, count[cls])
            signature = signature * 2 + int(bool(state.pictures.keys() - state.written.keys()))
        evidence = ar.intern(evidence_id, frozenset(ordered.issued_events)) if phase == 1 else -1
        obs = ar.intern(obs_id, state.clinical_observation())
        extra = next(extras) if extras is not None else None
        if extra is not None and (
            (extra["phase_index"], extra["ordinal"], extra["turn"]) != (phase, j, t["turn"])
        ):
            raise ValueError("Archived action and reconstructed actor prompt differ")
        if not t.get("anchor"):
            raise ValueError("Missing original pre-action anchor")
        yield (
            visit,
            ep.rollout,
            j,
            phase,
            retry,
            signature,
            ar.intern(logged_id, t["anchor"]),
            evidence,
            phase == 1 and ordered.unbound,
            obs,
            bool(chart.rubric),
            rtg[j],
            total + costs[j],
            won and float(t.get("reward") or 0) >= 0,
            ep.step,
            ep.article,
            *((extra[k] for k in EXTRA) if extra is not None else (None,) * len(EXTRA)),
        )
        gates = turns[i + 1 : indices[j + 1] if j + 1 < len(indices) else len(turns)]
        if t["verb"] in ar.ORDER:
            ordered.order(j, t, gates)
        elif t["verb"] == "consult_specialist":
            ordered.consult(t)
        if phase == 1:
            ordered.fresh.clear()
        state.observe(t, audit)
        if t["verb"] == "ask":
            state.facts.intersection_update(facts)
        for gate in gates:
            state.observe(gate, audit)
        state.flush_pictures(audit)
    if ep.outcome == "dx":
        _, d, m, _ = state.clinical_observation()
        if (d.bit_count(), m.bit_count()) != (ep.defining_observed, ep.major_observed):
            raise ValueError("Final defining/major evidence differs from the patient-specific v6 ledger")


def extract(run, charts, order_charts, ids_by_case, supplemental_inputs):
    name = stem(run)
    main = run["variant"] == "main"
    filters = [(k, "=", run[k]) for k in ("algorithm", "seed", "variant")] + [("status", "=", "scored")]
    ledger = pd.read_parquet(
        EP,
        filters=filters,
        columns=[
            "article",
            "task",
            "step",
            "generation",
            "attempt",
            "corrupt_seed",
            "rollout",
            "outcome",
            "diagnosis_score",
            "case_id",
            "defining_observed",
            "major_observed",
            "v6_env_rewards",
            "local_action_penalties",
            "kept_turn_indices",
        ],
    )
    fields = ["step", "generation", "attempt", "article", "task", "corrupt_seed"]
    indexed = {tuple(getattr(e, k) for k in fields) + (e.rollout,): e for e in ledger.itertuples()}
    ids, audit, chunks, visits, openings = defaultdict(dict), Counter(), [], {}, {}
    state = None
    if main:
        state = pd.read_parquet(
            OLD / f"{name}-states.parquet",
            columns=[
                "case",
                "checkpoint",
                "generation",
                "attempt",
                "task",
                "visit",
                "roll",
                "ordinal",
                "phase_index",
                *EXTRA,
            ],
        )
        orig = state.loc[
            state.ordinal == 0, ["checkpoint", "generation", "attempt", "case", "task", "visit"]
        ].drop_duplicates()
        vmap = {tuple(row[:-1]): row[-1] for row in orig.itertuples(index=False, name=None)}
        if len(vmap) != len(orig):
            raise ValueError("Ambiguous main visit ID")
    source_knobs = []
    for src in run["files"]:
        path = Path(src["path"])
        knobs = ar.load_json((path.parents[1] / "launch_knobs.json").read_bytes())
        source_knobs.append(
            {
                k: knobs.get(k)
                for k in ("GIGPO_MODE", "DX_ADV_SCALE", "STEP_ADV_W", "GIGPO_STD_FLOOR", "GAMMA")
            }
        )
        starts = reward.final_step_blocks(path)[0] if src["rewinds"] else None
        lineage = src["lineage"]
        with path.open("rb") as stream:
            for line_num, raw in enumerate(stream):
                if not raw.strip():
                    continue
                rec = ar.load_json(raw)
                meta = rec["meta"]
                local_step, generation = meta["global_step"], meta["run_generation"]
                if (
                    (starts is not None and (local_step not in starts or line_num < starts[local_step]))
                    or (
                        src["stop_before_local_step"] is not None
                        and local_step >= src["stop_before_local_step"]
                    )
                    or generation != max((s, g) for s, g in lineage if s <= local_step)[1]
                ):
                    continue
                case = meta["pmcid"]
                key = (
                    local_step + src["step_offset"],
                    generation,
                    meta["attempt"],
                    case,
                    meta["task_kind"],
                    str(rec["budgets"].get("corrupt_seed")),
                )
                ep = indexed.pop((*key, meta["rollout_idx"]), None)
                if ep is None:
                    mt = rec["metrics"]
                    if (
                        meta["task_kind"] != "corrupt"
                        and not mt.get("corruption_armed")
                        and not mt.get("corruption_exposed")
                        and not rec.get("corruption")
                        and mt["outcome_kind"] not in ("defer_mismatch", "defer_mismatch_claimed")
                    ):
                        raise ValueError(f"Unaccounted clean or duplicate episode {name} {key}")
                    continue
                visit = vmap[key[:-1]] if main else visits.setdefault(key, len(visits))
                if openings.setdefault(visit, rec["opening"]["answer"]) != rec["opening"]["answer"]:
                    raise ValueError("Different openings in the same visit")
                chart = charts[case]
                if case not in order_charts:
                    source_ids = ids_by_case.get(case)
                    if source_ids is None:
                        # Frozen charts outside the six main runs use the same legacy
                        # source-record identity as Env.workup_result_catalog.
                        source_ids = {
                            r.rid: (f"event/{r.event_id}" if r.event_id else f"row/{r.rid}",)
                            for r in chart.ep.records
                        }
                    order_charts[case] = OrderBindings(chart, source_ids)
                extra = None if main else supplemental_inputs.rows(rec, case, bool(chart.rubric))
                chunks.extend(rows(rec, ep, visit, chart, order_charts[case], ids, audit, extra))
                if (len(ledger) - len(indexed)) % 10000 == 0:
                    print(name, len(ledger) - len(indexed), "/", len(ledger), flush=True)
    if indexed or len(chunks) != sum(map(len, ledger.kept_turn_indices)):
        raise ValueError(f"Incomplete archive {name}: {len(indexed)} episodes missing")
    f = pd.DataFrame.from_records(chunks, columns=ROW)
    if main:
        key = ["visit", "roll", "ordinal"]
        f = f.drop(columns=EXTRA).merge(
            state[key + ["phase_index", *EXTRA]], on=key, validate="1:1", how="left"
        )
        if not np.array_equal(f.phase, f.pop("phase_index")) or len(f) != len(state):
            raise ValueError("State archive and v6 episode ledger disagree")
    f.to_parquet(CACHE / f"{name}.parquet", index=False)
    ar.store_observations(CACHE, name, ids["observation"])
    (CACHE / f"{name}.json").write_text(
        json.dumps(
            dict(
                episodes=len(ledger),
                decisions=len(f),
                visits=len(openings),
                sources=source_knobs,
                audit=dict(audit),
            ),
            indent=2,
        )
    )
    print(name, len(ledger), "episodes", len(f), "decisions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stems", nargs="*")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    runs = [r for r in json.loads(MANIFEST.read_text())["runs"] if not args.stems or stem(r) in args.stems]
    charts, _, _, _ = reward.load_references(
        reward.GRPO / "data", reward.DEFAULT_RELEASE, reward.DEFAULT_REPORTS
    )
    catalog = pd.read_parquet(
        EVENT_RUN / "archive_source_events.parquet", columns=["case", "rid", "event_ids"]
    )
    by_case = {c: dict(zip(g.rid, map(tuple, g.event_ids))) for c, g in catalog.groupby("case", sort=False)}
    supplemental_inputs, orders = None, {}
    print("Loaded patient-specific reference and result catalog", flush=True)
    for run in runs:
        if run["variant"] != "main" and supplemental_inputs is None:
            supplemental_inputs = Supplemental()
        extract(run, charts, orders, by_case, supplemental_inputs)


if __name__ == "__main__":
    main()
