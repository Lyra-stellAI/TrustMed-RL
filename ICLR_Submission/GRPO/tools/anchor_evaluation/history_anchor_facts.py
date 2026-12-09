"""Reconstruct the public fact IDs visible before each archived history decision."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from all_phase_inputs import CACHE, EP, MANIFEST, stem
from workup_extract import OLD, ar, input_paths, reward

IDENTITY = ["visit", "roll", "ordinal"]


def archive_facts(run):
    fields = [
        "step",
        "generation",
        "attempt",
        "article",
        "task",
        "corrupt_seed",
        "rollout",
    ]
    ledger = pd.read_parquet(
        EP,
        columns=fields,
        filters=[
            *((k, "=", run[k]) for k in ("algorithm", "seed", "variant")),
            ("status", "=", "scored"),
        ],
    )
    remaining = set(ledger.itertuples(index=False, name=None))
    if run["variant"] == "main":
        fields = ["checkpoint", "generation", "attempt", "case", "task", "visit"]
        original = pd.read_parquet(
            OLD / f"{stem(run)}-states.parquet",
            columns=fields,
            filters=[("ordinal", "=", 0)],
        ).drop_duplicates()
        roster = {
            tuple(row[:-1]): row[-1]
            for row in original.itertuples(index=False, name=None)
        }
        if len(roster) != len(original):
            raise ValueError("Ambiguous task in the main archive")
    else:
        roster = None
    visits, rows = {}, []
    for src in run["files"]:
        path = Path(src["path"])
        starts = reward.final_step_blocks(path)[0] if src["rewinds"] else None
        with path.open("rb") as stream:
            for pos, line in enumerate(stream):
                if not line.strip():
                    continue
                rec = ar.load_json(line)
                m = rec["meta"]
                step, gen = m["global_step"], m["run_generation"]
                if (
                    (starts is not None and (step not in starts or pos < starts[step]))
                    or (
                        src["stop_before_local_step"] is not None
                        and step >= src["stop_before_local_step"]
                    )
                    or gen != max((s, g) for s, g in src["lineage"] if s <= step)[1]
                ):
                    continue
                group = (
                    step + src["step_offset"],
                    gen,
                    m["attempt"],
                    m["pmcid"],
                    m["task_kind"],
                    str(rec["budgets"].get("corrupt_seed")),
                )
                roll = m["rollout_idx"]
                episode = (*group, roll)
                if episode not in remaining:
                    continue
                remaining.remove(episode)
                visit = (
                    visits.setdefault(group, len(visits))
                    if roster is None
                    else roster[group[:-1]]
                )
                final = rec["deck_final"]["known_facts"]
                # new_deck exposes all demographics on entry. Only the public opening and
                # each completed interview reply can add any other ID.
                known = {x["fact_id"] for x in final if x["section"] == "Demographics"}
                known.update(rec["opening"]["used_fact_ids"])
                for ordinal, t in enumerate(
                    t for t in rec["turns"] if t["phase"] != "gate"
                ):
                    if t["phase"] == "history":
                        rows.append(
                            (
                                visit,
                                roll,
                                ordinal,
                                m["pmcid"],
                                group[0],
                                len(known),
                                ar.sc.history_fact_anchor(known),
                            )
                        )
                    if t["verb"] == "ask":
                        known.update(t.get("new_fact_ids") or ())
                if known != {x["fact_id"] for x in final}:
                    raise ValueError(
                        "Archived public history does not reconcile to the final deck"
                    )
    if remaining:
        raise ValueError(f"Missing {len(remaining)} episodes in history replay")
    return pd.DataFrame(
        rows, columns=IDENTITY + ["case", "checkpoint", "facts_n", "fact_anchor"]
    )


def load_history_facts(run):
    cached = CACHE / f"{stem(run)}-history-fact-ids.parquet"
    if cached.is_file():
        return pd.read_parquet(cached)
    known = archive_facts(run)
    known.to_parquet(cached, index=False)
    return known


def attach_history_counts(f, run):
    name = stem(run)
    target = f[f.phase == 0][IDENTITY + ["case", "checkpoint"]].copy()
    cached = CACHE / f"{name}-history-count.parquet"
    if not cached.is_file():
        known = load_history_facts(run).drop(columns="fact_anchor")
        known.to_parquet(cached, index=False)
    else:
        known = pd.read_parquet(cached)
    aligned = target.merge(
        known, on=IDENTITY + ["case", "checkpoint"], how="left", validate="1:1"
    )
    if len(aligned) != len(known) or aligned.facts_n.isna().any():
        raise ValueError(
            f"History facts and original decision identities differ in {name}"
        )
    if run["variant"] == "main":
        base, _ = input_paths(name)
        frozen = pd.read_parquet(
            base / f"{name}.parquet", columns=["visit", "roll", "phase", "facts_n"]
        )
        frozen["ordinal"] = frozen.groupby(["visit", "roll"], sort=False).cumcount()
        checked = aligned.merge(
            frozen[frozen.phase == 0][IDENTITY + ["facts_n"]],
            on=IDENTITY,
            validate="1:1",
            suffixes=("", "_chart"),
        )
        if len(checked) != len(aligned) or not np.array_equal(
            checked.facts_n, checked.facts_n_chart
        ):
            raise ValueError(
                f"Archived replies and chart replay disagree on history facts in {name}"
            )
    if (
        aligned.groupby(["visit", "roll"], sort=False).facts_n.diff().dropna() < 0
    ).any():
        raise ValueError("A completed history fact disappeared")
    if (aligned[aligned.ordinal == 0].groupby("visit").facts_n.nunique() != 1).any():
        raise ValueError("Opening fact count differs inside the sampled visit")
    result = np.zeros(len(f), dtype=np.int32)
    result[f.phase.to_numpy() == 0] = aligned.facts_n.to_numpy()
    return result


if __name__ == "__main__":
    for cohort in json.loads(MANIFEST.read_text())["runs"]:
        f = pd.read_parquet(
            CACHE / f"{stem(cohort)}.parquet",
            columns=IDENTITY + ["phase", "case", "checkpoint"],
        )
        attach_history_counts(f, cohort)
        print(
            stem(cohort),
            int((f.phase == 0).sum()),
            "history decisions verified",
            flush=True,
        )
