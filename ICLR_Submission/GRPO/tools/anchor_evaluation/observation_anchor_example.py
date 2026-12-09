"""Demonstrate a pre-action GiGPO key on the immunostaining example, using delivered observations."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from workup_extract import CLASSES, OLD, OUT, SEEDS, ar, input_paths, reward


CASE = "PMC4144218"
FAMILY = ("pathology", "immunohistochemistry")


def written_value(name, finding):
    """Collapse only an explicit, unqualified result for the named marker. Preserve other findings."""
    text = " ".join(finding.split())
    statement = text.casefold().removesuffix(".")
    if statement in {"positive", "negative", "indeterminate"}:
        return statement
    match = re.fullmatch(r"(positive|negative) staining for (.+)", statement)
    if match and name == match[2] + " immunostaining":
        return match[1]
    return text or "(no findings text)"


def visible_studies(chart, state, family_unavailable):
    # Only returned IDs are dereferenced. For an image without a report we take its
    # visible name and category; the chart's finding is read only after written delivery.
    tokens = set()
    for rid in state.pictures.keys() | state.written.keys():
        written = rid in state.written
        if rid >= 0:
            rec = chart.ep.records[rid]
            family = ar.norm(rec.l1), ar.norm(rec.category)
            if family != FAMILY:
                continue
            name = ar.norm(rec.name)
            value = written_value(name, rec.findings or "") if written else ""
        else:
            # A nonunique archived result retains its public label in the replay.
            key = next(k for k, v in chart.tokens.items() if v == -1 - rid)
            category, label = key[:2]
            if ar.norm(category) != "/".join(FAMILY):
                continue
            name, _, finding = label.partition(": ") if written else (label, "", "")
            value = written_value(name, finding) if written else ""
        tokens.add(("/".join(FAMILY), name, "reported" if written else "awaiting_report", value))
    if not tokens and family_unavailable:
        # The menu tells us the category was unavailable; it has not revealed a marker name.
        tokens.add(("/".join(FAMILY), "", "unavailable_in_record", ""))
    return sorted(tokens)


def signature(fields):
    return hashlib.sha1(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def workup_keys(chart, state, family_unavailable):
    # These are the nonzero fields serialized by v8_nocheck during workup.
    counts = Counter((state.pictures | state.written).values())
    base = {"phase": "workup"}
    for key, n in [("image_reports", len(state.image_reports)), *((c, counts[c]) for c in CLASSES)]:
        if n:
            base[key] = min(n, ar.sc.ANCHOR_COUNT_CAP)
    if state.pictures.keys() - state.written.keys():
        base["unread_images"] = True
    studies = visible_studies(chart, state, family_unavailable)
    candidate = dict(base)
    if studies:
        candidate["study_observations"] = studies

    return base, studies, signature(base), signature(candidate)


def replay(rec, chart, stem, visit, rollout):
    state, audit, rows = ar.VisitState(rec, chart), Counter(), []
    family_unavailable = False
    for t in rec["turns"]:
        if t["phase"] != "gate":
            state.flush_pictures(audit)
        if t["phase"] == "workup":
            base, studies, v8, key = workup_keys(chart, state, family_unavailable)
            rows.append(dict(stem=stem, visit=visit, rollout=rollout, turn=t["turn"],
                             pre_action_v8=json.dumps(base, sort_keys=True),
                             pre_action_study_observations=json.dumps(studies), v8_key=v8, v8_with_study_key=key,
                             actual_next_action=t["verb"], request=json.dumps(t.get("payload"), ensure_ascii=False)))
        # A choice and its returns can only affect subsequent decision rows.
        state.observe(t, audit)
        if t["verb"] == "order_tests" or t["phase"] == "gate":
            batch = (t.get("gate") or {}).get("batch") or {}
            text = batch.get("delivery_obs") if t["phase"] == "gate" else t.get("observation")
            unavailable = "/".join(FAMILY) + ": not available in record."
            family_unavailable |= any(ar.norm(line) == unavailable for line in (text or "").splitlines())
    return rows


def attach_opportunity(rows, stem, directory):
    # Frozen actor-prompt capabilities and pre-action written-result masks from the full replay.
    states = pd.read_parquet(OLD / f"{stem}-states.parquet",
                             columns=["visit", "roll", "ordinal", "turn", "capabilities", "pending", "budget"],
                             filters=[("case", "=", CASE), ("phase_index", "=", 1), ("checkpoint", ">=", 0)])
    written = pd.read_parquet(directory / "features" / f"{stem}-workup.parquet",
                              columns=["visit", "roll", "ordinal", "written_mask"],
                              filters=[("visit", "in", states.visit.unique().tolist())])
    states = states.merge(written, on=["visit", "roll", "ordinal"], validate="1:1")
    states.rename(columns={"roll": "rollout"}, inplace=True)
    joined = rows.merge(states, on=["visit", "rollout", "turn"], validate="1:1")
    if len(joined) != len(rows) or len(joined) != len(states):
        raise ValueError("Missing pre-action state in the workup replay")
    labels = ("ask", "begin_workup", "workup", "search", "diagnose", "defer")
    snapshots = []
    for row in joined.itertuples():
        context = dict(phase="workup", written_classes=[v for j, v in enumerate(CLASSES) if row.written_mask & (1 << j)],
                       unread_images=json.loads(row.pre_action_v8).get("unread_images", False),
                       allowed=[v for j, v in enumerate(labels) if row.capabilities & (1 << j)],
                       pending_specialists=sorted(x for x in row.pending.split(",") if x),
                       remaining_workup="0" if row.budget == 0 else "1-2" if row.budget <= 2 else "3+")
        snapshots.append((json.dumps(context, sort_keys=True), signature(context),
                          signature(dict(context, study_observations=json.loads(row.pre_action_study_observations)))))
    columns = ["pre_action_context", "context_key", "observation_key"]
    joined[columns] = snapshots
    return joined[[*rows.columns, *columns]]


def collect(directory):
    import pyarrow.parquet as pq

    profiles = reward.GRPO / "data/profiles.parquet"
    profile, = pq.read_table(profiles, columns=ar.PROFILE_COLUMNS, filters=[("pmcid", "=", CASE)]).to_pylist()
    cfg = ar.gym.kwargs_to_config(dict(max_asks=4, max_workup_turns=6, max_searches=0, search_enabled=False),
                                 profiles=profiles, images_dir=profiles.parent, out=directory,
                                 post_baseline=True, menu_version=2)
    panels = ar.sc.load_panel_assets(profiles.parent / "panel_assets.parquet")["map"]
    chart = ar.Chart(profile, cfg, {}, panels)
    samples = []
    for stem in SEEDS:
        rows = []
        _, sources = input_paths(stem)
        roster = pd.read_parquet(directory / "features" / f"{stem}-episodes.parquet",
                                 columns=["source", "byte_offset", "visit", "roll", "decisions"],
                                 filters=[("case", "=", CASE)])
        for source, chunk in roster.groupby("source"):
            with (reward.DEFAULT_ARCHIVE / sources[source]["file"]).open("rb") as stream:
                for ep in chunk.itertuples():
                    stream.seek(ep.byte_offset)
                    rec = ar.load_json(stream.readline())
                    assert (rec["meta"]["pmcid"], rec["meta"]["rollout_idx"]) == (CASE, ep.roll)
                    result = replay(rec, chart, stem, ep.visit, ep.roll)
                    assert len(result) == ep.decisions
                    rows.extend(result)
        samples.append(attach_opportunity(pd.DataFrame(rows), stem, directory))
    frame = pd.concat(samples, ignore_index=True).sort_values(["stem", "visit", "rollout", "turn"])
    for key, column in [("v8_key", "v8_peer_rollouts"), ("v8_with_study_key", "v8_with_study_peer_rollouts"),
                        ("context_key", "context_peer_rollouts"), ("observation_key", "peer_rollouts")]:
        groups = frame.groupby(["stem", "visit", key]).rollout
        members = groups.agg(lambda x: tuple(sorted(set(x))))
        group_index = pd.MultiIndex.from_frame(frame[["stem", "visit", key]])
        frame[column] = [json.dumps([int(x) for x in ids if x != r]) for ids, r in
                         zip(members.reindex(group_index), frame.rollout)]
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    args = parser.parse_args()
    frame = collect(args.directory)
    path = args.directory / "observation_anchor_example.csv"
    frame.to_csv(path, index=False)
    print(f"{len(frame)} pre-action decisions across {frame.groupby(['stem', 'visit']).ngroups} visits: {path}")
