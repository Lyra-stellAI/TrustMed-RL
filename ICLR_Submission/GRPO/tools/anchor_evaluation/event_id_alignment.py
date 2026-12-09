"""Verify native event identity and replay an independently identified archived result using IDs."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from observation_anchor_example import CASE, signature
from workup_extract import OUT, ROOT, SEEDS, ar, input_paths, reward

sys.path.insert(0, str(ROOT / "code"))
from workup_event_ids import workup_events

sys.path.insert(0, str(reward.GRPO.parent / "Eval/code"))
import staged_consult as staged

RELEASE = reward.DEFAULT_RELEASE
PACKETS = RELEASE / "reward_references_20261206/patient_packets.jsonl"
LEGACY_MAP = reward.GRPO.parent / "standardized/legacy_source_map.jsonl"
IMAGE = CASE + "_img_4"
ANALYTES = {"hemoglobin", "platelet count", "serum creatinine", "serum sodium", "serum potassium",
            "c-reactive protein", "erythrocyte sedimentation rate", "serum calcium"}


def lines(path):
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                yield ar.load_json(line)


def exact_example(path, key):
    matches = [row for row in lines(path) if key(row) == CASE]
    if len(matches) != 1:
        raise ValueError(f"Expected one archived patient in {path}: {len(matches)}")
    return matches[0]


def native_audit():
    path = RELEASE / "rl_train_cases.jsonl"
    manifest = json.loads((RELEASE / "manifest.json").read_bytes())
    version = reward.file_hash(path)
    if version != manifest["files"][path.name]["sha256"]:
        raise ValueError("Native release digest differs from its manifest")
    old = {}
    for packet in lines(PACKETS):
        pat = packet["target_patient"]
        if pat["profile_source"] == "converted legacy" and pat.get("rarearena_case_id"):
            old[pat["rarearena_case_id"]] = {
                e["event_id"]: str(e.get("Test_Name", "")).casefold() for e in packet["clinical_event_inventory"]
                if e["event_id"].startswith("LAB-") and str(e.get("Test_Name", "")).casefold() in ANALYTES}
    cfg = staged.S.Config(profiles=path, out=OUT, images_dir=RELEASE / "media",
                          panel_assets=RELEASE / "sources/panel_assets.parquet", panel_assets_dir=RELEASE / "media",
                          menu_version=2, prompt_contract=3, prompt_version=3)
    images = staged.load_image_index(RELEASE / "sources/image_index.jsonl")
    counts, patients, example, reused_id = Counter(), set(), None, None
    for row in lines(path):
        uid = row["case_id"]
        if uid in patients:
            raise ValueError(f"Repeated patient {uid}")
        patients.add(uid)
        inventory = {}
        for event in workup_events(row["profile"]):
            eid = event.record.get("event_id")
            if not eid or not re.fullmatch(event.prefix + r"-[0-9]+", eid) or eid in inventory:
                raise ValueError(f"Missing, invalid or duplicate event for {uid} at {event.path}")
            inventory[eid] = event.record
            old_name = old.get(row.get("rarearena_case_id"), {}).get(eid)
            new_name = str(event.record.get("Test_Name", "")).casefold()
            if reused_id is None and old_name and new_name in ANALYTES and old_name != new_name:
                reused_id = dict(case_id=uid, rarearena_case_id=row["rarearena_case_id"], event_id=eid,
                                 historical_name=old_name, native_name=new_name)
        counts["source_events"] += len(inventory)
        flat = staged.adapt_row(row, images, lines=True)
        ep = staged.parse_profile(flat, cfg)
        if ep.pmcid != uid or len(ep.records) != len(ep.source_items):
            raise ValueError(f"Native record/source identity differs for {uid}")
        fanout = Counter()
        for index, record in enumerate(ep.records):
            item = ep.source_items[record.rid]
            eid = item.get("event_id")
            counts["staged_test_exam_records"] += 1
            if record.rid != index or eid not in inventory:
                raise ValueError(f"Cannot resolve native record {uid}/{record.rid} to {eid}")
            if item.get("test_id") != inventory[eid].get("test_id"):
                raise ValueError(f"Native test identity differs for {uid}/{eid}")
            fanout[eid] += 1
        counts["distinct_staged_test_exam_events"] += len(fanout)
        counts["events_with_multiple_staged_records"] += sum(n > 1 for n in fanout.values())
        if uid == CASE:
            candidates = [(eid, e) for eid, e in inventory.items()
                          if e.get("Test_type") == "Immunohistochemistry" and
                          IMAGE in {m.get("image_id") for m in e.get("media_evidence", [])}]
            if len(candidates) != 1:
                raise ValueError("Native stain is not uniquely attached to the expected figure")
            eid, source = candidates[0]
            rids = [r.rid for r in ep.records if ep.source_items[r.rid].get("event_id") == eid]
            if len(rids) != 1:
                raise ValueError("Expected a single staged view for this staining example")
            example = dict(case_id=uid, rarearena_case_id=row["rarearena_case_id"], event_id=eid,
                           test_id=source["test_id"], native_rid=rids[0], name=source["Test_Name"],
                           finding=source["Finding"], specimen=source.get("Sample_Source"), source_figure=IMAGE)
    if example is None:
        raise ValueError("Example patient is absent from the release")
    return dict(version=manifest["version"], sha256=version, patients=len(patients), **counts), example, reused_id


def archived_link(native):
    patient = exact_example(LEGACY_MAP, lambda r: r.get("case_id"))
    packet = exact_example(PACKETS, lambda r: r["target_patient"]["case_id"])
    flat_path = reward.GRPO / "data/profiles.parquet"
    flat, = pq.read_table(flat_path, filters=[("pmcid", "=", CASE)], columns=ar.PROFILE_COLUMNS).to_pylist()
    data = reward.GRPO / "data"
    cfg = ar.gym.kwargs_to_config(dict(max_asks=4, max_workup_turns=6, max_searches=0, search_enabled=False),
                                  profiles=flat_path, images_dir=data, out=OUT, post_baseline=True, menu_version=2)
    chart = ar.Chart(flat, cfg, {}, ar.sc.load_panel_assets(data / "panel_assets.parquet")["map"])
    matches = [(i, r) for i, r in enumerate(ar.sc._j(flat["Pathology_Results"]))
               if r.get("image_id") == native["source_figure"]]
    if len(matches) != 1 or packet["target_patient"]["rarearena_case_id"] != native["rarearena_case_id"] or patient["rarearena_case_id"] != native["rarearena_case_id"]:
        raise ValueError("Ambiguous figure or mismatched patient in the archive")
    i, item = matches[0]
    pointer = f"/Pathology_Results/{i}"
    link, = [v for v in patient["links"] if v["source_pointer"] == pointer and v["legacy_test_id"] == item["test_id"]]
    old, = [e for e in packet["clinical_event_inventory"] if e["event_id"] == link["event_id"]]
    record, = [r for r in chart.ep.records if r.test_id == item["test_id"]]
    if (old["Test_Name"], old["Finding"]) != (record.name, record.findings) or (record.name, record.findings) != (item["test_name"], item["findings"]):
        raise ValueError("Archived event is inconsistent with the patient inventory or served chart")
    # This is an explicit cross-version link for one example. Equality of the two ID strings
    # is intentionally never a join condition. Require the same actual marker and polarity.
    old_assay = re.sub(r"\W+", "", record.name.casefold())
    new_assay = re.sub(r"\W+", "", native["name"].casefold())
    def finding(s):
        return re.sub(r"\W+", "", s.casefold())
    if old_assay != "humanherpesvirus8immunostaining" or new_assay != "humanherpesvirus8stain" or finding(record.findings) != finding(native["finding"]) or finding(native["finding"]) != "positivestainingforhumanherpesvirus8":
        raise ValueError("The two reports do not describe the same staining result")
    return chart, record, dict(case_id=CASE, rarearena_case_id=patient["rarearena_case_id"], flat_rid=record.rid,
                              source_pointer=pointer, test_id=item["test_id"], event_id=link["event_id"],
                              name=record.name, finding=record.findings, source_figure=item["image_id"],
                              panel=item.get("panel_id"), flat_sha256=reward.file_hash(flat_path))


def anchor_from_events(chart_version, case_id, context, observations):
    """Observations are (source event ID, visible delivery status, visible part) triples."""
    observed = sorted({tuple(token) for token in observations})
    return signature(dict(chart_version=chart_version, case_id=case_id, context=context, observed=observed))


def replay_ids(chart, record, native, version):
    # Only the pre-action context and chronological IDs are joined to the prior experiment here.
    # The earlier text-based tokens are used independently, after replay, for verification.
    old = pd.read_csv(OUT / "observation_anchor_example.csv")
    rows, acquisition = [], Counter()
    target_panel = native["source_figure"] + "#" + record.panel_id
    owners = [r.rid for r in chart.ep.records if target_panel in chart.assets[r.rid] or r.asset_id == target_panel]
    if owners != [record.rid]:
        raise ValueError(f"Recorded panel does not uniquely identify the archived study: {owners}")
    for stem in SEEDS:
        _, sources = input_paths(stem)
        roster = pd.read_parquet(OUT / "features" / f"{stem}-episodes.parquet",
                                 columns=["source", "byte_offset", "visit", "roll"], filters=[("case", "=", CASE)])
        for source, part in roster.groupby("source"):
            with (reward.DEFAULT_ARCHIVE / sources[source]["file"]).open("rb") as stream:
                for ep in part.itertuples():
                    stream.seek(ep.byte_offset)
                    rec = ar.load_json(stream.readline())
                    if (rec["meta"]["pmcid"], rec["meta"]["rollout_idx"]) != (CASE, ep.roll):
                        raise ValueError("Archive index and patient/trajectory disagree")
                    status = "unseen"
                    for turn in rec["turns"]:
                        if turn["phase"] == "workup":
                            component = record.panel_id if status == "image_seen" else "whole_report"
                            tokens = [] if status == "unseen" else [(native["event_id"], status, component)]
                            rows.append(dict(stem=stem, visit=ep.visit, rollout=ep.roll, turn=turn["turn"],
                                             case_id=CASE, status=status, event_tokens=json.dumps(tokens)))
                        # The image and report transitions are driven solely by recorded IDs. Text is
                        # inspected only to validate the delivery and detect unsupported archival paths.
                        batch = (turn.get("gate") or {}).get("batch") or {}
                        for asset, visible_name in batch.get("records", []):
                            if asset == target_panel:
                                if visible_name != record.name:
                                    raise ValueError("Wrong visible study name for the recorded image ID")
                                if status != "report_seen":
                                    status = "image_seen"
                                acquisition["image_deliveries_with_unique_panel_id"] += 1
                        if any(rel["rid"] == record.rid for rel in turn.get("released", [])):
                            if record.findings not in (turn.get("observation") or ""):
                                raise ValueError("A logged written release is absent from the displayed report")
                            status = "report_seen"
                            acquisition["specialist_releases_with_explicit_rid"] += 1
                        if turn["verb"] == "order_tests" or turn["phase"] == "gate":
                            inline = batch.get("delivery_obs") if turn["phase"] == "gate" else turn.get("observation")
                            if (record.name + ": " + record.findings) in (inline or ""):
                                raise ValueError("An inline report needs a separate verified delivery link")
    df = pd.DataFrame(rows)
    decision = ["stem", "visit", "rollout", "turn"]
    df = df.merge(old[decision + ["pre_action_context", "pre_action_study_observations", "observation_key", "peer_rollouts"]],
                  on=decision, how="outer", validate="1:1", indicator=True)
    if not df._merge.eq("both").all():
        raise ValueError("Missing archived decision")
    keys = []
    for row in df.itertuples():
        tokens = json.loads(row.event_tokens)
        keys.append(anchor_from_events(version, row.case_id, json.loads(row.pre_action_context), tokens))
        public = json.loads(row.pre_action_study_observations)
        expected = [] if row.status == "unseen" else [
            ["/".join([record.l1, record.category]).casefold(), ar.norm(record.name),
             "reported" if row.status == "report_seen" else "awaiting_report",
             "positive" if row.status == "report_seen" else ""]]
        if public != expected:
            raise ValueError(f"Event/status disagrees with the public observation at {row.stem}/{row.visit}/{row.rollout}/{row.turn}")
    df["event_key"] = keys
    groups = ["stem", "visit"]
    # A bidirectional 1:1 partition comparison catches accidental merges as well as extra splits.
    for a, b in [("event_key", "observation_key"), ("observation_key", "event_key")]:
        if df.groupby(groups + [a])[b].nunique().max() != 1:
            raise ValueError("The identifier-based and text-based partitions differ")
    peers = df.groupby(groups + ["event_key"]).rollout.transform("nunique") - 1
    if not (peers == df.peer_rollouts.map(lambda s: len(json.loads(s)))).all():
        raise ValueError("Different independent-rollout support")
    df["other_rollouts"] = peers
    df[decision + ["case_id", "status", "event_tokens", "event_key", "observation_key", "other_rollouts"]].to_csv(
        OUT / "event_id_anchor_example.csv", index=False)
    return dict(workup_decisions=len(df), visits=df.groupby(groups).ngroups, rollouts=df.groupby(groups+["rollout"]).ngroups,
                status_counts={str(k): int(v) for k, v in df.status.value_counts().items()},
                matching_partition=True, decisions_with_another_rollout=int((peers > 0).sum()), **acquisition)


if __name__ == "__main__":
    inventory, native, reused = native_audit()
    print("Verified native identifiers", json.dumps(inventory), flush=True)
    chart, record, archived = archived_link(native)
    replay = replay_ids(chart, record, native, inventory["sha256"])
    report = dict(native_release=inventory, native_stain=native, archive_stain=archived, archived_replay=replay,
                  different_event_with_same_number_across_versions=reused)
    (OUT / "event_id_alignment.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
