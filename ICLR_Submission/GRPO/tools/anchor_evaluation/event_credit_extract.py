"""Reconstruct pre-action, patient-scoped event IDs on the six frozen training runs."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from workup_extract import OUT as PRIOR, ROOT, SEEDS, ar, input_paths, reward

sys.path.insert(0, str(ROOT / "code"))
from convert_legacy_opd import Conversion, decode, json_pointer
from workup_event_ids import workup_events

OUT = ROOT / "analysis/workup_event_credit_20261208"
IHC = "immunohistochemistry"
FAMILY = "pathology/" + IHC
KNOWN = PRIOR / "event_id_alignment.json"


def pointers(row):
    pe = row["Physical_Examination_Findings"]
    for section, items in pe.items():
        for i, item in enumerate(items):
            yield ("Physical_Examination_Findings", section, i), item
    for section in ar.sc.TEST_SECTIONS:
        for i, item in enumerate(row[section]):
            yield (section, i), item
    for i, item in enumerate(row["Post_Baseline_Findings"]):
        if item["section"] in {"Physical_Examination_Findings", *ar.sc.TEST_SECTIONS}:
            yield ("Post_Baseline_Findings", i), item


def native_inventory(path):
    by_case = {}
    with path.open("rb") as stream:
        for line in stream:
            row = ar.load_json(line)
            items = defaultdict(list)
            for e in workup_events(row["profile"]):
                if e.prefix == "PATH":
                    rec = e.record
                    media = {(m.get("image_id"), m.get("panel_id")) for m in rec.get("media_evidence", [])}
                    items[(ar.norm(rec.get("Test_Name") or ""), ar.norm(rec.get("Finding") or ""))].append(
                        (rec["event_id"], media))
            by_case[row["case_id"]] = items
    return by_case


def archive_maps(cases):
    maps = {}
    path = reward.GRPO.parent / "standardized/legacy_source_map.jsonl"
    with path.open("rb") as stream:
        for line in stream:
            rec = ar.load_json(line)
            if rec["case_id"] not in cases:
                continue
            links = defaultdict(list)
            for link in rec["links"]:
                if link.get("event_id"):
                    links[link["source_pointer"]].append(link["event_id"])
            maps[rec["case_id"]] = links
    return maps


def charts_and_ids(out):
    data = reward.GRPO / "data"
    archive = data / "profiles.parquet"
    native_path = reward.DEFAULT_RELEASE / "rl_train_cases.jsonl"
    native = native_inventory(native_path)
    known = json.loads(KNOWN.read_bytes())
    if reward.file_hash(archive) != known["archive_stain"]["flat_sha256"] or reward.file_hash(native_path) != known["native_release"]["sha256"]:
        raise ValueError("Chart versions differ from the verified archive and native releases")
    episodes = pd.concat([pd.read_parquet(PRIOR / "features" / f"{s}-episodes.parquet",
                                         columns=["case", "case_id"]) for s in SEEDS]).drop_duplicates()
    if not episodes.case.is_unique or not episodes.case_id.is_unique:
        raise ValueError("Archive and native patient identity must be one to one")
    patient = episodes.set_index("case").case_id.to_dict()
    maps = archive_maps(patient)
    cfg = ar.gym.kwargs_to_config(dict(max_asks=4, max_workup_turns=6, max_searches=0, search_enabled=False),
                                  profiles=archive, images_dir=data, out=out, post_baseline=True, menu_version=2)
    panels = ar.sc.load_panel_assets(data / "panel_assets.parquet")["map"]
    charts, translations, crosswalk, counts = {}, {}, [], Counter()
    for batch in pq.ParquetFile(archive).iter_batches(batch_size=128):
        for flat in batch.to_pylist():
            pm = flat["pmcid"]
            if pm not in patient:
                continue
            cid = patient[pm]
            row = decode(flat)
            chart = ar.Chart(flat, cfg, {}, panels)
            conv = Conversion(row, {}, "", "", multi_patient=True)
            links = defaultdict(list)
            for link in conv.finish(cid):
                if link.get("event_id"):
                    links[link["source_pointer"]].append(link["event_id"])
            # The namespace is always the archived chart. Verify existing frozen maps where
            # available. The original allocator also works for cases not previously converted.
            pub = maps.get(pm)
            if pub is not None:
                if dict(pub) != dict(links):
                    raise ValueError(f"Archived source-pointer inventory differs from the published map for {pm}")
                counts["matched_published_maps"] += 1
            recs, target = [], {}
            for rid, (path, raw) in enumerate(pointers(row)):
                r = chart.ep.records[rid]
                if raw.get("test_id") and raw["test_id"] != r.test_id or (raw.get("findings") or "") != (r.findings or ""):
                    raise ValueError(f"Archived pointer and parsed record differ for {pm}/{rid}")
                ids = tuple(sorted(links[json_pointer(path)]))
                if not ids:
                    raise ValueError(f"Missing source IDs for {pm}/{path}")
                focus = r.l1 == "Pathology" and ar.norm(r.category) == IHC
                # Immutable whole reports or scoped image components are observed.
                component = r.panel_id or r.parent_image_id or r.asset_id or "picture"
                recs.append((ids, component, focus))
                if focus:
                    name = ar.norm(raw.get("test_name") or "")
                    finding = ar.norm(r.findings or "")
                    candidates = native[cid].get((name, finding), []) if name and finding else []
                    if raw.get("image_id"):
                        candidates = [(eid, media) for eid, media in candidates if any(
                            im == raw["image_id"] and (not p or not raw.get("panel_id") or p == raw["panel_id"])
                            for im, p in media)]
                    accepted = candidates[0][0] if len(candidates) == 1 else None
                    if (cid, r.test_id) == (known["native_stain"]["case_id"], known["archive_stain"]["test_id"]):
                        accepted = known["native_stain"]["event_id"]
                    if len(ids) != 1:
                        raise ValueError("Unexpected multi-event pathology source")
                    target[ids[0]] = accepted
                crosswalk.append(dict(case=pm, case_id=cid, rid=rid, pointer=json_pointer(path), event_ids=list(ids),
                                      immunohistochemistry=focus, native_ihc_event_id=target.get(ids[0]) if focus else None))
            if len(recs) != len(chart.ep.records):
                raise ValueError(f"Archived record count mismatch for {pm}")
            # Permit verified renaming only when it is injective within the patient's observed family.
            verified = bool(target) and all(target.values()) and len(set(target.values())) == len(target)
            charts[pm] = chart
            translations[pm] = (recs, target, verified)
            counts.update(patients=1, source_records=len(recs), ihc_records=len(target),
                          patients_with_ihc=bool(target), patients_with_verified_native_ihc=bool(verified))
    if set(charts) != set(patient):
        raise ValueError("Archived patient inventory incomplete")
    pd.DataFrame(crosswalk).to_parquet(out / "archive_source_events.parquet", index=False)
    (out / "event_namespace.json").write_text(json.dumps(dict(**counts, archive_sha256=known["archive_stain"]["flat_sha256"],
                native_sha256=known["native_release"]["sha256"]), indent=2))
    print("Archived patient/event inventory verified", dict(counts), flush=True)
    return charts, translations


def encoded(state, mapping, unavailable, unknown_cache):
    recs, target, verified = mapping
    written, pictures = state.written, state.pictures
    pending = pictures.keys() - written.keys()
    ambiguous = {token for rid, token in state.picture_alias.items() if rid != token and token in pending
                 and (token < 0 or recs[rid][0] != recs[token][0])}
    all_events, focus = [], []
    bad_all = bad_focus = False
    for statuses, part in ((written, "written"), (pending, "image")):
        for token in statuses:
            if token < 0:
                if token not in unknown_cache:
                    unknown_cache.update({-1-v: ar.norm(k[0]) for k, v in state.chart.tokens.items()})
                bad_all = True
                bad_focus |= unknown_cache[token] == FAMILY
                continue
            ids, component, ihc = recs[token]
            if token in ambiguous and part == "image":
                bad_all = True
                bad_focus |= ihc or any(recs[r][2] for r, tok in state.picture_alias.items() if tok == token)
                continue
            for eid in ids:
                item = (eid, part, component if part == "image" else "")
                all_events.append(item)
                if ihc:
                    focus.append(item)
    all_events = frozenset(all_events)
    focus = frozenset(focus)
    unavailable = unavailable and not focus
    state_kind = ("ambiguous" if bad_focus else "reported" if any(t[1] == "written" for t in focus)
                  else "image" if focus else "unavailable" if unavailable else "unseen")
    native = frozenset((target[e], s, p) for e, s, p in focus) if verified else frozenset()
    return (all_events, unavailable), (focus, unavailable), (native, unavailable), bad_all, bad_focus, state_kind


def extract(stem, charts, mappings, out):
    _, sources = input_paths(stem)
    eps = pd.read_parquet(PRIOR / "features" / f"{stem}-episodes.parquet", columns=[
        "visit", "roll", "case", "case_id", "checkpoint", "source", "byte_offset", "decisions"])
    observed, audit, rows, unknown = defaultdict(dict), Counter(), [], defaultdict(dict)
    for source, episodes in eps.groupby("source"):
        src = sources[source]
        with (reward.DEFAULT_ARCHIVE / src["file"]).open("rb") as stream:
            for ep in episodes.sort_values("byte_offset").itertuples():
                stream.seek(ep.byte_offset)
                rec = ar.load_json(stream.readline())
                m = rec["meta"]
                if (m["pmcid"], m["rollout_idx"], m["global_step"] + src["effective_step_offset"]) != (ep.case, ep.roll, ep.checkpoint):
                    raise ValueError("Invalid telemetry offset or patient")
                state = ar.VisitState(rec, charts[ep.case])
                ordinal = -1
                unavailable = False
                snapshot_cache = {}
                for t in rec["turns"]:
                    if t["phase"] != "gate":
                        ordinal += 1
                        state.flush_pictures(audit)
                    if t["phase"] == "workup":
                        stamp = (frozenset(state.written), frozenset(state.pictures), frozenset(state.picture_alias.items()), unavailable)
                        if stamp not in snapshot_cache:
                            a, i, n, ba, bi, sk = encoded(state, mappings[ep.case], unavailable, unknown[ep.case])
                            snapshot_cache[stamp] = (ar.intern(observed["all"], a), ar.intern(observed["focus"], i),
                                                     ar.intern(observed["native"], n), ba, bi, sk)
                        rows.append((ep.visit, ep.roll, ordinal, t["turn"], t["verb"], *snapshot_cache[stamp],
                                     bool(mappings[ep.case][2])))
                    state.observe(t, audit)
                    if t["phase"] == "gate" or t["verb"] in ar.ORDER:
                        batch = (t.get("gate") or {}).get("batch") or {}
                        text = batch.get("delivery_obs") if t["phase"] == "gate" else t.get("observation")
                        if not unavailable and text and "Not available in record." in text:
                            unavailable = any(ar.norm(line) == FAMILY + ": not available in record." for line in text.splitlines())
    if len(rows) != eps.decisions.sum():
        raise ValueError("Workup row count differs from the original episode ledger")
    df = pd.DataFrame(rows, columns=["visit","roll","ordinal","turn","verb","all_events","focus","native_focus",
                                      "bad_all","bad_focus","ihc_state","verified_native"])
    df.to_parquet(out / f"{stem}-events.parquet", index=False)
    print(stem, len(df), "ambiguous all/focus", int(df.bad_all.sum()), int(df.bad_focus.sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems", nargs="+", default=SEEDS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    charts, mappings = charts_and_ids(OUT)
    for stem in args.stems:
        extract(stem, charts, mappings, OUT)
