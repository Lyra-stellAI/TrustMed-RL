"""Form diagnostic-day targets and strictly past evidence from the local full release."""
import argparse
import csv
import gzip
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mimic_event_catalog import menu
from mimic_iv_intake import table_path
from mimic_pretrain_corpus import ACTIONS, DAYS, FLAGGED, ORDERED, PARTS, PERFORMED, POSTED, SOURCES


def metadata(root):
    def rows(name):
        with gzip.open(table_path(root, name), "rt", encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    patients = np.array(sorted((int(r["subject_id"]), int(r["anchor_year"]), int(r["anchor_age"]),
                                int(r["gender"] == "F")) for r in rows("hosp/patients")), dtype=np.int32)
    admissions = np.array(sorted((int(r["hadm_id"]), int(r["subject_id"])) for r in rows("hosp/admissions")),
                          dtype=np.int32)
    epoch = date(1970, 1, 1)
    icu = []
    for r in rows("icu/icustays"):
        if not r["intime"]:
            continue
        start = (date.fromisoformat(r["intime"][:10]) - epoch).days
        end = (date.fromisoformat(r["outtime"][:10]) - epoch).days if r["outtime"] else start
        k = int(r["hadm_id"]) * DAYS
        icu.extend(range(k + start, k + end + 1))
    return patients, admissions, np.unique(icu)


def previous(entity, keys, masks, accumulate=False):
    """Latest nonempty row STRICTLY before each requested row of the same entity."""
    known = np.flatnonzero(masks.any(axis=1))
    out = np.zeros((len(keys), 2), np.uint64)
    if not len(known):
        return out
    values = masks[known].copy()
    if accumulate:
        owners = entity[known]
        step = 1
        while step < len(known):
            matches = np.flatnonzero(owners[step:] == owners[:-step]) + step
            if not len(matches):
                break
            values[matches] |= values[matches-step]
            step *= 2
    index = np.searchsorted(known, keys, side="left") - 1
    good = (index >= 0) & (entity[known[index]] == entity[keys])
    out[good] = values[index[good]]
    return out


def build_days(records):
    records = np.unique(records)
    daykey, inverse = np.unique(records // (4*ACTIONS), return_inverse=True)
    entity = daykey // DAYS
    act, role = (records // 4) % ACTIONS, records % 4
    bits = np.left_shift(np.uint64(1), (act % 64).astype(np.uint64))
    masks = np.zeros((4, len(daykey), 2), np.uint64)
    np.bitwise_or.at(masks, (role, inverse, act // 64), bits)
    target = masks[PERFORMED] | masks[ORDERED]
    ix = np.flatnonzero(target.any(axis=1))
    items = {"target": target[ix], "ledger": previous(entity, ix, masks[ORDERED], True),
             "posted": previous(entity, ix, masks[POSTED])}
    # Flags must come from the same latest posted day as the workup, including a normal day.
    available = np.flatnonzero(masks[POSTED].any(axis=1))
    flags = np.zeros_like(items["posted"])
    if len(available):
        i = np.searchsorted(available, ix) - 1
        good = (i >= 0) & (entity[available[i]] == entity[ix])
        flags[good] = masks[FLAGGED, available[i[good]]]
    items["flags"] = flags
    selected = entity[ix]
    starts = np.flatnonzero(np.r_[True, selected[1:] != selected[:-1]]) if len(ix) else ix
    items["turn"] = (np.arange(len(ix)) - np.repeat(starts, np.diff(np.r_[starts, len(ix)])) + 1).clip(1, 32767).astype(np.int16)
    return daykey[ix], items


def checked_rows(table, values):
    index = np.searchsorted(table[:, 0], values)
    if np.any(index >= len(table)) or np.any(table[index, 0] != values):
        raise ValueError("Unrecognized encounter/patient key in a mapped event")
    return table[index]


def rl_subject(subject):
    # SplitMix64 mixes nearby pseudonyms. Keep every encounter of a subject in one stage.
    z = subject.astype(np.uint64) + np.uint64(0x9e3779b97f4a7c15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return ((z ^ (z >> np.uint64(31))) % np.uint64(10)) == 0


def build(root, events, out, source_names=None, outpatient_sources=None):
    if (out / "manifest.json").is_file():
        return
    source_names = tuple(source_names or SOURCES)
    sources = {s: json.loads((events/s/"counts.json").read_text()) for s in source_names}
    actions = menu()
    all_support = set().union(*(s["rows_by_category"] for s in sources.values()))
    labs = set().union(*(sources[s]["rows_by_category"] for s in (outpatient_sources or ("labs", "micro"))))
    ward_exams = (labs | set(sources["poe"]["rows_by_category"])) if outpatient_sources else set()
    scopes = [[a in labs for a in actions],
              [a in all_support and (not a.startswith("Physical examination/") or a in ward_exams) for a in actions],
              [a in all_support for a in actions]]
    patients, admissions, icu = metadata(root)
    seen = np.zeros(len(patients), bool)
    rl_group = rl_subject(patients[:, 0])
    rl_rows = 0
    hadm_count = 0
    scope_counts = np.zeros(3, np.int64)
    support = np.zeros(len(actions), np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix="build-states-") as tmp:
        ready = Path(tmp)/"states"
        ready.mkdir()
        for part in range(PARTS):
            day, items = build_days(np.concatenate([np.load(events/s/f"{part}.npy") for s in source_names]))
            entity = day // DAYS
            linked = entity > 0
            subject = -entity
            subject[linked] = checked_rows(admissions, entity[linked])[:, 1]
            demo = checked_rows(patients, subject)
            seen[np.searchsorted(patients[:, 0], subject)] = True
            hadm_count += len(np.unique(entity[linked]))
            year = (day % DAYS).astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
            age_band = np.digitize(demo[:, 2] + year - demo[:, 1], [18, 35, 50, 65, 80])
            scope = linked.astype(np.int8) + np.isin(day, icu).astype(np.int8)
            scope_counts += np.bincount(scope, minlength=3)
            for j in range(len(actions)):
                support[j] += ((items["target"][:, j//64] >> np.uint64(j%64)) & np.uint64(1)).sum(dtype=np.int64)
            is_rl = rl_subject(subject)
            rl_rows += int(is_rl.sum())
            np.savez(ready/f"{part}.npz", **items, demo=(age_band*2+demo[:, 3]).astype(np.uint8), scope=scope, is_rl=is_rl)
        summary = {"actions": actions, "scope_masks": scopes, "sources": sources, "partitions": PARTS,
                   "total_release_patients": len(patients), "patients_with_targets": int(seen.sum()),
                   "admissions_with_targets": hadm_count, "release_admissions": len(admissions),
                   "rl_states": rl_rows, "rl_patients": int((seen & rl_group).sum()),
                   "rows_by_scope_unlinked_inpatient_icu": scope_counts.tolist(),
                   "states": int(scope_counts.sum()), "positive_days_by_category": dict(zip(actions, support.tolist()))}
        (ready/"manifest.json").write_text(json.dumps(summary, indent=2))
        ready.rename(out)
    print("Decision days", summary["states"], "patients", summary["patients_with_targets"],
          "admissions", hadm_count, "categories", int((support>0).sum()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "events", "out"):
        p.add_argument("--"+field, type=Path, required=True)
    args = p.parse_args()
    build(args.root, args.events, args.out)
