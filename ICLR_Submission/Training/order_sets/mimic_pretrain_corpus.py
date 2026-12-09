"""Read all full-release rows for diagnostic orders, performed tests, and bedside observations.

The private intermediate contains packed encounter/day/action codes. Four distinct
roles preserve the difference between an issued provider order, a performed
test/assessment, a chart entry available by store time, and a flagged lab result.
Outpatient labs without an admission remain grouped by the patient.
"""
import argparse
import csv
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrowcsv

from mimic_event_catalog import DIAGNOSTIC, MICRO, POE, exam, item_map, lab, match, menu
from mimic_iv_intake import normalize, table_path


PARTS, DAYS, ACTIONS = 32, 200000, 128
PERFORMED, ORDERED, POSTED, FLAGGED = range(4)
SOURCES = {
    "poe": ("hosp/poe", "ordertime order_type order_subtype transaction_type"),
    "labs": ("hosp/labevents", "charttime storetime itemid flag value"),
    "micro": ("hosp/microbiologyevents", "charttime storetime chartdate storedate test_name"),
    "exam": ("icu/chartevents", "charttime storetime itemid value"),
    "procedures": ("hosp/procedures_icd", "chartdate icd_code icd_version"),
    "hcpcs": ("hosp/hcpcsevents", "chartdate short_description"),
}


def key(entity, day, action, role):
    return ((entity * DAYS + day) * ACTIONS + action) * 4 + role


def integers(col, null=-1):
    return pc.fill_null(col, null).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)


def day_column(col):
    return integers(col.cast(pa.date32()).cast(pa.int32()))


def lookup_strings(col, fn):
    encoded = pc.dictionary_encode(col)
    values = np.array([fn(x) for x in encoded.dictionary.to_pylist()] + [-1], dtype=np.int16)
    return values[integers(encoded.indices)]


def type_for(name):
    if name in {"subject_id", "hadm_id", "itemid", "icd_version"}:
        return pa.int32()
    if name.endswith("time"):
        return pa.timestamp("s")
    if name.endswith("date"):
        return pa.date32()
    return pa.string()


@lru_cache(maxsize=4096)
def micro(name):
    category = match(normalize(name), MICRO)
    return f"Laboratory/{category}" if category else ""


@lru_cache(maxsize=16384)
def procedure(name):
    return match(normalize(name), DIAGNOSTIC) or ""


def build_source(root, output, source):
    dest = output / source
    if (dest / "counts.json").is_file():
        return json.loads((dest / "counts.json").read_text(encoding="utf-8"))
    names = menu()
    index = {a: i for i, a in enumerate(names)}
    codes = {}
    if source in ("labs", "exam"):
        codes = item_map(root, "hosp/d_labitems" if source == "labs" else "icu/d_items",
                         lab if source == "labs" else exam, index)
        lookup = np.full(max(codes) + 2, -1, dtype=np.int16)
        for item_id, j in codes.items():
            lookup[item_id] = j
    if source == "procedures":
        with gzip.open(table_path(root, "hosp/d_icd_procedures"), "rt", encoding="utf-8-sig", newline="") as f:
            codes = {r["icd_version"] + "/" + r["icd_code"]: index[category] for r in csv.DictReader(f)
                     if (category := procedure(r["long_title"]))}
    table, fields = SOURCES[source]
    fields = ["subject_id", "hadm_id", *fields.split()]
    counts = {"source": source, "rows": 0, "mapped_rows_with_date": 0, "unique_encounter_day_category_roles": 0}
    mapped_counts = np.zeros(len(names), dtype=np.int64)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=source+"-") as temp:
        temp = Path(temp)
        ready = temp / "ready"
        ready.mkdir()
        reader = arrowcsv.open_csv(
            table_path(root, table), read_options=arrowcsv.ReadOptions(block_size=16 << 20),
            parse_options=arrowcsv.ParseOptions(newlines_in_values=True),
            convert_options=arrowcsv.ConvertOptions(include_columns=fields, column_types={
                n: pa.timestamp("s") if source == "micro" and n.endswith("date") else type_for(n)
                for n in fields}),
        )
        for batch in reader:
            cols = {name: batch.column(i) for i, name in enumerate(batch.schema.names)}
            n = batch.num_rows
            counts["rows"] += n
            subject, admission = integers(cols["subject_id"]), integers(cols["hadm_id"])
            entity = np.where(admission > 0, admission, -subject)
            event = day_column(cols["ordertime"] if source == "poe" else
                               cols["charttime"] if "charttime" in cols else cols["chartdate"])
            if source == "micro":
                event = np.where(event >= 0, event, day_column(cols["chartdate"]))
            if source in ("labs", "exam"):
                item = integers(cols["itemid"])
                action = lookup[np.where((item >= 0) & (item < len(lookup)), item, -1)]
            elif source == "poe":
                pair = pc.binary_join_element_wise(cols["order_type"], cols["order_subtype"], "|")
                action = lookup_strings(pair, lambda s: index.get(POE.get(tuple(s.split("|", 1))), -1))
                action[pc.not_equal(cols["transaction_type"], "New").fill_null(True).to_numpy(zero_copy_only=False)] = -1
            elif source == "micro":
                action = lookup_strings(cols["test_name"], lambda s: index.get(micro(s), -1))
            elif source == "procedures":
                pair = pc.binary_join_element_wise(cols["icd_version"].cast(pa.string()), cols["icd_code"], "/")
                action = lookup_strings(pair, lambda s: codes.get(s, -1))
            else:
                action = lookup_strings(cols["short_description"], lambda s: index.get(procedure(s), -1))
            valid = (subject > 0) & (action >= 0) & (event >= 0) & (event < DAYS)
            if source == "poe":
                valid &= admission > 0
            if source == "exam":
                valid &= integers(pc.utf8_length(cols["value"]), 0) > 0
            counts["mapped_rows_with_date"] += int(valid.sum())
            if not valid.any():
                continue
            mapped_counts += np.bincount(action[valid], minlength=len(names))
            values = [key(entity[valid], event[valid], action[valid].astype("int64"),
                          ORDERED if source == "poe" else PERFORMED)]
            if "storetime" in cols:
                posted = day_column(cols["storetime"])
                if "storedate" in cols:
                    posted = np.where(posted >= 0, posted, day_column(cols["storedate"]))
                visible = valid & (posted >= 0) & (posted < DAYS)
                if "value" in cols:
                    visible &= integers(pc.utf8_length(cols["value"]), 0) > 0
                posted = np.maximum(event, posted)
                values.append(key(entity[visible], posted[visible], action[visible].astype("int64"), POSTED))
                if source == "labs":
                    abnormal = visible & pc.equal(cols["flag"], "abnormal").fill_null(False).to_numpy(zero_copy_only=False)
                    values.append(key(entity[abnormal], posted[abnormal], action[abnormal].astype("int64"), FLAGGED))
            unique = np.unique(np.concatenate(values))
            buckets = (unique // (4*ACTIONS*DAYS)) % PARTS
            for part in np.unique(buckets):
                with (temp / f"{part}.bin").open("ab") as f:
                    unique[buckets == part].tofile(f)
        for part in range(PARTS):
            raw = temp / f"{part}.bin"
            values = np.unique(np.fromfile(raw, dtype=np.int64)) if raw.exists() else np.empty(0, dtype=np.int64)
            np.save(ready / f"{part}.npy", values, allow_pickle=False)
            counts["unique_encounter_day_category_roles"] += len(values)
        counts["rows_by_category"] = {a: int(k) for a,k in zip(names, mapped_counts) if k}
        (ready / "counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
        ready.rename(dest)
    print(source, counts["rows"], "source rows,", counts["mapped_rows_with_date"], "mapped", flush=True)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=("exam", "labs", "poe", "micro", "procedures", "hcpcs"))
    args = p.parse_args()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda s: build_source(args.root, args.out, s),
                                args.sources))
    print(json.dumps({r["source"]: [r["rows"],r["mapped_rows_with_date"]] for r in results}), flush=True)
