"""Check a local MIMIC-IV release and map its diagnostic vocabulary to the TrustMed menu.

Run on the machine holding the authorized release, for example:
  python mimic_iv_intake.py --root /data/mimiciv/3.1 --release 3.1 --vocabulary /work/mimic-vocabulary.csv

The census includes patients without a hospital admission or ICU stay. Vocabulary
matches describe what can be recorded; they do not establish a doctor's intent.
Only dictionary entries, counts, and schema metadata are emitted by this command.
"""
import argparse
import csv
import gzip
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from tool_catalog import HERE, ROOT, PE


# Counts published in the version history at https://physionet.org/content/mimiciv/3.1/
CENSUS = {
    "2.2": (299712, 431231, 73181),
    "3.0": (364627, 546028, 94458),
    "3.1": (364627, 546028, 94458),
}
HEADERS = {
    "hosp/patients": ("subject_id",),
    "hosp/admissions": ("subject_id", "hadm_id", "admittime"),
    "icu/icustays": ("subject_id", "hadm_id", "stay_id"),
    "hosp/poe": ("subject_id", "hadm_id", "poe_id", "ordertime", "order_type", "order_subtype", "transaction_type"),
    "hosp/poe_detail": ("subject_id", "poe_id", "field_name", "field_value"),
    "hosp/d_labitems": ("itemid", "label", "fluid", "category"),
    "hosp/labevents": ("subject_id", "hadm_id", "itemid", "charttime", "storetime"),
    "hosp/microbiologyevents": ("subject_id", "hadm_id", "charttime", "storetime", "test_name"),
    "icu/d_items": ("itemid", "label", "category", "linksto"),
    "icu/chartevents": ("subject_id", "hadm_id", "itemid", "charttime", "storetime"),
}
COARSE_MENU = ROOT / "ICLR_Submission/Eval/runs/staged_hospital_1023/data/coarse_list.csv"


def table_path(root, name):
    matches = [root / (name + ext) for ext in (".csv.gz", ".csv") if (root / (name + ext)).is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one CSV or CSV.GZ for {name}, found {len(matches)}")
    return matches[0]


@contextmanager
def table(root, name):
    path = table_path(root, name)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(HEADERS[name]) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{name} is missing columns {sorted(missing)}")
        yield reader


def unique_ids(root, name, key, patients=None, admissions=None):
    by_id = {}
    with table(root, name) as reader:
        for row in reader:
            identifier, subject = int(row[key]), int(row["subject_id"])
            if identifier in by_id:
                raise ValueError(f"Duplicate {key} in {name}")
            if patients is not None and subject not in patients:
                raise ValueError(f"{name} references a patient outside hosp/patients")
            if admissions is not None and admissions.get(int(row["hadm_id"])) != subject:
                raise ValueError(f"{name} has an admission outside hosp/admissions or assigned to a different subject")
            by_id[identifier] = subject
    return by_id


def census(root):
    for name in HEADERS:
        with table(root, name):
            pass
    patients = unique_ids(root, "hosp/patients", "subject_id")
    admissions = unique_ids(root, "hosp/admissions", "hadm_id", patients)
    stays = unique_ids(root, "icu/icustays", "stay_id", patients, admissions)
    return {
        "patients": len(patients), "admissions": len(admissions), "icu_stays": len(stays),
        "patients_with_admissions": len(set(admissions.values())), "patients_with_icu_stays": len(set(stays.values())),
    }


def normalize(name):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", name).casefold()))


def alias_index():
    aliases = defaultdict(set)
    def add(term, action):
        if term.strip():
            aliases[normalize(term)].add(action)
    with (HERE / "tool_descriptions.tsv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            action = row["action"]
            for term in row["request_aliases"].split("|"):
                add(term, action)
            add(action.split("/", 1)[1], action)
    with COARSE_MENU.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            add(row["L3"], f"{row['L1']}/{row['L2']}")
    return aliases


def dictionary_rows(root):
    aliases = alias_index()
    for name in ("hosp/d_labitems", "icu/d_items"):
        with table(root, name) as reader:
            for row in reader:
                exam = name == "icu/d_items"
                if exam and row["linksto"].strip().lower() != "chartevents":
                    continue
                # A bedside chart item can support that a finding was documented. It
                # cannot be treated as a physician's order to examine that system.
                matches = sorted(
                    a for a in aliases.get(normalize(row["label"]), ())
                    if (a.startswith(PE) if exam else a.startswith("Laboratory/"))
                )
                status = "exact_candidate" if len(matches) == 1 else ("ambiguous" if matches else "unmapped")
                yield {
                    "table": name, "itemid": row["itemid"], "label": row["label"],
                    "fluid": row.get("fluid", ""), "category": row["category"], "status": status,
                    "candidate_actions": " | ".join(matches),
                }


def vocabulary(root, destination):
    totals = Counter()
    if destination is None:
        for row in dictionary_rows(root):
            totals[row["table"], row["status"]] += 1
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=destination.parent,
                                    delete=False, suffix=".tmp") as stream:
                tmp = Path(stream.name)
                fields = ("table", "itemid", "label", "fluid", "category", "status", "candidate_actions")
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in dictionary_rows(root):
                    writer.writerow(row)
                    totals[row["table"], row["status"]] += 1
            tmp.replace(destination)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return {name: {k: totals[name, k] for k in ("exact_candidate", "ambiguous", "unmapped")}
            for name in ("hosp/d_labitems", "icu/d_items")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("MIMIC_IV_ROOT"),
                        help="Full PhysioNet release directory containing hosp/ and icu/, or set MIMIC_IV_ROOT")
    parser.add_argument("--release", choices=CENSUS, required=True)
    parser.add_argument("--vocabulary", type=Path, help="Optional dictionary-only mapping file for review")
    args = parser.parse_args()
    if args.root is None:
        parser.error("Pass --root or set MIMIC_IV_ROOT to the authorized local release")
    if args.vocabulary and args.vocabulary.resolve().is_relative_to(args.root.resolve()):
        parser.error("Place the vocabulary output outside the source release")
    counts = census(args.root)
    actual = tuple(counts[k] for k in ("patients", "admissions", "icu_stays"))
    if actual != CENSUS[args.release]:
        raise ValueError(f"Full v{args.release} census mismatch: patients/admissions/ICU stays {actual}; "
                         f"expected {CENSUS[args.release]}. Verify the source release before pretraining.")
    print(json.dumps({"release": args.release, "census": counts,
                      "mapping": vocabulary(args.root, args.vocabulary)}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
