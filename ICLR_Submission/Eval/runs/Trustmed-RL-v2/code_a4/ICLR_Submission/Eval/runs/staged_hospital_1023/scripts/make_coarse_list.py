"""make_coarse_list — a coarser order list out of the v4 list.

    python -B scripts/make_coarse_list.py        # writes data/coarse_list.csv, coarse_mapping.csv, coarse_readings.csv

The v4 list (artifacts/hospital_order_catalog_v4_20261123/L1_L2_L3_names_only.csv) is read, never written. Each
of its orders is kept, merged into another or dropped by the first of these rules that applies:

  1. gene tests by method. The per-gene orders of Molecular genetics ("BRAF sequencing", "ALK FISH", ...) give way
     to four orders that name a method — sequencing or mutation testing, gene panel, fusion or rearrangement, RNA —
     and FISH becomes one order of Cytogenetics. Each returns a record by the words of its name (the list's fourth
     column, `returns`: hospital_catalog rule 7), never one whose name has the name of a microbe.
  2. "Orbital imaging — <purpose>" is one order, "Orbital imaging", which returns every imaging study of the orbits.
  3. two names of one test: the name the rule module itself uses is kept.
  4. a name that is no test (my reading: problem E of list_menu_oddities.py) is dropped when no record is that order.
  5. an examination none of whose orders is a record's own ("Immunocytochemistry — CD3", "CT-guided biopsy —
     Chest") is one order without a field, which returns any study of that examination.
  6. one field written twice (the parts in another order, a remark the anatomy does not read) is one order.
  7. an order that joins body parts is kept when at least KEEP records are that combination and dropped otherwise:
     a study of several parts is still returned by the order of each part.
  8. in an examination that has records, a field that returns no record of the cases whole ("PET — Knee",
     "Catheter angiography — Breast": the examination crossed with every body part) is dropped. Such an order
     only ever returned a study of a wider field; a record all of whose orders are such keeps one of them. An
     examination none of the cases has ("CT colonography", "Stress echocardiography") keeps its order.

What each v4 order returns today is read from data/menu_orders.csv (list_menu_oddities.py), so run that first.
Rule 8 builds the catalogue of the list so far on the cases (about half a minute).

The record names read by hand (code/hospital_readings.csv) name orders of the v4 list. data/coarse_readings.csv is
the same table for this list: an order that was merged or replaced is written as the order it became, and one that
was dropped as its category (the record then stays on the last line of that category). Rule 8 is run with it, so an
order a name was read as returns that record and stays. Build the catalogue of this list with
    python -B ../../code/hospital_catalog.py --list data/coarse_list.csv --readings data/coarse_readings.csv --out ...
"""

from __future__ import annotations

import collections
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = ROOT.parents[1] / "code"
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))
sys.stdout.reconfigure(encoding="utf-8")

import hospital_catalog as H                # noqa: E402

DATA = ROOT / "data"
OUT_LIST, OUT_MAP = DATA / "coarse_list.csv", DATA / "coarse_mapping.csv"
OUT_READINGS = DATA / "coarse_readings.csv"
KEEP = 3                                    # records that are a combination of body parts for its order to stay

LAB, IMG = "Laboratory", "Imaging"
GENETICS, CYTO, EYE = "Molecular genetics", "Cytogenetics", "Ophthalmic imaging"

# what tells a test of a microbe from a test of the patient's own genes: no gene order returns such a name
MICROBE = (r"virus|viral|virolog|bacteri|microb|fung|mycolog|mycobact|tubercul|parasit|pathogen|infectio|"
           r"\b1[268]s\b|\brrna\b|\bits-?\d?\b|ribosomal|leishman|kdna|pneumocystis|herpes|\bhpv\b|papilloma|influenza|"
           r"sars|cov-?2|\bhiv\b|\bhcv\b|\bhbv\b|hepatitis|\bcmv\b|cytomegalo|\bebv\b|epstein|\bjc\b|filari|plasmodi|"
           r"malaria|toxoplasm|aspergill|candida|cryptococc|acanthamoeba|chlamyd|mycoplasma|borrelia|treponem|"
           r"legionell|bartonell|brucell|rickettsi|leprae|nested pcr|drug-resistance|line probe|phylogen")
NOT_A_GENE_TEST = (r"protein sequenc|amino acid|in silico|\bhla\b|hemoglobin|haemoglobin|pedigree review|"
                   r"rearrangement|clonality|\bfusion|translocation")       # the last four: the fusion order's


def finds(words: str, also_not: str = "") -> str:
    """The regular expression of a gene order: one of `words`, in a name with none of the microbes'."""
    no = MICROBE + ("|" + also_not if also_not else "")
    return rf"^(?!.*(?:{no})).*(?:{words})"


SEQUENCING = "Gene sequencing or mutation testing"
PANEL = "Gene panel sequencing (next-generation sequencing)"
FUSION = "Fusion gene or gene rearrangement testing"
RNA = "RNA testing (RT-PCR / fusion transcript / gene expression)"
FISH = "Fluorescence in situ hybridization (FISH)"
METHODS = [     # the orders that replace the per-gene ones: (category, name, what a record's name has)
    (GENETICS, SEQUENCING, finds(
        r"mutation|variant|sequenc|genotyp|sanger|\brflp\b|oncogene|germline|\bc\.\d+|deletion|duplication|"
        r"copy-number|\bmlpa\b|ligation-dependent|"
        r"\bgen(?:e|es|etic)\b[^,;]*\b(?:test|testing|analysis|analyses|study|studies|screen|screening|evaluations?)\b|"
        r"molecular (?:genetic )?(?:analysis|testing)", NOT_A_GENE_TEST)),
    (GENETICS, PANEL, finds(
        r"next-generation sequencing|\bngs\b|\b\d+-gene\b|multi-?gene|"
        r"\b(?:gene|genetic|cancer|sequencing|rasopathy) panels?\b")),
    (GENETICS, FUSION, finds(
        r"\bfusion|rearrangement|clonality|translocation|break-?apart|bcr[-/:\s]*abl|eto/aml1|aml1[-/]eto|pml[-/]rara")),
    (GENETICS, RNA, finds(
        r"rt-?pcr|reverse[- ]transcri|\btranscripts?\b|\bmrna\b|gene expression|\bcdna\b|rna[- ]?seq|northern blot")),
    (CYTO, FISH, finds(r"\bfish\b|fluorescen\w* in situ hybridi[sz]ation")),
]
BY_SUFFIX = {" sequencing": (GENETICS, SEQUENCING), " variant testing": (GENETICS, SEQUENCING),
             " fusion testing": (GENETICS, FUSION), " FISH": (CYTO, FISH)}
KEPT_GENE = {"Whole-exome sequencing": r"exome", "Whole-genome sequencing": r"whole[- ]genome sequenc|genome sequencing"}
ALSO_RETURNS = {    # an order of the v4 list that is kept, and the other wordings of the same examination
    (LAB, CYTO, "Karyotype analysis"): finds(r"karyotyp|chromosom(?:e|al) (?:analysis|study|studies)|cytogenetic"),
    (LAB, CYTO, "Chromosomal microarray"): finds(
        r"microarray|array comparative|array[- ]cgh|\bacgh\b|snp array|comparative genomic hybridi[sz]ation"),
    **{(LAB, GENETICS, name): finds(words) for name, words in KEPT_GENE.items()},
}
ORBITAL = "Orbital imaging"
ORBITAL_RETURNS = r"\borbit"
ALSO_NO_TEST = {    # read as problem E after list_menu_oddities.py was written
    ("Pathology", "Cytopathology", "Fine-needle aspiration cytology — Brain / Pancreas"):
        "the record read as this order is of the 'pancreatic head': 'head' was read as the brain",
}
NOT_THE_SAME = {    # two fields the anatomy reads as one region and a hospital orders apart
    (IMG, "Doppler and vascular ultrasonography", "Doppler ultrasound — Renal arteries"),
    (IMG, "Doppler and vascular ultrasonography", "Doppler ultrasound — Renal veins"),
}
PREFERRED = {       # of the orders of one field, the name that says what the records are (four lung V/Q scans)
    (IMG, "Nuclear medicine", "Scintigraphy — Lung / Ventilation-perfusion"),
}


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    rules = H.V4Rules()
    pairs = H.read_list(H.DEFAULT_LIST)
    linker = H.Linker(pairs, rules)
    rows = [(*pair.split("/", 1), name) for pair, names in pairs.items() for name in names if name != H.OTHER]
    menu = {(m["section"], m["category"], m["order"]): m for m in table(DATA / "menu_orders.csv")}
    assert set(menu) == set(rows), "data/menu_orders.csv is not of this list: run list_menu_oddities.py"
    own = {row: int(menu[row]["records that are this order"]) for row in rows}
    held = {row: int(menu[row]["records it returns whole"]) for row in rows}
    place = {row: n for n, row in enumerate(rows)}
    no_test = {(m["section"], m["category"], m["order"]): m["why"] for m in table(DATA / "menu_odd_names.csv")
               if m["problem"].startswith("E.")}
    no_test.update(ALSO_NO_TEST)
    assert set(no_test) | NOT_THE_SAME | PREFERRED <= set(rows)
    protected = {tuple([*target.split(H.ITEM_SEP, 1)[0].split("/", 1), target.split(H.ITEM_SEP, 1)[1]])
                 for targets in H.ALTERNATIVES.values() for target in targets if H.ITEM_SEP in target}
    assert protected <= set(rows), protected - set(rows)

    fate: dict[tuple, tuple[str, list[tuple], str]] = {}        # v4 order -> (what became of it, the orders, why)
    returns: dict[tuple, str] = dict(ALSO_RETURNS)
    added: dict[tuple, list[tuple]] = collections.defaultdict(list)     # category -> new orders, shown first

    def say(row: tuple, what: str, to: list[tuple], why: str) -> None:
        assert row not in fate, row
        fate[row] = (what, to, why)

    # 1. gene tests by method
    for category, name, words in METHODS:
        added[(LAB, category)].append((LAB, category, name))
        returns[(LAB, category, name)] = words
    for row in rows:
        if row[:2] != (LAB, GENETICS) or row[2] in KEPT_GENE:
            continue
        to = next((target for suffix, target in BY_SUFFIX.items() if row[2].endswith(suffix)), None)
        assert to is not None, f"a gene order of no known method: {row[2]}"
        say(row, "replaced by", [(LAB, *to)], "a gene test is ordered by its method, not gene by gene")

    # 2. Orbital imaging
    orbital = [row for row in rows if row[:2] == (IMG, EYE) and row[2].partition(" — ")[0] == ORBITAL]
    assert orbital and not any(own[row] for row in orbital)
    added[(IMG, EYE)].append((IMG, EYE, ORBITAL))
    returns[(IMG, EYE, ORBITAL)] = ORBITAL_RETURNS
    for row in orbital:
        say(row, "merged into", [(IMG, EYE, ORBITAL)],
            "one order: what follows the dash is a purpose or a stage of disease, and no record is this order")

    # 3. two names of one test: the rule module's own
    for group in linker.alike_names():
        members = [tuple([*label.split(H.ITEM_SEP, 1)[0].split("/", 1), label.split(H.ITEM_SEP, 1)[1]]) for label in group]
        if any(m in fate for m in members):
            continue
        its_own = [m for m in members if any(H.canon(c.name) == H.canon(m[2]) for c in rules.read(m[0], m[2]))]
        keep = (its_own or sorted(members, key=lambda m: (len(m[2]), place[m])))[0]
        for m in members:
            if m != keep:
                say(m, "merged into", [keep], "another name of the same test")

    # 4. a name that is no test, and no record's
    for row, why in no_test.items():
        if row not in fate and not own[row] and row not in protected:
            say(row, "dropped", [], f"not a test: {why}")

    # 5-7. examinations ordered by field
    families: dict[tuple, list[tuple]] = collections.OrderedDict()
    for row in rows:
        if row[0] in H.FIELD_L1 and row not in fate:
            families.setdefault((*row[:2], row[2].partition(" — ")[0]), []).append(row)
    for (l1, l2, head), members in families.items():
        if len(members) > 1 and not any(own[m] for m in members) and not any(m in protected for m in members):
            keep = (l1, l2, head)                                           # 5. no record names a field of it
            if keep not in members:
                added[(l1, l2)].append(keep)
            for m in members:
                if m != keep:
                    say(m, "merged into", [keep], "none of this examination's orders is a record's own: one order "
                                                  "without a field, which returns any study of the examination")
            continue
        if H._family(head) in linker._by_marker:
            continue
        sited: dict[frozenset, list[tuple]] = collections.OrderedDict()
        for m in members:
            _, dash, tail = m[2].partition(" — ")
            regions = (frozenset(linker._regions(tail, l1 != IMG))
                       if dash and "unspecified" not in H.canon(tail) else frozenset())
            if regions and m not in NOT_THE_SAME:
                sited.setdefault(regions, []).append(m)
        single = {next(iter(regions)) for regions in sited if len(regions) == 1}
        for regions, group in sited.items():
            group.sort(key=lambda m: (m not in protected, m not in PREFERRED, m[2].count(" / "), -own[m], len(m[2]),
                                      place[m]))
            keep, n = group[0], max(own[m] for m in group)
            wrong = next((m for m in group if m in no_test), None)
            # a part with no order of its own in this examination ("MR angiography — Neck / Carotid arteries": the
            # vessel is the field, the region says where) makes the order the only one for that part: it stays
            bare = sorted(r for r in regions if r not in single and not any(linker._within(r, s) for s in single))
            if len(regions) > 1 and not any(m in protected for m in group) and (wrong or (n < KEEP and not bare)):
                why = (f"joins body parts and {n or 'no'} record{'' if n == 1 else 's'} "       # 7. joined body parts
                       f"{'is' if n == 1 else 'are'} that combination (fewer than {KEEP}): a study of several parts "
                       "is returned by the order of each part")
                if wrong:
                    why = f"not a test: {no_test[wrong]}"
                for m in group:
                    say(m, "dropped", [], why)
                continue
            for m in group[1:]:                                             # 6. one field written twice
                if m not in protected:
                    say(m, "merged into", [keep], "the same field as another order of this examination")

    def readings() -> list[dict]:
        """The names read by hand, each order as the list so far has it; an order that is gone: its category."""
        out: list[dict] = []
        for r in table(H.DEFAULT_READINGS) if H.DEFAULT_READINGS.is_file() else ():
            if r.get("order"):
                pair, test = r["order"].split(H.ITEM_SEP, 1)
                row = (*pair.split("/", 1), test)
                _, to, _ = fate.get(row, ("kept", [row], ""))
                if to:
                    r = {**r, "order": f"{to[0][0]}/{to[0][1]}{H.ITEM_SEP}{to[0][2]}"}
                else:
                    r = {**r, "order": "", "category": pair,
                         "basis": f"{r.get('basis', '')} — that order is not on this list: its category"}
            out.append(r)
        return out

    def listed() -> list[tuple]:
        """The new list, in the order of the old."""
        out: list[tuple] = []
        seen: set[tuple] = set()
        for pair in pairs:
            l1, l2 = pair.split("/", 1)
            for row in [*added.get((l1, l2), ()), *(r for r in rows if r[:2] == (l1, l2))]:
                if row not in fate and row not in seen:
                    seen.add(row)
                    out.append(row)
        return out

    def write(out: list[tuple]) -> None:
        with OUT_LIST.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["L1", "L2", "L3", H.RETURNS])
            w.writerows([*row, returns.get(row, "")] for row in out)

    # 8. a field that returns no record whole, in an examination that has records. What each order of the list so
    # far returns is built once, on the cases
    out = listed()
    write(out)
    built, _ = H.build(OUT_LIST, readings=readings())
    label = {f"{row[0]}/{row[1]}{H.ITEM_SEP}{row[2]}": row for row in out}
    whole = {o for entry in built["records"].values() for o in entry.get("cover", ())}
    family = lambda row: (*row[:2], row[2].partition(" — ")[0])          # noqa: E731
    with_records = {family(label[o]) for o in whole if o in label}
    idle = {o for o, row in label.items()
            if o not in whole and row in menu and row not in protected and row not in returns
            and row[0] in H.FIELD_L1 and " — " in row[2] and family(row) in with_records
            and H._family(row[2].partition(" — ")[0]) not in linker._by_marker}
    # ... a record all of whose orders are such keeps the one that returns most of those records
    left = [doors for entry in built["records"].values()
            if (doors := {o for o in (*entry.get("cover", ()), *entry.get("extra", ())) if o in label}) and doors <= idle]
    stays: list[str] = []
    while left:
        best = max(sorted(idle), key=lambda o: (sum(o in doors for doors in left), -o.count(" / "), -len(o),
                                                -place[label[o]]))
        idle.discard(best)
        stays.append(best)
        left = [doors for doors in left if best not in doors]
    gone = {label[o] for o in idle}
    why8 = ("no record of the cases is returned whole by this order, and each record it holds a part of is returned "
            "by another order of the examination")
    for row, (what, to, _) in list(fate.items()):
        if what == "merged into" and to[0] in gone:
            fate[row] = ("dropped", [], why8)
    for row in gone:
        say(row, "dropped", [], why8)

    out = listed()
    seen = set(out)
    for what, to, _ in fate.values():
        assert all(t in seen for t in to), [t for t in to if t not in seen]
    assert protected <= seen and set(returns) <= seen, set(returns) - seen
    write(out)
    with OUT_MAP.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "category", "order of the v4 list", "what became of it", "category of the new order",
                    "order of the new list", "why", "records that are this order", "records it returns whole"])
        for row in rows:
            what, to, why = fate.get(row, ("kept", [row], ""))
            assert len(to) <= 1, (row, to)
            w.writerow([*row, what, *(to[0][1:] if to else ("", "")), why, own[row], held[row]])

    mine = readings()
    if mine:
        with OUT_READINGS.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mine[0]))
            w.writeheader()
            w.writerows(mine)
        moved = sum(1 for a, b in zip(table(H.DEFAULT_READINGS), mine) if a.get("order") and a["order"] != b["order"])
        print(f"{OUT_READINGS}: {len(mine)} names; {moved} orders written as this list has them, "
              f"{sum(1 for b in mine if 'not on this list' in b.get('basis', ''))} of them gone (their category)")
        H.read_readings(OUT_READINGS)
    H.read_list(OUT_LIST)                                                   # the builder reads it
    by = collections.Counter((row[0], fate.get(row, ("kept",))[0]) for row in rows)
    print(f"{OUT_LIST}: {len(out)} orders in {len({r[:2] for r in out})} categories (v4: {len(rows)})")
    for l1 in dict.fromkeys(r[0] for r in rows):
        was, now = sum(1 for r in rows if r[0] == l1), sum(1 for r in out if r[0] == l1)
        print(f"  {l1}: {was} -> {now}   " + ", ".join(f"{what} {n}" for (s, what), n in sorted(by.items()) if s == l1))
    reasons = collections.Counter(why.split(":")[0].split("  [")[0][:70] for _, _, why in fate.values())
    for why, n in reasons.most_common():
        print(f"  {n:4d}  {why}")
    lost = [(row, why) for row, (what, _, why) in fate.items() if what == "dropped" and own[row]]
    print(f"dropped although a record is that order: {len(lost)}")
    for row, why in lost:
        print(f"   {row[1]}: {row[2]}  [{own[row]}]  {why[:110]}")
    print(f"new orders: {[t[2] for rows_ in added.values() for t in rows_]}")
    if "--review" in sys.argv:
        into = collections.defaultdict(list)
        for row, (what, to, why) in fate.items():
            if what == "merged into" and (why.startswith("the same field") or why.startswith("none of this")):
                into[(why[:14], to[0])].append(f"{row[2].partition(' — ')[2] or row[2]}[{own[row]}/{held[row]}]")
        for (why, keep), members in into.items():
            print(f"   {why} | {keep[1]}: {keep[2]} [{own.get(keep, '-')}/{held.get(keep, '-')}]  <-  " + " | ".join(members))
        print("combined orders that stay:")
        for row in out:
            _, dash, tail = row[2].partition(" — ")
            if row[0] in H.FIELD_L1 and dash and len(linker._regions(tail, row[0] != IMG)) > 1:
                print(f"   {row[1]}: {row[2]}  [{own.get(row, '-')}/{held.get(row, '-')}]")
    print(f"{OUT_MAP}: {len(rows)} rows")


if __name__ == "__main__":
    main()
