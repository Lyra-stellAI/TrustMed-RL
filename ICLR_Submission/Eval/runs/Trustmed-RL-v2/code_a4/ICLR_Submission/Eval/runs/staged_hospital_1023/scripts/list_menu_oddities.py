"""The orders of the hospital menu whose NAME is odd, and what every order of the menu stands for — offline.

For each of the orders the doctor is shown at order level "hospital" (the list the catalogue was built from):

  * the records of the 1,023 cases that ARE that order (the same examination of exactly the same field, or the
    same laboratory test) and the records it returns whole — read with the catalogue's own linker;
  * the problems of its name, by these checks:
      A  no machine named, or a purpose / disease where the body part should be        (mechanical: "Orbital imaging")
      B  joins body parts that are not next to each other                              (mechanical: ZONES below)
      C  the same parts as another order of its category, written in another order     (mechanical)
      D  one of two names the rule module reads as one test                            (from the catalogue audit)
      E  the name is not a test a laboratory or department offers                      (NOT_A_TEST: my reading)
      F  listed under the wrong category                                               (MISFILED: my reading)
    and, apart from the name:
      G  returns nothing in any of the 1,023 cases                                     (from the catalogue audit)
      H  one of many orders for the same infectious agent that differ by a word        (mechanical, 8 or more)

    python list_menu_oddities.py  -> ../data/menu_orders.csv     (every order of the menu, one row each)
                                     ../data/menu_odd_names.csv  (one row per order and problem A-F)
"""
import collections
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / "code"
DATA = HERE.parent / "data"
sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

import hospital_catalog as H    # noqa: E402
import sp_consult as S          # noqa: E402
import staged_consult as G      # noqa: E402

catalog = H.load()
audit = json.loads((CODE / "hospital_catalog.audit.json").read_text(encoding="utf-8"))
assert audit["catalog"] == catalog.sha, "the audit beside the catalogue is of another build"
linker = H.Linker(H.read_list(H.DEFAULT_LIST), H.V4Rules())
FIELD_L1 = ("Imaging", "Pathology", "Diagnostic procedures")

# ---- what each order stands for in the data ---------------------------------------------------------------------
own: dict = collections.defaultdict(collections.Counter)    # order -> record names that are that order
held: dict = collections.defaultdict(collections.Counter)   # order -> record names it returns whole
done: dict = {}
studies = 0
for row in H._rows(H.DEFAULT_PROFILES):
    flat = G.adapt_row(row, {}, lines=True)
    seen: set = set()
    for section, (l1, _, _) in S.TEST_SECTIONS.items():
        for item in flat.get(section) or ():
            if (section, item.get("study")) in seen:        # another picture of a study already counted
                continue
            seen.add((section, item.get("study")))
            studies += 1
            name, modality, stain = (H._clean(item.get(k)) for k in ("test_name", "modality", "stain"))
            key = (l1, name, modality, stain)
            if key not in done:
                is_, has = [], []
                for c in linker._read(l1, name, modality, stain):
                    found = linker._one(c, name, "")
                    is_ += [*found.own, *found.same]
                    has += list(found.cover)
                done[key] = (H._unique(is_), H._unique(has))
            for label in done[key][0]:
                own[label][name] += 1
            for label in done[key][1]:
                held[label][name] += 1

# ---- the checks -------------------------------------------------------------------------------------------------
HEAD, NECK, CHEST, ABDOMEN, PELVIS, UPPER, LOWER = "head", "neck", "chest", "abdomen", "pelvis", "upper limb", "lower limb"
ZONES = {
    **dict.fromkeys("brain orbit eye paranasal_sinuses face mandible maxilla temporal_bone pituitary cerebral_vessels "
                    "jaw jaws tmj".split(), {HEAD}),
    **dict.fromkeys("neck cervical_spine carotid_arteries vertebral_arteries thyroid parathyroid larynx".split(), {NECK}),
    **dict.fromkeys("chest heart coronary_arteries pulmonary_arteries breast thoracic_spine lung pleura".split(), {CHEST}),
    **dict.fromkeys("abdomen liver spleen biliary pancreas duodenum stomach small_bowel kidneys adrenal renal_vessels "
                    "lumbar_spine".split(), {ABDOMEN}),
    **dict.fromkeys("pelvis bladder prostate uterus adnexa testes penis sacrum sacroiliac".split(), {PELVIS}),
    **dict.fromkeys("shoulder humerus elbow forearm wrist hand upper_limb upper_limb_vessels".split(), {UPPER}),
    **dict.fromkeys("femur knee lower_leg ankle foot lower_limb lower_limb_vessels".split(), {LOWER}),
    "salivary": {HEAD, NECK}, "salivary_gland": {HEAD, NECK}, "esophagus": {NECK, CHEST}, "aorta": {CHEST, ABDOMEN, PELVIS},
    "urinary_tract": {ABDOMEN, PELVIS}, "colon": {ABDOMEN, PELVIS}, "lumbosacral_spine": {ABDOMEN, PELVIS},
    "hip": {PELVIS, LOWER},
    **dict.fromkeys("spine bone bone_marrow lymph_node skin nerve muscle whole_body soft_tissue".split(), set()),
}
NEXT = {frozenset(p) for p in ((HEAD, NECK), (NECK, CHEST), (CHEST, ABDOMEN), (ABDOMEN, PELVIS), (NECK, UPPER),
                               (CHEST, UPPER), (PELVIS, LOWER))}
unzoned: collections.Counter = collections.Counter()


def apart(regions: list[str]) -> list[str]:
    """The groups of body zones an order's field falls into, when they are not next to each other (else [])."""
    zones: set = set()
    for r in regions:
        if r not in ZONES:
            unzoned[r] += 1
        zones |= ZONES.get(r, set())
    groups: list[set] = []
    for z in sorted(zones):
        joined = [g for g in groups if any(frozenset((z, other)) in NEXT for other in g)]
        for g in joined:
            groups.remove(g)
        groups.append({z}.union(*joined))
    return [" + ".join(sorted(g)) for g in groups] if len(groups) > 1 else []


NOT_A_TEST = {      # my reading, order by order
    "Laboratory/Virology: Hepatitis C virus hbsag antibody testing": "HBsAg is a hepatitis B antigen, not a hepatitis C test",
    "Laboratory/Virology: Hepatitis C virus surface antibody testing": "'surface antibody' is a hepatitis B test; hepatitis C has none",
    "Laboratory/Virology: Hepatitis B virus e antigen antigen testing": "'antigen' is written twice; the same test as 'Hepatitis B e antigen'",
    "Laboratory/Virology: Hepatitis B virus envelope antigen testing": "the hepatitis B antigens ordered are the surface and the e antigen; 'envelope antigen' is neither's name",
    "Laboratory/Virology: Hepatitis B virus envelope antibody testing": "the hepatitis B antibodies ordered are surface, core and e; 'envelope antibody' is none of their names",
    "Laboratory/Virology: Epstein–Barr virus ebna nucleic acid testing": "EBNA is a protein, tested by the antibody to it; the nucleic-acid test is of EBV DNA",
    "Laboratory/Virology: Epstein–Barr virus capsid antigen testing": "the capsid antigen is tested by the antibodies to it (VCA IgG / IgM), listed separately",
    "Laboratory/Virology: HIV surface antibody testing": "no HIV test of that name",
    "Laboratory/Virology: HIV p24 antibody testing": "p24 is ordered as an antigen",
    "Laboratory/Bacteriology: Treponema pallidum culture": "Treponema pallidum is not cultured in a clinical laboratory",
    "Laboratory/Biochemical genetics: Urine organic-acid analysis — Urine": "the specimen is said twice; the same as the row without it",
    "Laboratory/Blood gases: Arterial blood-gas analysis — Arterial blood": "the specimen is said twice; the same as the row without it",
    "Laboratory/Blood gases: Venous blood-gas analysis — Venous blood": "the specimen is said twice; the same as the row without it",
    "Imaging/Radiography: Radiography — Brain": "a radiograph does not show the brain; a film of the head is a skull radiograph",
    "Imaging/Radiography: Radiography — Skin": "not an examination a radiology department offers",
    "Imaging/Ultrasonography: Ultrasound — Coronary arteries": "the record behind it is an intravascular ultrasound, done during cardiac catheterisation",
    "Pathology/Surgical pathology: Histopathologic examination — Kidneys / Pelvis": "the records read as this order are of a 'renal pelvic mass': the renal pelvis is part of the kidney, not the pelvis",
    "Pathology/Surgical pathology: Histopathologic examination — Brain / Pancreas": "the records read as this order are of a 'pancreatic head mass': 'head' was read as the brain",
}
MISFILED = {        # my reading, order by order
    "Imaging/Mammography: Breast MRI — Breast": "an MRI, listed under Mammography",
    "Imaging/Mammography: Stereotactic breast biopsy — Breast": "a biopsy procedure, listed under Mammography",
    **dict.fromkeys(("Imaging/Fluoroscopy: Fluoroscopic examination — Cardiac catheterization",
                     "Imaging/Fluoroscopy: Fluoroscopic examination — Pulmonary angiography",
                     "Imaging/Fluoroscopy: Fluoroscopic examination — Aortography",
                     "Imaging/Fluoroscopy: Fluoroscopic examination — Renal angiography",
                     "Imaging/Fluoroscopy: Fluoroscopic examination — Upper-limb angiography",
                     "Imaging/Fluoroscopy: Fluoroscopic examination — Lower-limb angiography",
                     "Imaging/Fluoroscopy: Fluoroscopic examination — Vascular intervention"),
                    "catheter angiography, listed under Fluoroscopy although the list has a Catheter angiography category"),
    "Imaging/Ultrasonography: Ultrasound — Heart": "echocardiography has its own category",
    **dict.fromkeys(("Imaging/Ultrasonography: Ultrasound — Carotid arteries",
                     "Imaging/Ultrasonography: Ultrasound — Lower-limb vessels",
                     "Imaging/Ultrasonography: Ultrasound — Upper-limb vessels"),
                    "vascular ultrasound has its own category (Doppler and vascular ultrasonography)"),
    **dict.fromkeys(("Imaging/Ultrasonography: Ultrasound — Eye", "Imaging/Ultrasonography: Ultrasound — Orbits"),
                    "ultrasound of the eye and orbit is listed under Ophthalmic imaging as well"),
}
ANATOMY_OF_THE_ORBIT = {"orbit", "optic nerves", "extraocular muscles", "lacrimal system"}
AGENT_CATEGORIES = {"Virology", "Bacteriology", "Mycobacteriology", "Mycology", "Parasitology"}
AGENT_ENDS = re.compile(r"^(antibod|antigen|dna$|rna$|nucleic|culture|ig[gma]\b|capsid|nuclear|core|surface|e$|envelope|"
                        r"ebna|vca|hbsag|p24|particle|hemagglutination|galactomannan)", re.I)


def agent_of(name: str) -> str:
    words = name.split()
    cut = next((i for i, w in enumerate(words) if i and AGENT_ENDS.match(w)), None)
    if cut is None:
        return ""
    return " ".join(w for w in words[:cut] if w.lower() not in ("virus", "complex"))


labels = [f"{pair}{H.ITEM_SEP}{test}" for pair in catalog.pairs for test in catalog.tests(pair) if test != H.OTHER]
assert set(NOT_A_TEST) | set(MISFILED) <= set(labels), sorted((set(NOT_A_TEST) | set(MISFILED)) - set(labels))
alike = {}
for a, b in audit["list"]["names read as one order"]:
    alike[a], alike[b] = b, a
nothing = set(audit["list"]["orders no record is returned by"])
by_parts: dict = collections.defaultdict(list)
agents: dict = collections.defaultdict(list)
for label in labels:
    pair, test = label.split(H.ITEM_SEP, 1)
    head, dash, tail = test.partition(" — ")
    if dash:
        by_parts[(pair, head, frozenset(p.strip().lower() for p in tail.split(" / ")))].append(label)
    if pair.split("/", 1)[1] in AGENT_CATEGORIES and agent_of(test):
        agents[(pair, agent_of(test))].append(label)

orders: list[dict] = []
odd: list[dict] = []
for label in labels:
    pair, test = label.split(H.ITEM_SEP, 1)
    l1, l2 = pair.split("/", 1)
    head, dash, tail = test.partition(" — ")
    problems: list[tuple[str, str]] = []
    if head == "Orbital imaging":
        problems.append(("A. no machine named, or a purpose / disease where the body part should be",
                         "'Orbital imaging' names no machine" + ("" if tail.lower() in ANATOMY_OF_THE_ORBIT else
                                                                  f"; '{tail}' is a purpose or a disease, not a body part")))
    elif dash and l1 in FIELD_L1:
        groups = apart(linker._regions(tail, l1 != "Imaging"))
        if groups:
            problems.append(("B. joins body parts that are not next to each other", " | ".join(groups)))
    if dash:
        twins = [x for x in by_parts[(pair, head, frozenset(p.strip().lower() for p in tail.split(" / ")))] if x != label]
        if twins:
            problems.append(("C. the same parts as another order, written in another order",
                             "also listed: " + "; ".join(t.split(H.ITEM_SEP, 1)[1] for t in twins)))
    if label in alike:
        problems.append(("D. one of two names read as one test", "also listed: " + alike[label].split(H.ITEM_SEP, 1)[1]))
    if label in NOT_A_TEST:
        problems.append(("E. not a test a laboratory or department offers (my reading)", NOT_A_TEST[label]))
    if label in MISFILED:
        problems.append(("F. listed under the wrong category (my reading)", MISFILED[label]))
    family = agents.get((pair, agent_of(test)), []) if l2 in AGENT_CATEGORIES else []
    is_ = own.get(label, collections.Counter())
    row = {"section": l1, "category": l2, "order": test,
           "records that are this order": sum(is_.values()),
           "their names": "; ".join(f"{n} ×{c}" if c > 1 else n for n, c in is_.most_common(4)),
           "records it returns whole": sum(held.get(label, {}).values()),
           "returns nothing in any case": "yes" if label in nothing else "",
           "orders for the same agent": len(family) if len(family) >= 8 else "",
           "problems of the name": "; ".join(p[0][:1] for p in problems)}
    orders.append(row)
    for problem, why in problems:
        odd.append({"section": l1, "category": l2, "order": test, "problem": problem, "why": why,
                    "records that are this order": row["records that are this order"],
                    "their names": row["their names"], "records it returns whole": row["records it returns whole"],
                    "returns nothing in any case": row["returns nothing in any case"]})

for path, table in (("menu_orders.csv", orders), ("menu_odd_names.csv", sorted(odd, key=lambda r: (r["problem"], r["section"], r["category"], r["order"])))):
    with (DATA / path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

print(f"catalogue {catalog.sha}: {len(catalog.pairs)} categories, {len(labels)} orders; studies read {studies}")
print("orders with a record that is that order:", sum(1 for r in orders if r["records that are this order"]),
      "| that return a record whole:", sum(1 for r in orders if r["records it returns whole"]),
      "| that return nothing in any case:", sum(1 for r in orders if r["returns nothing in any case"]))
print("regions without a zone (read as anywhere):", dict(unzoned))
flagged = {(r["section"], r["category"], r["order"]) for r in odd}
print(f"\norders with an odd name: {len(flagged)} of {len(labels)}; by problem (orders):")
for problem, count in sorted(collections.Counter(r["problem"] for r in odd).items()):
    rows = [r for r in odd if r["problem"] == problem]
    none = sum(1 for r in rows if not r["records that are this order"])
    print(f"  {count:4d}  {problem}   [no record of the data is that order: {none}]")
    print("        by category:", dict(collections.Counter(r["category"] for r in rows).most_common(8)))
    for r in rows[:14]:
        print(f"          {r['category']}: {r['order']}  <- {r['why']}"
              + (f"  | is: {r['their names']}" if r["their names"] else ""))
print("\nby section, orders with an odd name:", dict(collections.Counter(s for s, _, _ in flagged)))
print("\nagents with 8 or more orders:")
for (pair, agent), family in sorted(agents.items(), key=lambda kv: -len(kv[1])):
    if len(family) >= 8:
        print(f"  {len(family):3d}  {pair.split('/', 1)[1]}: {agent}")
print("\nhow many orders return the commonest studies whole:")
for name in ("Chest radiograph", "Brain MRI", "Abdominal ultrasonography", "Chest CT", "Abdominal CT"):
    n = sum(1 for label in labels if name in held.get(label, {}))
    print(f"  {n:4d}  {name}")
