"""hospital_catalog — a hospital order list, and which of its orders return which result.

    python hospital_catalog.py                   # rebuild hospital_catalog.json (+ .audit.json) from the order list,
                                                 # its rule module and the staged profiles
    python hospital_catalog.py --show            # print every category's list
    python hospital_catalog.py --explain "Serum electrolytes"      # how a record of that name is read, and
                                                                   # the orders that return it

Order level "hospital" of staged_consult. The doctor orders the way a hospital
is ordered from: an L1/L2 category first (Laboratory/Hematology), then the
orders listed under it (Complete blood count with differential, Hemoglobin
measurement, ...). The list is the hospital order catalogue v4
(`artifacts/hospital_order_catalog_v4_*/L1_L2_L3_names_only.csv`), names
untouched, plus one last line per category for what no order names.

A case record is not filed under one name of that list. It is RETURNED BY every
order that would report it in a hospital:

1. the same test. The record's name is read by the catalogue's own rule module
   (`build_catalog.map_name`), never by this one; a name that module leaves
   under-specified ("Troponin", "Complete blood count") is returned by each
   order the module names as what it may have been (Troponin I, Troponin T;
   with and without differential), and a result component by the order that
   reports it (INR by Prothrombin time).
   Two names the list carries for one test are one order ("Urea" and "Blood
   urea nitrogen", "Hepatitis C antibody" and "Hepatitis C virus antibody
   testing"); the same test in another specimen is another order ("Sodium —
   Urine" is not "Sodium").
2. a panel returns its components. Basic metabolic panel returns a sodium, a
   creatinine, a "Serum electrolytes"; Complete blood count returns a
   hemoglobin. The compositions are the standard ones (`PANELS`), and a panel
   that holds every component of another returns that one too.
3. a single test returns its own value and nothing else. A laboratory report
   with measured values is a list of lines, one per value; each line is
   returned by the orders that report that analyte, so Sodium ordered on a
   report of sodium, potassium and chloride returns the sodium. The order that
   returns the last line still out returns the report whole, sentence and all.
4. a study is returned by an order whose field contains it. Same examination
   (a high-resolution CT, a CT angiography are other examinations than a CT),
   and every region the study states is the order's region or lies inside it:
   "CT — Chest / Abdomen / Pelvis" returns a chest CT. An examination whose
   orders are told apart by a marker and not by a region (immunohistochemistry)
   is never sited by anatomy: the site a record of it names is where the tissue
   came from, and "Smooth-muscle actin" is not an order of the muscle.
5. a report is not cut in pieces. An order that holds only PART of a record
   that cannot be split returns the report whole all the same: "CT — Chest" on
   a CT of chest and abdomen, "Sodium" on a "Serum electrolytes" written as one
   sentence. Those links are the other class (`extra`), kept apart from the
   orders that hold all of a record (`cover`) so that they can be counted, or
   left out.
6. what the record does not say is not made up. A study whose name states no
   region is placed by the regions its report states, when an order of the
   list has them; otherwise it is returned by any order of that examination
   (`extra`). A marker stain that does not name its markers is returned by the
   orders of the markers its report names. A record with no order of its own
   (an unnamed "laboratory tests", an assay the list lacks) is returned by the
   last line of a category, "Other test in this category" — of every category
   the FIRST of these names: the category its name is read into; the
   categories its measured values are ordered in; the category the profile
   gives as its test type; the category of the specimen its name states, when
   the list keeps one (urine, stool, a body fluid: `SPECIMEN_HOME`); the
   categories that each hold 5% or more of the records of its test type; any
   category of its section. The specimen's category is stated and the two
   after it are guesses, so a urine or stool test is at ONE last line, not at
   those of eight chemistry categories; where one of the first three names
   places the record, the specimen's category returns it as well.
7. an order may name a group of tests. A list says so in a fourth column,
   `returns`: a regular expression. Such an order returns every record of its
   own section whose name it finds ("RNA testing" a fusion-transcript RT-PCR,
   "Orbital imaging" a CT of the orbits), beside the orders that return the
   record already; a record nothing else returns is then not the last line's.
   A record filed in another section is of the section its name is read into
   (a FISH the profile files with the pathology is a laboratory test).

All of this is worked out once, offline (`build`), for every record name and
every measured analyte of the staged profiles, and frozen as JSON: the
environment only looks names up, and stamps the file's sha1 on every record.
What `build` did with every record is counted beside it (`.audit.json`).

The clinical knowledge the rule module does not hold is in seven small tables
below — `PANELS`, `ALTERNATIVES`, `SAME`, `GENERIC`, `TWINS`, `ALIASES`,
`SPECIMEN_HOME` — and `Linker.check` refuses a key the rule module or the list
does not know.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, NamedTuple

HERE = Path(__file__).resolve().parent

SCHEMA = "hospital_catalog/1"
DEFAULT_PATH = HERE / "hospital_catalog.json"
OTHER = "Other test in this category"        # the last line of every category: what no order of it names
ITEM_SEP = ": "                             # "Laboratory/Hematology: Hemoglobin measurement"


def _clean(text: object) -> str:
    return " ".join(str(text or "").split())


def record_key(l1: str, name: object, modality: object = "", stain: object = "") -> str:
    """What a record is looked up by: its section and its name as written, plus the modality and stain the
    profile gives a picture (the rule module reads them when the name alone does not say)."""
    return "|".join((_clean(l1), _clean(name), _clean(modality), _clean(stain)))


def report_key(key: str, findings: object) -> str:
    """The key of ONE report under a record name: for a study that is placed by what its report states."""
    return f"{key}#{hashlib.sha1(_clean(findings).encode()).hexdigest()[:12]}"


def analyte_key(specimen: object, analyte: object) -> str:
    """What one measured value is looked up by: the specimen of its report when that is not blood ("Urine"), and
    the analyte as written."""
    return f"{_clean(specimen)}|{_clean(analyte)}"


def canon(text: object) -> str:
    """A name as its words: case, punctuation and spacing do not tell two names apart."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def _unique(items) -> list[str]:
    return list(dict.fromkeys(items))


class Catalog:
    """The order list of every category, and the orders each record name and analyte is returned by."""

    merges = True       # a listed name may hold the order syntax's own separators ("Creatine kinase, total")

    def __init__(self, data: dict):
        if data.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} file (schema {data.get('schema')!r}); rebuild it with "
                             "`python hospital_catalog.py`")
        self.data = data
        self.sha = hashlib.sha1(json.dumps([data["pairs"], data.get("records", {}), data.get("analytes", {})],
                                           sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        self.pairs: tuple[str, ...] = tuple(data["pairs"])
        self._tests = {pair: list(tests) for pair, tests in data["pairs"].items()}
        self._index = {pair: {canon(t): t for t in tests} for pair, tests in self._tests.items()}
        self._records: dict[str, dict] = data.get("records", {})
        self._analytes: dict[str, list[str]] = data.get("analytes", {})

    # ---- the list ----------------------------------------------------------------------------------------
    def tests(self, pair: str) -> list[str]:
        """The list shown for a category; one the catalogue has never seen still offers the last line."""
        return self._tests.get(pair) or [OTHER]

    def exact(self, pair: str, typed: str) -> str | None:
        """What the doctor typed, when it is a listed name of the category but for case and punctuation."""
        return (self._index.get(pair) or {canon(OTHER): OTHER}).get(canon(typed))

    def resolve(self, pair: str, typed: str) -> str | None:
        """What the doctor typed -> the order it names on the category's list, or None: the name as listed,
        else the ONE listed name that holds every word typed. Two candidates are no answer."""
        hit = self.exact(pair, typed)
        if hit:
            return hit
        words = set(canon(typed).split())
        if not words:
            return None
        holds = [name for listed, name in (self._index.get(pair) or {}).items() if words <= set(listed.split())]
        return holds[0] if len(holds) == 1 else None

    def rest_of(self, pair: str, test: str) -> None:
        """order_catalog's hook for a study of no stated site: this catalogue places such a study when it is
        built, so nothing is re-routed while an episode runs."""
        return None

    @property
    def example_pairs(self) -> tuple[str, str]:
        """The two categories the workup menu names in its example of an order."""
        def pick(*heads: str) -> str | None:
            return next((p for head in heads for p in self.pairs if p.lower().startswith(head)), None)
        return (pick("laboratory/hematology", "laboratory/") or self.pairs[0],
                pick("imaging/computed tomography", "imaging/") or self.pairs[-1])

    @property
    def example(self) -> str:
        """A well-formed order over those two categories."""
        first, second = self.example_pairs
        return f"{first}{ITEM_SEP}{', '.join(self.tests(first)[:2])}; {second}{ITEM_SEP}{self.tests(second)[0]}"

    # ---- what returns a record ---------------------------------------------------------------------------
    def entry(self, l1: str, name: object, modality: object = "", stain: object = "",
              findings: object = "") -> dict | None:
        """The catalogue's entry for a record: {"cover": the orders that report all of it, "extra": those that
        report part of it, "specific": is it named for one test, "specimen": what its values were measured in}.
        None for a name the catalogue was not built with."""
        key = record_key(l1, name, modality, stain)
        return self._records.get(report_key(key, findings)) or self._records.get(key)

    def orders(self, l1: str, name: object, modality: object = "", stain: object = "",
               findings: object = "") -> list[str] | None:
        """Every order that returns a record of this name when it is served whole; None when the catalogue does
        not know the name."""
        entry = self.entry(l1, name, modality, stain, findings)
        return None if entry is None else _unique([*entry.get("cover", ()), *entry.get("extra", ())])

    def line_orders(self, l1: str, name: object, analyte: object, modality: object = "", stain: object = "",
                    findings: object = "") -> list[str] | None:
        """Every order that returns ONE measured value of a report: the orders that report that analyte; for a
        report named for one test, that test's orders first; for a value no order names, the report's own."""
        entry = self.entry(l1, name, modality, stain, findings)
        if entry is None:
            return None
        own = self._analytes.get(analyte_key(entry.get("specimen", ""), analyte), [])
        cover = list(entry.get("cover", ()))
        if entry.get("specific"):
            return _unique([*cover, *own])
        return list(own) or cover or list(entry.get("extra", ()))


_CACHE: dict[str, Catalog] = {}


def load(path: Path | str = DEFAULT_PATH) -> Catalog:
    key = str(Path(path).resolve())
    if key not in _CACHE:
        if not Path(path).is_file():
            raise FileNotFoundError(f"hospital catalogue {path} not found; build it with `python hospital_catalog.py`")
        _CACHE[key] = Catalog(json.loads(Path(path).read_text(encoding="utf-8")))
    return _CACHE[key]


# --------------------------------------------------------------------------- #
# Building the catalogue: the list as it is read
# --------------------------------------------------------------------------- #

_ROOT = HERE.parents[2] if len(HERE.parents) > 2 else HERE
DEFAULT_RULES = _ROOT / "artifacts" / "hospital_order_catalog_v4_20261123"       # the catalogue's own folder
DEFAULT_LIST = DEFAULT_RULES / "L1_L2_L3_names_only.csv"
DEFAULT_PROFILES = _ROOT / "artifacts" / "extraction_v2_sol_20261121" / "profiles_per_patient.jsonl"
AUDIT_SCHEMA = "hospital_catalog/audit/1"

RECORD_L1 = ("Laboratory", "Imaging", "Pathology", "Physiologic")      # the sections a profile files its tests in
FIELD_L1 = ("Imaging", "Pathology", "Diagnostic procedures")           # orders named "examination — field"
ORDER_ROLES = ("order", "panel", "pathology_add_on")                   # the rule module's roles of what can be ordered
BLOOD = ("Blood", "Whole blood", "Serum", "Plasma", "Arterial blood", "Venous blood", "Capillary blood")
ANY = "*"                                   # of no one specimen: an examination, a Gram stain
LAST_LINE = "last line of a category"
GROUP = "order that names a group"
RETURNS = "returns"                         # the list's fourth column: the records an order that names a group returns
TYPE_SHARE = 0.05                           # a test type is "ordered in" a category that holds this share of its records
DEFAULT_READINGS = HERE / "hospital_readings.csv"       # the record names read by hand (`read_readings`)
READ_AS = ("order", "examination", "category")          # what a name is read as: the columns of that file
BY_HAND = "read by hand"
EXAMINATION = "physical examination"
EXAM_L1 = "Physical Examination"            # sp_consult.PE_VIRTUAL_L1: "Physical Examination/eyes" is that examination

_NO_NAME = re.compile(r"[;\n\r\[\]{}]")                 # what the order syntax cannot carry inside a test name
_NO_CATEGORY = re.compile(r"[/:,;\n\r\[\]{}]")          # ... and inside a category


def _read_list(path: Path | str) -> tuple[dict[str, list[str]], list[str], dict[str, re.Pattern]]:
    """(the list, the names written twice, {an order that names a group: what it finds in a record's name})."""
    pairs: dict[str, list[str]] = {}
    known: dict[str, set[str]] = {}
    dropped: list[str] = []
    groups: dict[str, re.Pattern] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"L1", "L2", "L3"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path}: an order list has the columns L1, L2, L3, not {reader.fieldnames}")
        for n, row in enumerate(reader, 2):
            raw = [str(row.get(k) or "").strip() for k in ("L1", "L2", "L3")]
            l1, l2, name = (_clean(x) for x in raw)
            if not (l1 or l2 or name):
                continue
            if not (l1 and l2 and canon(name)):
                raise ValueError(f"{path}, line {n}: an order needs L1, L2 and L3: {raw!r}")
            for part in raw[:2]:
                if _NO_CATEGORY.search(part):
                    raise ValueError(f"{path}, line {n}: the order syntax cannot carry the category {part!r}")
            if _NO_NAME.search(raw[2]):
                raise ValueError(f"{path}, line {n}: the order syntax cannot carry the test name {raw[2]!r}")
            if canon(name) == canon(OTHER):
                raise ValueError(f"{path}, line {n}: {name!r} is the last line this module gives every category")
            pair = f"{l1}/{l2}"
            if canon(name) in known.setdefault(pair, set()):
                dropped.append(f"{pair}{ITEM_SEP}{name}")
                continue
            known[pair].add(canon(name))
            pairs.setdefault(pair, []).append(name)
            finds = str(row.get(RETURNS) or "").strip()
            if finds:
                try:
                    groups[f"{pair}{ITEM_SEP}{name}"] = re.compile(finds, re.I)
                except re.error as e:
                    raise ValueError(f"{path}, line {n}: what {name!r} returns is not a regular expression ({e}): "
                                     f"{finds!r}") from None
    if not pairs:
        raise ValueError(f"{path}: no orders")
    return {pair: [*names, OTHER] for pair, names in pairs.items()}, dropped, groups


def read_list(path: Path | str) -> dict[str, list[str]]:
    """The order list as the doctor is shown it: {"L1/L2": [names in file order, ..., the last line]}. A name
    written twice in a category (case and punctuation apart) is listed once; a name or category the order syntax
    cannot carry is refused, and so is a fourth column that is no regular expression."""
    return _read_list(path)[0]


class Reading(NamedTuple):
    """One record name read by hand."""
    section: str
    name: str                   # as written in the readings
    what: str                   # one of READ_AS
    value: str


def _name_key(l1: object, name: object) -> tuple[str, str]:
    """What a reading is looked up by: the section, and the name as written but for case and spacing."""
    return _clean(l1), _clean(name).casefold()


def read_readings(source: Path | str | Iterable[dict] | None) -> dict[tuple[str, str], Reading]:
    """The record names read by hand, {(section, name): Reading}: a csv (or its rows) with the columns `section`
    and `record name`, and `order`, `examination`, `category`, of which a row fills ONE —

      order        "L1/L2: name": the listed order this name is another wording of
      examination  the physical examination a finding of this name belongs to ("eyes"; "mouth and throat; eyes"
                   when it is of two)
      category     "L1/L2": the one category whose last line returns a record of this name that no order returns

    Any other column (`basis`: who read it, and how) is carried for the reader of the file. A row that fills two
    of the three, or none, or a name read twice, is refused."""
    if source is None:
        return {}
    if isinstance(source, (str, Path)):
        with Path(source).open(encoding="utf-8-sig", newline="") as f:
            rows = list(enumerate(csv.DictReader(f), 2))
        where = f"{source}, line"
    else:
        rows, where = list(enumerate(source, 1)), "readings, row"
    out: dict[tuple[str, str], Reading] = {}
    for n, row in rows:
        section, name = _clean(row.get("section")), _clean(row.get("record name"))
        said = [(what, _clean(row.get(what))) for what in READ_AS if _clean(row.get(what))]
        if not (section or name or said):
            continue
        if not (section and name):
            raise ValueError(f"{where} {n}: a reading needs a section and a record name: {dict(row)!r}")
        if len(said) != 1:
            raise ValueError(f"{where} {n}: {name!r} is read as one of {', '.join(READ_AS)} — a row fills one of "
                             f"them, not {len(said)}")
        if _name_key(section, name) in out:
            raise ValueError(f"{where} {n}: {name!r} of {section} is read twice")
        out[_name_key(section, name)] = Reading(section, name, *said[0])
    return out


# --------------------------------------------------------------------------- #
# What the rule module is asked, and the clinical tables it does not hold
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Concept:
    """What the rule module reads a name as."""
    key: str                    # "lab.sodium": the module's concept, without the specimen it was measured in
    name: str                   # "Sodium": the module's name for it — the order's name when it is on the list
    l1: str
    l2: str
    role: str = "order"         # order | panel | pathology_add_on | partial_order | result_component | assessment
    parents: tuple = ()         # partial_order: what it may have been; result_component: the orders that report it
    variant: str = ""           # "Urine": a specimen that makes it another order than the one in blood
    specimen: str = ""          # the specimen the name states at all ("Serum", "Urine", "CSF")


# The rule module, as this one uses it (`V4Rules`; the tests stand a table in for it):
#   read(l1, name, modality="", stain="") -> [Concept]     what a record name, or an analyte, is
#   concept(key) -> Concept | None                          a concept by its key, without specimen
#   fixed(key) -> None | "" | "Urine" | "*"                 the specimen a concept is of BY ITS NATURE: None when it
#                                                           is another order in another specimen (Sodium), "" blood
#                                                           (a blood count), a specimen (Urinalysis), "*" none
#   specimen(text) -> str                                   the one specimen a text names, else ""
#   regions(text, pathology=False) -> [region]              the anatomy a text names, the narrower region only
#   inside: {region: {the regions it lies inside}}

PANELS: dict[str, tuple[str, ...]] = {
    # the panels of the list, as a laboratory runs them: panel -> what it reports
    "lab.cbc_no_diff": ("lab.wbc", "lab.hemoglobin", "lab.hematocrit", "lab.platelet"),
    "lab.cbc_diff": ("lab.cbc_no_diff", "lab.differential"),
    "lab.electrolyte_panel": ("lab.sodium", "lab.potassium", "lab.chloride", "lab.bicarbonate"),
    "lab.bmp": ("lab.electrolyte_panel", "lab.bun", "lab.creatinine", "lab.glucose", "lab.calcium_total"),
    "lab.cmp": ("lab.bmp", "lab.albumin", "lab.protein_total", "lab.alp", "lab.alt", "lab.ast", "lab.bilirubin_total"),
    "lab.hepatic_panel": ("lab.albumin", "lab.protein_total", "lab.alp", "lab.alt", "lab.ast", "lab.bilirubin_total",
                          "lab.bilirubin_direct"),
    "lab.lipid_panel": ("lab.cholesterol_total", "lab.hdl", "lab.ldl", "lab.triglycerides"),
    "lab.immunoglob_panel": ("lab.igg", "lab.iga", "lab.igm"),
    "lab.cd4_cd8": ("lab.cd4",),
    "lab.ena": ("lab.anti_sm", "lab.anti_ssa", "lab.anti_ssb"),
    "lab.urinalysis": ("lab.urine_dipstick", "lab.urine_microscopy"),
    # what a group of tests the list has no order for ("renal function tests") is usually made of: no order returns
    # all of such a record but a panel that holds all of this
    "lab.coag_panel": ("lab.pt", "lab.aptt"),
    "lab.renal_panel": ("lab.creatinine", "lab.bun"),
    "lab.thyroid_panel": ("lab.tsh", "lab.free_t4", "lab.free_t3"),
    "lab.thyroid_hormones": ("lab.free_t4", "lab.free_t3", "lab.total_t4", "lab.total_t3"),
    "lab.transaminases": ("lab.alt", "lab.ast"),
    "lab.liver_enzymes": ("lab.alt", "lab.ast", "lab.alp", "lab.ggt"),
    "lab.inflammation_panel": ("lab.crp", "lab.esr"),
    "lab.cardiac_enzyme_panel": ("lab.troponin", "lab.ck_mb", "lab.ck_total"),
    "lab.iron_panel": ("lab.iron", "lab.ferritin", "lab.tibc", "lab.transferrin"),
    "lab.autoantibody_panel": ("lab.ana", "lab.ena"),
    "lab.complement_panel": ("lab.c3", "lab.c4", "lab.ch50"),
    "lab.antiphospholipid_panel": ("lab.anticardiolipin", "lab.anti_b2gp", "lab.lupus_anticoagulant"),
    "lab.hepatitis_panel": ("lab.hbsag", "lab.anti_hbc", "lab.hcv_ab"),
    "lab.csf_analysis": ("lab.body_fluid_count", "lab.csf_protein", "lab.csf_glucose"),
    "lab.pleural_analysis": ("lab.body_fluid_count", "lab.ldh", "lab.protein_total", "lab.glucose", "lab.albumin"),
    "lab.ascitic_analysis": ("lab.body_fluid_count", "lab.ldh", "lab.protein_total", "lab.glucose", "lab.albumin"),
    "lab.stool_exam": ("lab.stool_ova_parasites", "lab.fobt"),
    "exam.pft": ("exam.spirometry", "exam.lung_volumes", "exam.dlco"),
}

ALTERNATIVES: dict[str, tuple[str, ...]] = {
    # an under-specified name the rule module gives no candidates for -> what it may have been: concepts, or listed
    # orders named outright ("L1/L2: name") where the module has no concept until it reads one
    "exam.ecg": ("exam.ecg_12lead",),
    "exam.echo": ("exam.tte", "exam.tee"),
    "exam.audiometry": ("exam.pure_tone", "exam.speech_audio"),
    "exam.visual_field": ("exam.visual_field_static", "exam.visual_field_kinetic"),
    "exam.cardiac_cath": ("exam.right_heart_cath",
                          "Imaging/Fluoroscopy: Fluoroscopic examination — Cardiac catheterization"),
    "exam.gi_endo": ("exam.upper_endo", "exam.colonoscopy"),
    "exam.lower_endo": ("exam.colonoscopy", "exam.sigmoidoscopy"),
    "lab.blood_gas": ("lab.abg", "lab.vbg"),
    "lab.vitamin_d": ("lab.vitamin_d_25oh", "lab.vitamin_d_1_25"),
    "lab.cholesterol": ("lab.cholesterol_total", "lab.hdl", "lab.ldl"),
    "lab.coombs_unspecified": ("lab.dat", "lab.iat"),
    "lab.t3_unspecified": ("lab.free_t3", "lab.total_t3"),
    "lab.thyroxine_unspecified": ("lab.free_t4", "lab.total_t4"),
    "lab.protein_electrophoresis": ("lab.spep", "lab.upep"),
    "lab.gfr": ("lab.creatinine", "lab.creatinine_clearance", "lab.cystatin_c"),
    "lab.culture_unspecified": ("lab.bacterial_culture",),
    "lab.sputum_afb": ("lab.afb_smear", "lab.mycobacterial_culture", "lab.tb_naat"),
    "pathology.marrow_unspecified": ("Pathology/Hematopathology: Bone marrow aspirate examination",
                                     "Pathology/Hematopathology: Bone marrow core / trephine histopathology"),
    "pathology.if.unspecified": ("Pathology/Immunofluorescence: Direct tissue immunofluorescence",),
}

SAME: tuple[tuple, ...] = (
    # one test under two concepts: a bare key in any specimen, (key, specimen) in that one
    ("lab.bun", "lab.urea"),                                    # one analyte, reported in two units
    ("lab.ptt", "lab.aptt"),
    ("lab.csf_protein", ("lab.protein_total", "CSF")),
    ("lab.csf_glucose", ("lab.glucose", "CSF")),
    ("lab.urine_protein", ("lab.protein_total", "Urine")),
)

GENERIC: dict[str, tuple[str, ...]] = {
    # an order that does not say which kind -> the kinds: it returns a record of each kind, and a record that does
    # not say is returned by each of them; one kind does not return another
    "lab.renin": ("lab.renin_activity", "lab.renin_concentration"),
    "lab.pth": ("lab.pth_intact",),
    "lab.testosterone": ("lab.total_testosterone",),
    "lab.hcg": ("lab.beta_hcg",),
    "lab.fobt": ("lab.fit",),
}

TWINS: tuple[tuple[str, str, str], ...] = (
    # two names of one test that differ by more than "testing" and "virus": (category, name, name). A list that
    # carries both lists one order twice; a list that carries one returns by it a record read as the other
    ("Laboratory/Mycology", "Cryptococcal antigen", "Cryptococcus antigen testing"),
    ("Laboratory/Mycology", "Aspergillus galactomannan antigen", "Aspergillus antigen testing"),
    ("Laboratory/Virology", "Hepatitis B e antigen", "Hepatitis B virus e antigen antigen testing"),
)

ALIASES: dict[str, str] = {
    # an analyte of a BLOOD report the rule module does not read, by its words -> the concept
    "leukocytes": "lab.wbc", "leukocyte count": "lab.wbc", "total leukocyte count": "lab.wbc",
    "wbc count": "lab.wbc", "white cell count": "lab.wbc",
    "red blood cells": "lab.rbc_count", "erythrocytes": "lab.rbc_count", "thrombocytes": "lab.platelet",
    "na": "lab.sodium", "k": "lab.potassium", "cl": "lab.chloride", "hco3": "lab.bicarbonate",
    "sugar": "lab.glucose",
    "ph": "lab.blood_gas", "po2": "lab.blood_gas", "pco2": "lab.blood_gas", "base excess": "lab.blood_gas",
    "pao2": "lab.abg", "paco2": "lab.abg", "sao2": "lab.abg",
}

SPECIMEN_HOME: dict[str, str] = {
    # the specimen a laboratory record's name states, as the rule module names it -> the category a list keeps for
    # the tests of that specimen: where a record of it that no order returns is looked for
    "Urine": "Laboratory/Urine studies",
    "Stool": "Laboratory/Stool studies",
    "CSF": "Laboratory/CSF and other body fluids",
    "Pleural fluid": "Laboratory/CSF and other body fluids",
    "Ascitic / peritoneal fluid": "Laboratory/CSF and other body fluids",
    "Pericardial fluid": "Laboratory/CSF and other body fluids",
    "Synovial fluid": "Laboratory/CSF and other body fluids",
}

FAMILY_ALIAS = {  # an examination under another head -> the head its orders are listed under
    "vascular duplex ultrasound": "doppler ultrasound",
    "biopsy associated examination": "histopathologic examination",
    "gross specimen examination": "histopathologic examination",
}
FAMILY_WIDER = {  # an examination -> the one whose order without a field returns it as well
    "ct guided biopsy": "imaging guided biopsy", "ultrasound guided biopsy": "imaging guided biopsy",
    "ct guided aspiration": "imaging guided aspiration", "ultrasound guided aspiration": "imaging guided aspiration",
}

_NOISE = frozenset({"testing", "test", "virus", "complex"})
_BLOOD_WORDS = frozenset(canon(s) for s in BLOOD) | {""}
_OPEN_ASSAY = re.compile(r"^(?P<agent>.+?) (?P<kind>testing|serology) — .*unspecified$")
_SEROLOGY = re.compile(r"antibod|antigen|\big[gma]\b|agglutinat|serolog", re.I)


def alike(name: object) -> str:
    """A listed name as the words that tell it from another test: "Hepatitis C virus antibody testing" and
    "Hepatitis C antibody" are one."""
    words = [w for w in canon(name).split() if w not in _NOISE]
    return " ".join(words) or canon(name)


def _blood(specimen: object) -> bool:
    """Is this the specimen an order is of when it names none — blood, or nothing said?"""
    return canon(specimen) in _BLOOD_WORDS


def _plain(text: str) -> str:
    """A field without its bracketed remark: "Liver (multiphasic liver protocol)" -> "Liver"."""
    return _clean(re.sub(r"\([^)]*\)", " ", text)) or _clean(text)


def _squeeze(text: str) -> str:
    """A field the anatomy does not read, as one word: "S-100" -> "s100", "Soft tissue (specified region)" ->
    "softtissue"."""
    return canon(_plain(text)).replace(" ", "")


def _runs(text: object, longest: int = 5) -> set[str]:
    """Every run of up to `longest` words of a text, run together: what a squeezed field is looked for in, so that
    "S-100" is found as "s100" and "CD30" is not "CD3"."""
    words = canon(text).split()
    return {"".join(words[i:i + n]) for i in range(len(words)) for n in range(1, longest + 1) if i + n <= len(words)}


def _family(head: str) -> str:
    return FAMILY_ALIAS.get(canon(head), canon(head))


def _pair_of(label: str) -> str:
    return label.split(ITEM_SEP, 1)[0]


class _Field(NamedTuple):
    """One listed order of an examination."""
    label: str
    regions: frozenset | None       # None: the examination ordered without a field — any study of it
    phrase: str                     # a field the anatomy does not read, squeezed ("cd30"); "" when regions read it
    place: int                      # where it stands on the list


@dataclass
class _Found:
    """How ONE concept a record name is read as is linked."""
    own: list[str]                  # the listed orders that are this test
    maybe: list[str]                # what an under-specified name may have been; the orders that report a component
    panels: list[str]               # the panels that hold it
    extra: list[str]                # the orders that return part of it
    same: tuple = ()                # a study: the orders of its own field
    wider: tuple = ()               # ... of a field that contains it
    loose: tuple = ()               # ... of the examination without a field
    open: bool = False              # the name leaves the field open
    placed: bool = False            # ... and the report states it
    any: bool = False               # ... and nothing does: any order of the examination
    cover: tuple = ()
    rule: str = ""


@dataclass
class Link:
    """The orders that return a record."""
    cover: list[str]                # those that report all of it, the record's own order first
    extra: list[str]                # those that report part of it
    specific: bool = False          # a laboratory record named for one listed test
    specimen: str = ""              # what a laboratory record's values were measured in, when not blood
    rule: str = ""                  # what linked it first (the audit counts records by this)
    home: str = ""                  # the category its name is read into, when the list has it
    open: bool = False              # a study whose name leaves the field open
    by_report: bool = False         # ... and whose report states it
    concepts: tuple = ()


class Linker:
    """Which orders of the list return a record (`link`) and one measured value (`analyte`)."""

    def __init__(self, pairs: dict[str, list[str]], rules, panels=None, alternatives=None, same=None, generic=None,
                 twins=None, aliases=None):
        self.pairs, self.rules = pairs, rules
        self.panels = PANELS if panels is None else panels
        self.alternatives = ALTERNATIVES if alternatives is None else alternatives
        self.same = SAME if same is None else same
        self.generic = GENERIC if generic is None else generic
        self.twins = TWINS if twins is None else twins
        self.aliases = ALIASES if aliases is None else aliases
        self._listed: set[str] = set()
        self._names: dict[str, dict[str, list[str]]] = {}                  # category -> {words: [listed names]}
        self._elsewhere: dict[tuple[str, str], list[str]] = {}             # (L1, words) -> [orders]
        self._family: dict[str, list[_Field]] = {}                         # examination -> its orders
        self._by_marker: set[str] = set()                                  # the examinations no anatomy sites
        heads: dict[str, list[tuple]] = {}                                 # examination -> (order, field, place)
        place = 0
        for pair, names in pairs.items():
            l1 = pair.split("/", 1)[0]
            for name in names:
                if name == OTHER:
                    continue
                place += 1
                label = f"{pair}{ITEM_SEP}{name}"
                self._listed.add(label)
                self._names.setdefault(pair, {}).setdefault(alike(name), []).append(name)
                self._elsewhere.setdefault((l1, alike(name)), []).append(label)
                if l1 in FIELD_L1:
                    head, dash, tail = name.partition(" — ")
                    field = tail if dash and "unspecified" not in canon(tail) else None
                    heads.setdefault(_family(head), []).append((label, field, place))
        for family, listed in heads.items():
            sites = {label: self._regions(field, not label.startswith("Imaging/"))
                     for label, field, _ in listed if field is not None}
            if sum(1 for regions in sites.values() if not regions) > len(sites) / 2:
                # most of its orders name a marker, a protocol: the anatomy the name of one happens to hold
                # ("Smooth-muscle actin") sites nothing, and neither does the site a record of it names
                self._by_marker.add(family)
                sites = dict.fromkeys(sites, ())
            self._family[family] = [
                _Field(label, None, "", at) if field is None else
                _Field(label, frozenset(sites[label]), "" if sites[label] else _squeeze(field), at)
                for label, field, at in listed]
        self._twin: dict[tuple[str, str], list[str]] = {}
        for pair, a, b in self.twins:
            spelled = {canon(n): n for n in pairs.get(pair, ())}
            for one, other in ((a, b), (b, a)):
                if canon(other) in spelled:                 # `one` need not be listed for a record to be read as it
                    self._twin.setdefault((pair, canon(one)), []).append(spelled[canon(other)])
        self._kinds: dict[str, list[str]] = {}                             # a kind -> the orders that do not say which
        for wide, kinds in self.generic.items():
            for kind in kinds:
                self._kinds.setdefault(kind, []).append(wide)
        self._known: dict[str, Concept] = {}
        self._holding: dict[str, list[str]] | None = None
        self._above: dict[str, frozenset] = {}
        self._memo: dict[tuple[str, str], list[str]] = {}

    # ---- concepts, and the specimen each is of -----------------------------------------------------------
    def _concept(self, key: str) -> Concept | None:
        return self._known.get(key) or self.rules.concept(key)

    def node(self, c: Concept) -> tuple[str, str]:
        """A reading as (concept, specimen): the specimen is the concept's own when it has one by its nature,
        else the one that makes it another order ("Urine"), "" for blood."""
        self._known.setdefault(c.key, Concept(c.key, c.name, c.l1, c.l2, c.role, tuple(c.parents)))
        own = self.rules.fixed(c.key)
        if own is not None:
            return c.key, own
        return c.key, "" if _blood(c.variant) else c.variant

    def _in(self, key: str, specimen: str, loose: bool = False) -> str | None:
        """The specimen concept `key` is of beside something of `specimen`; a concept that is of one specimen by
        its nature keeps its own. None: the two cannot be the same sample. `loose` is for what an under-specified
        name may have been — a name that states no specimen excludes none."""
        own = self.rules.fixed(key)
        if own is None:
            return "" if specimen == ANY else specimen
        if ANY in (own, specimen) or own == specimen or (loose and specimen == ""):
            return own
        return None

    def _of(self, c: Concept) -> str:
        """The specimen a reading states, in so many words or by what the concept is."""
        own = self.rules.fixed(c.key)
        return c.variant or c.specimen or (own if own not in (None, ANY) else "")

    def _same(self, node: tuple[str, str]) -> list[tuple[str, str]]:
        """`node` and the other concepts that are the same test, itself first."""
        key, specimen = node
        out = [node]
        for group in self.same:
            members = [(m, None) if isinstance(m, str) else tuple(m) for m in group]
            if not any(k == key and s in (None, specimen) for k, s in members):
                continue
            for k, s in members:
                at = s if s is not None else self._in(k, specimen)
                if at is not None:
                    out.append((k, at))
        return _unique(out)

    # ---- the orders that ARE a test ------------------------------------------------------------------------
    def _named(self, pair: str, name: str) -> list[str]:
        """The orders of one category a name is: itself, the same words but for "testing" and "virus", its twin
        — and, a nucleic acid being RNA or DNA, the order that does not say which beside the one that does."""
        index = self._names.get(pair)
        if not index:
            return []
        words = alike(name)
        names = sorted(index.get(words, ()), key=lambda n: canon(n) != canon(name))
        for n in _unique([*names, name]):
            names += self._twin.get((pair, canon(n)), ())
        if "nucleic acid" in words:
            for kind in ("rna", "dna"):
                names += index.get(words.replace("nucleic acid", kind), ())
        else:
            for kind in ("rna", "dna"):
                if kind in words.split():
                    names += index.get(" ".join("nucleic acid" if w == kind else w for w in words.split()), ())
        return [f"{pair}{ITEM_SEP}{n}" for n in _unique(names)]

    def _spelled(self, c: Concept, specimen: str) -> list[str]:
        """The names an order of `c` in `specimen` goes by: the list restates the specimen of some ("Arterial
        blood-gas analysis — Arterial blood"), and in another specimen than blood it is never the bare name."""
        names = [c.name] if self.rules.fixed(c.key) is not None or specimen == "" else []
        if specimen == "":
            names += [f"{c.name} — {s}" for s in BLOOD]
        elif specimen != ANY:
            names.append(f"{c.name} — {specimen}")
        return names

    def order_of(self, node: tuple[str, str]) -> list[str]:
        """The listed orders that ARE `node`, under either name of the same test."""
        out: list[str] = []
        for key, specimen in self._same(node):
            c = self._concept(key)
            if c is None:
                continue
            names = self._spelled(c, specimen)
            hits = [x for name in names for x in self._named(f"{c.l1}/{c.l2}", name)]
            if not hits:                                # the list files it under another category of the section
                hits = [x for name in names for x in self._elsewhere.get((c.l1, alike(name)), ())]
            out += hits
        return _unique(out)

    def _own(self, node: tuple[str, str]) -> list[str]:
        """... and the order that does not say which kind, for a record of one kind."""
        key, specimen = node
        out = list(self.order_of(node))
        for wide in self._kinds.get(key, ()):
            at = self._in(wide, specimen)
            if at is not None:
                out += self.order_of((wide, at))
        return _unique(out)

    # ---- the orders that report all of it ------------------------------------------------------------------
    def _may_be(self, node: tuple[str, str]) -> tuple[list[tuple[str, str]], list[str]]:
        """What an under-specified name may have been — and, for a result component, the orders that report it:
        (concepts, listed orders named outright)."""
        key, specimen = node
        c = self._concept(key)
        keys: list[str] = list(c.parents) if c is not None else []
        named: list[str] = []
        for target in self.alternatives.get(key, ()):
            (named if ITEM_SEP in target else keys).append(target)
        keys += self.generic.get(key, ())
        if c is not None and not keys and not named and c.l1 == "Laboratory" and c.role == "partial_order":
            named = self._by_agent(c, specimen)
        others = [(k, at) for k in _unique(keys)
                  if k != key and (at := self._in(k, specimen, loose=True)) is not None]
        return others, [label for label in named if label in self._listed]

    def _by_agent(self, c: Concept, specimen: str) -> list[str]:
        """"HIV testing — assay unspecified": every listed assay of that agent in the concept's own category;
        "... serology" keeps to antibodies and antigens."""
        m, pair = _OPEN_ASSAY.match(c.name), f"{c.l1}/{c.l2}"
        if not m or pair not in self.pairs:
            return []
        agent, out = alike(m["agent"]).split(), []
        for name in self.pairs[pair]:
            base, dash, tail = name.partition(" — ")
            if name == OTHER or "unspecified" in canon(tail):
                continue
            if (canon(tail) != canon(specimen)) if specimen not in ("", ANY) else bool(dash):
                continue
            words = alike(base).split()
            if words[:len(agent)] != agent or len(words) == len(agent):
                continue
            if m["kind"] == "serology" and not _SEROLOGY.search(name):
                continue
            out.append(f"{pair}{ITEM_SEP}{name}")
        return out

    def _held(self) -> dict[str, list[str]]:
        """Component -> the panels that hold it. A panel that holds something under-specified ("a differential")
        holds each thing that may be."""
        if self._holding is None:
            index: dict[str, list[str]] = {}
            for panel, parts in self.panels.items():
                for part in parts:
                    kinds = [part, *self.generic.get(part, ()),
                             *(t for t in self.alternatives.get(part, ()) if ITEM_SEP not in t)]
                    c = self._concept(part)
                    if c is not None and c.role == "partial_order":
                        kinds += c.parents
                    for kind in kinds:
                        if kind != panel and panel not in index.setdefault(kind, []):
                            index[kind].append(panel)
            self._holding = index
        return self._holding

    def _holders(self, node: tuple[str, str]) -> list[tuple[str, str]]:
        out = []
        for key, specimen in self._same(node):
            for panel in self._held().get(key, ()):
                at = self._in(panel, specimen)
                if panel != node[0] and at is not None:
                    out.append((panel, at))
        return _unique(out)

    def _leaves(self, node: tuple[str, str], _seen: set | None = None) -> frozenset:
        """The single tests a panel comes down to (one of two concepts of the same test stands for both)."""
        seen = set() if _seen is None else _seen
        if node in seen:
            return frozenset()
        seen.add(node)
        key, specimen = node
        if key not in self.panels:
            return frozenset({min(self._same(node))})
        out: set = set()
        for part in self.panels[key]:
            at = self._in(part, specimen)
            if at is not None:
                out |= self._leaves((part, at), seen)
        return frozenset(out)

    def _wider(self, node: tuple[str, str]) -> list[str]:
        """The orders of every other panel that holds each test this one comes down to, the smallest first."""
        key, specimen = node
        if key not in self.panels:
            return []
        need, found = self._leaves(node), []
        for place, panel in enumerate(self.panels):
            at = self._in(panel, specimen)
            if panel == key or at is None or not need:
                continue
            have = self._leaves((panel, at))
            if need <= have:
                found.append((len(have), place, (panel, at)))
        return _unique(label for _, _, other in sorted(found) for label in self.order_of(other))

    def reports(self, node: tuple[str, str], _seen: set | None = None) -> list[str]:
        """Every listed order that returns ALL of what `node` is: the test itself, each order an under-specified
        name may have been, every panel that holds it — the nearest first."""
        top = _seen is None
        if top and node in self._memo:
            return self._memo[node]
        seen = set() if top else _seen
        if node in seen:
            return []
        seen.add(node)
        out = list(self._own(node))
        others, named = self._may_be(node)
        for other in others:
            out += self.reports(other, seen)
        out += named
        for panel in self._holders(node):
            out += self.reports(panel, seen)
        out = _unique([*out, *self._wider(node)])
        if top and self._concept(node[0]) is not None:
            self._memo[node] = out
        return out

    def parts(self, node: tuple[str, str], _seen: set | None = None) -> list[tuple[str, str]]:
        """What `node` is made of, all the way down: the components of a panel and, for an under-specified name,
        those of everything it may have been."""
        seen = set() if _seen is None else _seen
        if node in seen:
            return []
        seen.add(node)
        key, specimen = node
        out: list[tuple[str, str]] = []
        for part in self.panels.get(key, ()):
            at = self._in(part, specimen)
            if at is not None:
                out += [(part, at), *self.parts((part, at), seen)]
        c = self._concept(key)
        if (c is not None and c.role == "partial_order") or key in self.alternatives or key in self.generic:
            for other in self._may_be(node)[0]:
                out += self.parts(other, seen)
        return _unique(out)

    # ---- studies: the field of an order ----------------------------------------------------------------------
    def _regions(self, field: str, pathology: bool) -> list[str]:
        """The regions a listed field names, read part by part: "Orbits / Brain" is both, though the rule module
        names only the narrower of two regions it finds in one text."""
        found: list[str] = []
        for part in _plain(field).split(" / "):
            found += self.rules.regions(part, pathology=pathology)
        return _unique(found)

    def _up(self, region: str) -> frozenset:
        if region not in self._above:
            self._above[region] = frozenset()                       # a loop in the table ends here
            out: set = set()
            for up in self.rules.inside.get(region, ()):
                out |= {up} | self._up(up)
            self._above[region] = frozenset(out)
        return self._above[region]

    def _within(self, a: str, b: str) -> bool:
        return a == b or b == "whole_body" or b in self._up(a)

    def _contains(self, field: frozenset, regions: frozenset) -> bool:
        """Does an order's field hold all of a study? A whole-body order holds any."""
        return "whole_body" in field or (bool(regions) and all(any(self._within(r, f) for f in field)
                                                               for r in regions))

    def _overlaps(self, field: frozenset, regions: frozenset) -> bool:
        return any(self._within(r, f) or self._within(f, r) for r in regions for f in field)

    def _study(self, c: Concept, name: str, findings: str) -> tuple | None:
        """A study among the listed orders of its own examination: (those of its own field, those whose field
        contains it, those that hold part of it, the examination ordered without a field, does the name leave
        the field open, does the report state it, does nothing). None: no order of that examination is listed
        by field."""
        family = _family(c.name.partition(" — ")[0])
        orders = self._family.get(family) if c.l1 in FIELD_L1 else None
        if not orders:
            return None
        loose = [f.label for f in (*orders, *self._family.get(FAMILY_WIDER.get(family, ""), ())) if f.regions is None]
        sited = [f for f in orders if f.regions is not None]
        pathology = c.l1 != "Imaging"

        def anatomy(text: str, listed: bool = False) -> frozenset:
            if family in self._by_marker:
                return frozenset()
            return frozenset(self._regions(text, pathology) if listed else
                             self.rules.regions(text, pathology=pathology))

        _, dash, tail = c.name.partition(" — ")
        same: list[_Field] = []
        wider: list[_Field] = []
        part: list[_Field] = []
        open_ = placed = False
        if dash and "unspecified" not in canon(tail):                           # the name states its field
            regions = anatomy(tail, listed=True)
            said = set() if regions else {_squeeze(tail)}
            same = [f for f in sited if (f.regions == regions if regions else f.phrase in said)]
        else:                                                                   # ... or the record's own words do
            regions = anatomy(name)
            said = _runs(name)
            wider = [f for f in sited if f.phrase and f.phrase in said]
            open_ = not regions and not wider
            if open_ and findings:                                              # ... or its report
                regions = anatomy(findings)
                told = _runs(findings)
                part = [f for f in sited if f.phrase and f.phrase in told]
                placed = bool(regions or part)
        for f in sited:
            if not f.regions or f in same:
                continue
            if self._contains(f.regions, regions):
                wider.append(f)
            elif self._overlaps(f.regions, regions):
                part.append(f)
        wider.sort(key=lambda f: (f.regions != regions, len(f.regions or ()), f.place))
        placed = placed and bool(wider or part)                 # a report that names no listed field places nothing
        nothing = open_ and not placed
        if nothing:                                                             # any order of the examination
            part = [f for f in sited if f not in wider]
        part.sort(key=lambda f: f.place)
        return ([f.label for f in same], [f.label for f in wider], [f.label for f in part], loose,
                open_, placed, nothing)

    # ---- a record, a value ---------------------------------------------------------------------------------
    def _one(self, c: Concept, name: str, findings: str) -> _Found:
        node = self.node(c)
        others, named = self._may_be(node)
        found = _Found(
            own=self._own(node),
            maybe=_unique([x for other in others for x in self.reports(other)] + named),
            panels=_unique([x for panel in self._holders(node) for x in self.reports(panel)] + self._wider(node)),
            extra=[x for part in self.parts(node) for x in self.reports(part)])
        study = self._study(c, name, findings)
        if study is not None:
            found.same, found.wider, part, found.loose, found.open, found.placed, found.any = study
            found.extra += part
        found.cover = tuple(_unique([*found.own, *found.same, *found.wider, *found.maybe, *found.panels,
                                     *found.loose]))
        found.extra = [x for x in _unique(found.extra) if x not in found.cover]
        # no field stated anywhere, and no order of the examination without one: a whole-body order holds it all the same
        nowhere = found.any and not found.maybe and not found.loose
        found.rule = ("report" if found.placed else
                      "same test" if found.own or found.same else
                      "any of the examination" if nowhere and (found.wider or found.extra) else
                      "field" if found.wider else
                      ("component" if c.role == "result_component" else "candidate") if found.maybe else
                      "panel" if found.panels else
                      "generic order" if found.loose else
                      ("any of the examination" if found.any else "part") if found.extra else "")
        return found

    def _clash(self, c: Concept, name: str) -> bool:
        """Is the field of a reading another than the one the record's name states — neither holds the other and
        they share nothing? (An order that tells its studies apart by a marker has no field to clash.)"""
        head, dash, tail = c.name.partition(" — ")
        if c.l1 not in FIELD_L1 or not dash or "unspecified" in canon(tail) or _family(head) in self._by_marker:
            return False
        pathology = c.l1 != "Imaging"
        own = frozenset(self._regions(tail, pathology))
        said = frozenset(self.rules.regions(name, pathology=pathology))
        return bool(own and said) and not (self._contains(own, said) or self._contains(said, own)
                                           or self._overlaps(own, said))

    def _read(self, l1: str, name: str, modality: str, stain: str) -> tuple:
        """The rule module's readings of a record, but those of another field than its name states: the modality
        or stain of a picture suggested them (a Papanicolaou stain reads as cervical cytology, on a pancreatic
        aspirate). The name is then read alone."""
        read = self.rules.read(l1, name, modality, stain)
        concepts = [c for c in read if not self._clash(c, name)]
        if read and not concepts and (modality or stain):
            concepts = [c for c in self.rules.read(l1, name) if not self._clash(c, name)]
        return tuple(concepts)

    def link(self, l1: str, name: object, modality: object = "", stain: object = "", findings: object = "") -> Link:
        """The orders that return a record of this section and name (and, for one picture of it, the modality
        and stain the profile gives the picture). `findings` is read only where the name leaves a study's field
        open."""
        name, modality, stain, findings = (_clean(x) for x in (name, modality, stain, findings))
        concepts = self._read(l1, name, modality, stain)
        specimen = self._specimen(l1, name, concepts)
        if not concepts:
            return Link([], [], specimen=specimen)
        found = [self._one(c, name, findings) for c in concepts]
        home = next((pair for c in concepts if (pair := f"{c.l1}/{c.l2}") in self.pairs), "")
        first = found[0]
        if len(found) == 1:
            cover, extra, rule = list(first.cover), first.extra, first.rule
            specific = l1 == "Laboratory" and bool(first.own) and concepts[0].role in ORDER_ROLES
        else:                                   # a name of several tests: whole only from an order of them all
            cover = [x for x in first.cover if all(x in other.cover for other in found[1:])]
            extra = [x for x in _unique(y for f in found for y in (*f.cover, *f.extra)) if x not in cover]
            rule = ("report" if any(f.placed for f in found) else "panel" if cover else "part" if extra else "")
            specific = False
        return Link(cover, extra, specific, specimen, rule, home, any(f.open for f in found),
                    any(f.placed for f in found), concepts)

    def _specimen(self, l1: str, name: str, concepts: tuple) -> str:
        """What the values of a laboratory record were measured in, when the record says and it is not blood."""
        if l1 != "Laboratory":
            return ""
        if concepts:
            said = _unique(s for c in concepts if not _blood(s := self._of(c)))
            return said[0] if len(said) == 1 else ""
        own = self.rules.specimen(name)
        return "" if _blood(own) else own

    def analyte(self, specimen: object, analyte: object) -> list[str]:
        """The listed orders that return ONE measured value: the analyte read in the specimen of its report, so a
        sodium of a urine collection is "Sodium — Urine" and never the blood order. A value that names its own
        specimen is read as it stands."""
        specimen, analyte = _clean(specimen), _clean(analyte)
        if self.rules.specimen(analyte) or _blood(specimen):
            concepts = list(self.rules.read("Laboratory", analyte))
            if not concepts and _blood(specimen):
                c = self._concept(self.aliases.get(canon(unicodedata.normalize("NFKC", analyte)), ""))
                concepts = [c] if c is not None else []
        else:
            concepts = [c for c in self.rules.read("Laboratory", f"{specimen} {analyte}")
                        if canon(self._of(c)) == canon(specimen)]
        if not concepts:
            return []
        each = [self.reports(self.node(c)) for c in concepts]
        return [x for x in each[0] if all(x in other for other in each[1:])]

    # ---- the tables against the rule module and the list ----------------------------------------------------
    def check(self) -> None:
        """Refuse a table that names a concept the rule module does not know, or an order the list does not carry."""
        bad: list[str] = []

        def known(key: str, where: str) -> None:
            if self.rules.concept(key) is None:
                bad.append(f"{where}: the rule module has no concept {key}")

        for panel, parts in self.panels.items():
            known(panel, "PANELS")
            for part in parts:
                known(part, f"PANELS[{panel}]")
        for key, targets in self.alternatives.items():
            known(key, "ALTERNATIVES")
            for target in targets:
                if ITEM_SEP not in target:
                    known(target, f"ALTERNATIVES[{key}]")
                elif target not in self._listed:
                    bad.append(f"ALTERNATIVES[{key}]: not on the list: {target}")
        for group in self.same:
            for member in group:
                known(member if isinstance(member, str) else member[0], "SAME")
        for wide, kinds in self.generic.items():
            known(wide, "GENERIC")
            for kind in kinds:
                known(kind, f"GENERIC[{wide}]")
        for words, key in self.aliases.items():
            known(key, f"ALIASES[{words}]")
        if bad:
            raise ValueError("hospital_catalog: the tables name what the rule module or the list does not know:\n  "
                             + "\n  ".join(bad))

    def alike_names(self) -> list[list[str]]:
        """The listed names that are read as one order: for the audit."""
        out, seen = [], set()
        for pair, index in self._names.items():
            for names in index.values():
                group = _unique([*names, *(t for n in names for t in self._twin.get((pair, canon(n)), ()))])
                if len(group) > 1 and (pair, frozenset(group)) not in seen:
                    seen.add((pair, frozenset(group)))
                    out.append([f"{pair}{ITEM_SEP}{n}" for n in group])
        return out

    def explain(self, name: str, l1: str | None = None, modality: str = "", stain: str = "",
                findings: str = "") -> str:
        """How a record of this name is read, and the orders that return it — section by section."""
        out: list[str] = []
        for section in ([l1] if l1 else RECORD_L1):
            link = self.link(section, name, modality, stain, findings)
            if not link.concepts and not l1:
                continue
            out.append(f"{section} | {name}")
            if not link.concepts:
                out.append("  not read by the rule module: returned by the last line of a category")
            for c in link.concepts:
                more = "; ".join(x for x in (c.key, c.variant and f"in {c.variant}",
                                             c.parents and "from " + ", ".join(c.parents)) if x)
                out.append(f"  read as: {c.name} [{c.role}]  ({more})")
            out.append("  returned whole by: " + ("; ".join(link.cover) or "-"))
            out.append("  returned in part by: " + ("; ".join(link.extra) or "-"))
            out.append(f"  linked by: {link.rule or LAST_LINE}"
                       + (f"; values read in {link.specimen}" if link.specimen else ""))
        return "\n".join(out) if out else f"{name}: not read by the rule module in any section"


# --------------------------------------------------------------------------- #
# The catalogue's own rule module, read as it stands
# --------------------------------------------------------------------------- #

class _NoTerminology:
    """The catalogue's terminology service answers nothing here: reading a name needs none of its code look-ups."""

    def find(self, names, lab=False):
        return []

    def source_exact(self, raw, lab=False):
        return None

    def reference(self, *a, **k):
        return []

    def loinc_examples(self, key):
        return []

    def get(self, *a):
        return None


# the module's anatomy table says which region to NAME when two are found in one text; what lies INSIDE what is
# that table but for these pairs
_NOT_INSIDE = (("biliary", "bladder"), ("urinary_tract", "kidneys"), ("urinary_tract", "bladder"),
               ("lower_limb_vessels", "lower_leg"), ("lower_limb_vessels", "femur"), ("upper_limb_vessels", "forearm"),
               ("lumbosacral_spine", "lumbar_spine"), ("lumbosacral_spine", "sacrum"), ("sacroiliac", "sacrum"),
               ("orbit", "eye"), ("vertebral_arteries", "spine"), ("paranasal_sinuses", "brain"))
_ALSO_INSIDE = (("kidneys", "urinary_tract"), ("bladder", "urinary_tract"), ("bladder", "pelvis"),
                ("lung", "chest"), ("pleura", "chest"), ("eye", "orbit"),
                ("lumbar_spine", "lumbosacral_spine"), ("sacrum", "lumbosacral_spine"), ("sacrum", "spine"),
                ("sacrum", "pelvis"), ("mandible", "face"), ("maxilla", "face"), ("paranasal_sinuses", "face"))
_PRIMERS = (("Pathology", "Bone marrow examination"), ("Pathology", "Immunofluorescence"))
_SKELETAL_MUSCLE = re.compile(r"\bskeletal[\s-]+muscle", re.I)


class V4Rules:
    """`build_catalog` and `source_rules` of the hospital order catalogue, imported from its folder as they stand.
    Nothing of that folder is run but the registration of its own specifications, and nothing is written there:
    no bytecode, no output, and its terminology files are not opened."""

    def __init__(self, folder: Path | str | None = None):
        self.folder = Path(DEFAULT_RULES if folder is None else folder).resolve()
        if not (self.folder / "build_catalog.py").is_file():
            raise FileNotFoundError(f"the hospital order catalogue's rule module is not in {self.folder}")
        was, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        sys.path.insert(0, str(self.folder))
        try:
            import build_catalog as B
            import source_rules as R
        finally:
            sys.path.remove(str(self.folder))
            sys.dont_write_bytecode = was
        if Path(B.__file__).resolve().parent != self.folder:
            raise RuntimeError(f"another build_catalog is already imported ({B.__file__}), not {self.folder}'s")
        if not isinstance(B.TERM, _NoTerminology):
            B.TERM = _NoTerminology()
            for spec in B.LAB_BY_KEY.values():
                B.lab_register(spec)
            for spec in B.EXAMS:
                B.register("exam." + spec["key"], spec["name"], spec["L1"], spec["L2"], spec["role"],
                           spec["required"], [])
        self._B, self._R = B, R
        self._reads: dict[tuple, list[Concept]] = {}
        self._concepts: dict[str, Concept] = {}
        self._fixed: dict[str, str | None] = {}
        self.inside: dict[str, set[str]] = {k: set(v) for k, v in R.ANCESTORS.items()}
        for region, other in _NOT_INSIDE:
            self.inside.get(region, set()).discard(other)
        for region, other in _ALSO_INSIDE:
            self.inside.setdefault(region, set()).add(other)
        for l1, name in _PRIMERS:           # the module registers a study's concept when it first reads a name of it
            self.read(l1, name)

    def read(self, l1: str, name: object, modality: object = "", stain: object = "") -> list[Concept]:
        key = (l1, _clean(name), _clean(modality), _clean(stain))
        if key not in self._reads:
            B = self._B
            row = dict(name_id="NEW." + hashlib.sha1("|".join(key).encode()).hexdigest()[:16], raw_test_name=key[1],
                       L1=l1, modality=key[2], explicit_hints={"stain": key[3]} if key[3] else {}, legacy_L2="",
                       legacy_L3="", n_mentions=1, n_cases=1)
            out = []
            for a in B.map_name(row)["actions"]:
                reg = B.REGISTRY[a["L3_id"]]
                ckey, cname, variant = reg["concept_key"], reg["L3_name"], ""
                fixed = str(reg["fixed_parameters"].get("specimen") or "")
                if (fixed and ckey.startswith("lab.") and ckey.endswith("." + B.slug(fixed))
                        and cname.endswith(" — " + fixed)):
                    ckey, cname, variant = ckey[:-len(B.slug(fixed)) - 1], cname[:-len(" — " + fixed)], fixed
                base = Concept(ckey, cname, reg["L1"], reg["L2"], reg["action_role"],
                               tuple(reg["parent_concept_keys"]))
                self._concepts.setdefault(ckey, base)
                out.append(Concept(*(getattr(base, f) for f in ("key", "name", "l1", "l2", "role", "parents")),
                                   variant, str(a["parameters"].get("specimen") or "")))
            self._reads[key] = out
        return list(self._reads[key])

    def concept(self, key: str) -> Concept | None:
        if key not in self._concepts:
            reg = self._B.REGISTRY.get("TMORD." + self._B.digest(key)) if key else None
            if reg is None:
                return None
            self._concepts[key] = Concept(key, reg["L3_name"], reg["L1"], reg["L2"], reg["action_role"],
                                          tuple(reg["parent_concept_keys"]))
        return self._concepts[key]

    def fixed(self, key: str) -> str | None:
        if key not in self._fixed:
            self._fixed[key] = self._fixed_of(key)
        return self._fixed[key]

    def _fixed_of(self, key: str) -> str | None:
        """A laboratory concept is of one specimen by its nature when the module never makes a specimen variant
        of it (a blood count, a urinalysis, a Gram stain) or when its own name states one that is not blood
        (pleural-fluid analysis). The specimen is the one the module reads in the concept's own name."""
        if not key.startswith("lab."):
            return ANY
        c = self.concept(key)
        said = ""
        if c is not None:
            own = [r for r in self.read("Laboratory", c.name) if r.key == key]
            said = (own[0].variant or own[0].specimen if own else "") or self.specimen(c.name)
        if key[4:] in self._B.SPECIMEN_INTRINSIC:
            return ANY if not said else "" if _blood(said) else said
        return said if said and not _blood(said) else None

    def specimen(self, text: object) -> str:
        return str(self._R.parameters({"raw_test_name": _clean(text)}).get("specimen") or "")

    def regions(self, text: object, pathology: bool = False) -> list[str]:
        # "skeletal muscle" is a muscle: the module's imaging table reads the skeleton in it
        return list(self._R.regions(_SKELETAL_MUSCLE.sub("muscle", _clean(text)), pathology))


# --------------------------------------------------------------------------- #
# build: every record name and analyte of the profiles, once
# --------------------------------------------------------------------------- #

def _rows(profiles) -> Iterator[dict]:
    if not isinstance(profiles, (str, Path)):
        yield from profiles
    elif Path(profiles).suffix == ".parquet":
        import pandas as pd
        yield from pd.read_parquet(profiles).to_dict("records")
    else:
        with Path(profiles).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def _sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _entry(link: Link) -> dict:
    entry: dict = {}
    if link.cover:
        entry["cover"] = list(link.cover)
    if link.extra:
        entry["extra"] = list(link.extra)
    if link.specific:
        entry["specific"] = True
    if link.specimen:
        entry["specimen"] = link.specimen
    return entry


def build(list_path: Path | str = DEFAULT_LIST, profiles: Path | str | Iterable[dict] | None = None, rules=None,
          check: bool | None = None, readings: Path | str | Iterable[dict] | None = None) -> tuple[dict, dict]:
    """(the catalogue, its audit) for an order list and the profiles it will be ordered on.

    Every item of the four test sections of every profile gets an entry under its `record_key` (a picture of a study
    has its own: the profile gives it a modality and a stain); a study whose name leaves its field open and whose
    report states it gets one more under the `report_key` of that report; every measured value gets the orders of
    its analyte in the specimen of its report. A record no order returns goes to the last line of the categories
    the module's sixth rule names. The audit counts studies — a study of several pictures once, as its first.

    `readings` are the record names read by hand (`read_readings`: a csv, or its rows): with the catalogue's own
    rule module, the file beside this one when nothing is given; with a stand-in for it, none."""
    import sp_consult as S
    import staged_consult as G                  # they import this module

    if readings is None:
        readings = DEFAULT_READINGS if rules is None and DEFAULT_READINGS.is_file() else ()
    check = rules is None if check is None else check
    rules = V4Rules() if rules is None else rules
    profiles = DEFAULT_PROFILES if profiles is None else profiles
    by_hand = read_readings(readings)
    exams = {at: _unique(canon(part) for part in r.value.split(";") if canon(part))
             for at, r in by_hand.items() if r.what == "examination"}
    for at, parts in exams.items():
        for part in parts:
            if EXAM_L1 != S.PE_VIRTUAL_L1 or part not in S.PE_MENU_MAP:
                raise ValueError(f"readings: {by_hand[at].name!r} of {by_hand[at].section}: {part!r} is no physical "
                                 f"examination the doctor can ask for ({', '.join(S.PE_MENU_MAP)})")
    pairs, dropped, groups = _read_list(list_path)
    linker = Linker(pairs, rules)
    if check:
        linker.check()

    records: dict[str, dict] = {}
    analytes: dict[str, list[str]] = {}
    links: dict[str, Link] = {}                                         # by record key, by report key (None: not placed)
    types: dict[str, collections.Counter] = {}                          # record key -> the profile's test types
    values: dict[str, collections.Counter] = {}                         # record key -> where its values are ordered
    read: dict[str, list[str]] = {}                                     # analyte key -> its orders
    studies: list[tuple] = []           # (L1, record key, the key it is linked at, type, values, ... with an order)
    n_rows = 0
    for row in _rows(profiles):
        n_rows += 1
        flat = G.adapt_row(row, {}, lines=True)
        seen: set = set()
        for section, (l1, _, _) in S.TEST_SECTIONS.items():
            for item in flat.get(section) or ():
                said = (item.get("test_name"), item.get("modality"), item.get("stain"))
                key = record_key(l1, *said)
                if key not in links:
                    links[key] = linker.link(l1, *said)
                    records[key] = _entry(links[key])
                link, at, findings = links[key], key, _clean(item.get("findings"))
                if link.open and findings:
                    there = report_key(key, findings)
                    if there not in links:
                        placed = linker.link(l1, *said, findings)
                        links[there] = placed if placed.by_report else None
                        if placed.by_report:
                            records[there] = _entry(placed)
                    at = there if links[there] is not None else key
                kind = _clean(item.get("test_type"))
                types.setdefault(key, collections.Counter())[kind] += 1        # a picture is of its study's type
                if (section, item.get("study")) in seen:                # another picture of a study already counted
                    continue
                seen.add((section, item.get("study")))
                measured = own = 0
                for line in (item.get("results") or ()) if l1 == "Laboratory" else ():
                    k = analyte_key(link.specimen, line.get("analyte"))
                    if k not in read:
                        read[k] = linker.analyte(link.specimen, line.get("analyte"))
                        if read[k]:
                            analytes[k] = read[k]
                    measured += 1
                    if read[k]:
                        own += 1
                        values.setdefault(key, collections.Counter())[_pair_of(read[k][0])] += 1
                studies.append((l1, key, at, kind, measured, own))

    def first(entry: dict) -> str:
        return next(iter([*entry.get("cover", ()), *entry.get("extra", ())]), "")

    # what was read by hand: a finding of the physical examination is returned by that examination and by no
    # order; another wording of a listed order is that order's own record; a category is where the last line is
    on_list = {f"{pair}{ITEM_SEP}{name}" for pair, names in pairs.items() for name in names if name != OTHER}
    examined: set[str] = set()
    worded: set[str] = set()                                            # ... those no order returned before
    shelved: dict[str, str] = {}                                        # record key -> its category by hand
    met: set[tuple[str, str]] = set()
    applied: dict[tuple[str, str], str] = {}
    for key in list(records):
        l1, name = key.split("|")[:2]
        at = _name_key(l1, name)
        reading = by_hand.get(at)
        if reading is None:
            continue
        met.add(at)
        entry = records[key]
        if reading.what == "examination":
            records[key] = {"cover": [f"{EXAM_L1}/{part}" for part in exams[at]]}
            examined.add(key)
        elif reading.what == "order" and reading.value in on_list:
            if not first(entry):
                worded.add(key)
            entry["cover"] = _unique([reading.value, *entry.get("cover", ())])
            if reading.value in entry.get("extra", ()):
                entry["extra"] = [x for x in entry["extra"] if x != reading.value]
            if l1 == "Laboratory":
                entry["specific"] = True
        elif reading.what == "category" and reading.value in pairs:
            shelved[key] = reading.value
            continue                                                    # used only where no order returns the record
        else:
            continue
        applied[at] = reading.what
    off_list = [f"{r.section} | {r.name} -> {r.value}" for r in by_hand.values()
                if (r.what == "order" and r.value not in on_list) or (r.what == "category" and r.value not in pairs)]

    # an order that names a group returns every record of its section whose name it finds, all of it — a record
    # the profile files in another section is of the section the rule module reads its name into
    by_group: dict[str, list[str]] = {}
    alone: set[str] = set()                                             # ... and those no other order returns
    for key, entry in records.items():
        if key in examined:
            continue
        l1, name = key.split("|")[:2]
        sections = {l1, links[key].home.split("/", 1)[0]} - {""}
        hits = [label for label, finds in groups.items()
                if label.split("/", 1)[0] in sections and finds.search(name) and label not in entry.get("cover", ())]
        if not hits:
            continue
        if not first(entry):
            alone.add(key)
        by_group[key] = hits
        entry["cover"] = [*entry.get("cover", ()), *hits]
        if entry.get("extra"):
            entry["extra"] = [x for x in entry["extra"] if x not in hits]

    # what no order returns: the last line of a category — of every category the first of these names
    by_type: dict[tuple[str, str], collections.Counter] = {}
    by_section: dict[str, collections.Counter] = {}
    for l1, key, at, kind, _, _ in studies:
        if first(records[at]) and at not in examined:                   # an examination is no category of the list
            by_type.setdefault((l1, kind), collections.Counter())[_pair_of(first(records[at]))] += 1
            by_section.setdefault(l1, collections.Counter())[_pair_of(first(records[at]))] += 1
    homes: dict[str, tuple[list[str], str]] = {}
    of_specimen: set[str] = set()                                       # those the category of their specimen returns
    for key, entry in records.items():
        if first(entry) or key not in types:
            continue
        if key in shelved:                                              # read by hand: that category and no other
            homes[key] = [shelved[key]], BY_HAND
            entry["cover"] = [f"{shelved[key]}{ITEM_SEP}{OTHER}"]
            applied[_name_key(*key.split("|")[:2])] = "category"
            continue
        l1 = key.split("|", 1)[0]
        shelf = [pair for pair in [SPECIMEN_HOME.get(links[key].specimen, "")] if pair in pairs]
        mine = [pair for pair in pairs if pair.split("/", 1)[0] == l1]
        listed = {canon(pair.split("/", 1)[1]): pair for pair in mine}
        kinds = [k for k, _ in types[key].most_common() if k]
        named = _unique(listed[canon(k)] for k in kinds if canon(k) in listed)
        typed = _unique(pair for k in kinds if (there := by_type.get((l1, k)))
                        for pair, n in there.most_common() if n >= TYPE_SHARE * sum(there.values()))
        if links[key].home:
            homes[key] = [links[key].home], "the category its name is read into"
        elif values.get(key):
            homes[key] = [pair for pair, _ in values[key].most_common()], "where its measured values are ordered"
        elif named:
            homes[key] = named, "the profile's own test type"
        elif shelf:                                                     # stated, where the next two are guesses
            homes[key] = shelf, "the specimen its name states"
        elif typed:
            homes[key] = typed, "where records of its test type are"
        elif mine:
            busiest = [pair for pair, _ in by_section.get(l1, collections.Counter()).most_common() if pair in mine]
            homes[key] = _unique([*busiest, *mine]), "any category of its section"
        else:
            homes[key] = [next(iter(pairs))], "the first category of the list"
        if shelf:
            of_specimen.add(key)
            homes[key] = _unique([*shelf, *homes[key][0]]), homes[key][1]
        entry["cover"] = [f"{pair}{ITEM_SEP}{OTHER}" for pair in homes[key][0]]

    data = {"schema": SCHEMA, "pairs": pairs, "records": records, "analytes": analytes}

    # the audit: what was done with every record
    rule_of, returned, elsewhere = collections.Counter(), collections.Counter(), collections.Counter()
    last_names, last_how, last_home = collections.Counter(), collections.Counter(), collections.Counter()
    last_many, last_values = collections.Counter(), collections.Counter()
    in_part = last_specimen = 0
    for l1, key, at, _, measured, own in studies:
        entry = records[at]
        if at in examined:
            rule_of[EXAMINATION] += 1
            returned["as a finding of the physical examination"] += 1
        elif at in homes:
            rule_of[LAST_LINE] += 1
            returned["only by the last line of a category"] += 1
            last_names[key.split("|")[1]] += 1
            last_home.update(homes[at][0])
            last_how[homes[at][1]] += 1
            last_many[str(len(homes[at][0]))] += 1
            last_values["no measured value" if not measured else "all with an order of their own" if own == measured
                        else "some" if own else "none"] += 1
            last_specimen += at in of_specimen
        elif at in alone:
            rule_of[GROUP] += 1
            returned["only by an order that names a group"] += 1
        else:
            rule_of[BY_HAND if at in worded else links[at].rule] += 1
            whole = [x for x in entry.get("cover", ()) if x not in by_group.get(at, ())]
            returned["whole by a listed order" if whole else "only in part by a listed order"] += 1
            if first(entry).split("/", 1)[0] != l1:
                elsewhere[f"{l1} -> {first(entry).split('/', 1)[0]}"] += 1
        in_part += bool(entry.get("extra"))
    used = {label for entry in records.values() for label in (*entry.get("cover", ()), *entry.get("extra", ()))}
    used |= {label for orders in analytes.values() for label in orders}
    every = [f"{pair}{ITEM_SEP}{name}" for pair, names in pairs.items() for name in names if name != OTHER]
    audit = {
        "schema": AUDIT_SCHEMA,
        "catalog": Catalog(data).sha,
        "sources": {"list": {"path": str(list_path), "sha256": _sha256(list_path)},
                    "profiles": {"rows": n_rows, **({"path": str(profiles), "sha256": _sha256(profiles)}
                                                    if isinstance(profiles, (str, Path)) else {})},
                    "rules": str(getattr(rules, "folder", type(rules).__name__)),
                    **({"readings": {"path": str(readings), "sha256": _sha256(readings)}}
                       if isinstance(readings, (str, Path)) else {})},
        "readings": {"rows": len(by_hand),
                     "used": {what: sum(1 for said in applied.values() if said == what) for what in READ_AS},
                     "not on the list": off_list,
                     "names no record carries": sum(1 for at in by_hand if at not in met)},
        "list": {"categories": len(pairs), "orders": len(every), "written twice, listed once": dropped,
                 "orders that name a group": {label: finds.pattern for label, finds in groups.items()},
                 "names read as one order": linker.alike_names(),
                 "orders no record is returned by": [label for label in every if label not in used]},
        "records": {"studies": len(studies), "names": len({key for _, key, *_ in studies}),
                    "entries": len(records),                    # ... and the other pictures, the placed reports
                    "placed by their report": sum(1 for k, v in links.items() if "#" in k and v is not None),
                    "by rule": dict(rule_of.most_common()),
                    "returned": {k: returned[k] for k in ("whole by a listed order", "only in part by a listed order",
                                                          "only by an order that names a group",
                                                          "only by the last line of a category",
                                                          "as a finding of the physical examination")},
                    "returned in part by some order": in_part,
                    "returned by an order of another section": dict(elsewhere.most_common()),
                    "without an order": sum(1 for entry in records.values() if not first(entry)),
                    "last line": {"by": dict(last_how.most_common()),
                                  "under the category of their specimen": last_specimen,
                                  "categories per record": dict(sorted(last_many.items(), key=lambda kv: int(kv[0]))),
                                  "measured values": {k: last_values[k] for k in (
                                      "all with an order of their own", "some", "none", "no measured value")},
                                  "categories": dict(last_home.most_common()),
                                  "names": dict(last_names.most_common(60))}},
        "values": {"measured": sum(s[4] for s in studies), "with an order of their own": sum(s[5] for s in studies)},
    }
    return data, audit


def main(argv: list[str] | None = None, rules=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--list", type=Path, default=DEFAULT_LIST, help="the order list (csv: L1, L2, L3)")
    p.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES, help="phase-tree profiles (.jsonl or .parquet)")
    p.add_argument("--rules", type=Path, default=DEFAULT_RULES, help="the folder of the list's rule module")
    p.add_argument("--readings", type=Path, help="the record names read by hand (csv: section, record name, and one "
                                                 f"of {', '.join(READ_AS)}); default: {DEFAULT_READINGS.name} beside "
                                                 "this module")
    p.add_argument("--out", type=Path, default=DEFAULT_PATH)
    p.add_argument("--show", action="store_true", help="print every category's list from the catalogue at --out")
    p.add_argument("--explain", metavar="NAME", help="how a record of this name is read and which orders return it")
    p.add_argument("--l1", choices=RECORD_L1, help="with --explain: the section the record is filed in")
    a = p.parse_args(argv)
    if a.show:
        cat = load(a.out)
        for pair in cat.pairs:
            print(f"\n{pair}  ({len(cat.tests(pair))})")
            for test in cat.tests(pair):
                print(f"  - {test}")
        return
    given = rules is not None
    rules = rules if given else V4Rules(a.rules)
    if a.explain is not None:
        print(Linker(read_list(a.list), rules).explain(a.explain, a.l1))
        return
    readings = a.readings if a.readings is not None else () if given or not DEFAULT_READINGS.is_file() \
        else DEFAULT_READINGS
    data, audit = build(a.list, a.profiles, rules, check=not given, readings=readings)
    a.out.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    a.out.with_suffix(".audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
    _CACHE.pop(str(a.out.resolve()), None)
    r = audit["records"]
    print(f"{a.out}: {audit['list']['categories']} categories, {audit['list']['orders']} orders; "
          f"{r['names']} record names of {r['studies']} records in {audit['sources']['profiles']['rows']} profiles; "
          f"{len(data['analytes'])} analytes; sha {audit['catalog']}")
    print("records by what linked them:", r["by rule"])
    print("records returned:", r["returned"])
    print(f"returned in part by some order: {r['returned in part by some order']}; entries without an order: "
          f"{r['without an order']}; measured values with an order of their own: "
          f"{audit['values']['with an order of their own']} of {audit['values']['measured']}")
    said = audit["readings"]
    print(f"names read by hand: {said['rows']} — used {said['used']}; not on the list {len(said['not on the list'])}; "
          f"names no record carries {said['names no record carries']}")


if __name__ == "__main__":
    main()
