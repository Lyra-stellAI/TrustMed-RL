"""order_catalog — the tests a doctor chooses from inside one L1/L2 test category.

    python order_catalog.py                      # rebuild order_catalog.json from the corpus and the staged profiles
    python order_catalog.py --out other.json --profiles ... --taxonomy ...
    python order_catalog.py --show               # print every category's list, with its codes

sp_consult files every test under an L1/L2 pair (42 on menu v2). The osce_taxonomy
lexicons name one finer level, the L3 concept — "a canonical orderable procedure or
analyte" — which `ontology_map` binds to a LOINC, SNOMED CT or DICOM code, and, for
a picture or a specimen, the anatomical site. This module turns that level into
the closed list the staged environment shows once a category has been named:

    Laboratory/Hematology         Complete blood count, Hemoglobin, Peripheral blood smear, ...
    Imaging/Computed Tomography   CT of chest / lungs, CT of abdomen, High-resolution CT, ...

HOW A TEST GETS ITS NAME (`Catalog.name_test`)

The pair is given — sp_consult's own classification, untouched. Inside it:

1. concept. The lexicon is an ordered rule list and its first match is the
   corpus taxonomy's L3. Nearly half of all test names match several rules,
   and the first is not always the right one: "Immunoglobulin G" meets the
   albumin rule ("globulin") before the immunoglobulin rule, "Hepatitis C
   antibody" meets "Other autoantibodies" before viral hepatitis serology. The
   pair says which reading is meant. A concept is AT HOME in a pair by the
   share of its corpus mentions filed there; among the rules that match, the
   name goes to the first whose concept is at least half as much at home in
   this pair as the best of them. A concept that only narrows another ("CT
   angiography" is always also "CT") is never displaced by the one it narrows.
   The profile's test type is tried only when the name alone matches nothing:
   it is a category word ("Clinical Chemistry"), and read alongside the name
   it pulled more names to a wrong concept than it placed (160 studies of the
   staged set moved, mostly for the worse). A concept is listed under a pair
   from 5 mentions there; one that mostly lives in another pair, from 1% of
   this pair's mentions.
2. site, for an Imaging or Pathology concept that is ordered by site: three
   quarters of its mentions name one, and no single site holds four fifths of
   those (CT, MRI, radiography, ultrasound; not histopathology, two fifths of
   whose mentions name no site). The site is read from the test's name and
   nowhere else: "CT of chest / lungs". A name that states several listed
   sites ("CT of the chest, abdomen, and pelvis": 148 studies of the staged
   set) is on the list once per site (`Catalog.name_tests`), so the study
   answers an order of any of them; the staged environment returns it once.
   A study whose name states no listed site is "CT of other or unspecified
   region". Among those, a name that is its test and nothing more ("CT",
   "Contrast-enhanced CT scan": `Catalog.unsited`) is what the staged
   environment returns - under that same entry - to an order of a site the
   case holds nothing under (`Catalog.rest_of`).
3. nothing matched: "Other test in this category", the last line of every list,
   so no record is unreachable.

A catalogue is built from data once (`build`) and frozen as JSON. The environment
only reads it; its sha1 is stamped on every record.
"""

from __future__ import annotations

import argparse
import collections
import csv
import difflib
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "osce_taxonomy"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lexicons import (ANATOMY, IMAGING_CONCEPT, LAB_CONCEPT, PATHOLOGY_CONCEPT, PHYSIO_CONCEPT,  # noqa: E402
                      normalise)

SCHEMA = "order_catalog/1"
DEFAULT_PATH = HERE / "order_catalog.json"
DEFAULT_TAXONOMY = HERE.parents[2] / "OSCE_Output" / "run15k" / "gpt-5.6-terra" / "taxonomy"
DEFAULT_PROFILES = HERE.parents[2] / "artifacts" / "extraction_v2_sol_20261121" / "profiles_per_patient.jsonl"

RULES = {"Laboratory": LAB_CONCEPT, "Imaging": IMAGING_CONCEPT, "Physiologic": PHYSIO_CONCEPT,
         "Pathology": PATHOLOGY_CONCEPT}
OTHER = "Other test in this category"
REST = {"Imaging": "other or unspecified region", "Pathology": "other or unspecified site"}
UNMAPPED = "Unmapped"       # the corpus taxonomy's word for a name no rule matches; here that is OTHER
MIN_MENTIONS = 5            # a concept, or a site of one, seen less often than this in a pair is not listed
GUEST_SHARE = 0.01          # ... and a concept that mostly lives elsewhere needs this share of the pair's mentions
AT_HOME = 0.5               # a matching concept stands if it is this much at home, relative to the best match
NARROWS = 0.9               # A narrows B when this share of the names A matches are matched by B too
BY_SITE = 0.75              # a concept is ordered by site when this share of its mentions name one ...
ONE_SITE = 0.8              # ... and no single site holds this share of those
MIN_SITE_SHARE = 0.01
_FORBIDDEN = re.compile(r"[,;:\n\[\]]")          # what the order syntax uses to separate things
# words that say how or when a study was done, never of what: a name made of these and of its test's own words
# states no site ("Contrast-enhanced CT scan", "Repeat MRI", "Postmortem histopathology"). A word missing here
# only makes a name count as stating something - the cautious side (`Catalog.unsited`).
_PLAIN = frozenset("""
    a an and of the with without or plus w wo
    contrast enhanced enhancement unenhanced noncontrast non plain native precontrast postcontrast pre post
    intravenous iv gadolinium iodinated dye
    scan scans scanning study studies imaging image images examination examinations exam film films series
    initial baseline first second third repeat repeated follow up followup serial interval subsequent later
    earlier previous prior new staging restaging preoperative postoperative operative intraoperative emergency
    emergent urgent routine screening diagnostic surveillance conventional standard dynamic multiphase
    multiphasic triphasic biphasic delayed phase phases axial coronal sagittal reconstruction reconstructed
    helical spiral thin section sections slice slices dose low high resolution weighted t d flair stir dwi
    sequence sequences histopathology histology histologic histological microscopy microscopic gross
    macroscopic findings analysis report biopsy specimen specimens tissue sample samples""".split())


def sites_of(name: str | None) -> list[str]:
    """Every anatomical site a study's name states, in lexicon order; [] when it states none.

    The report is not consulted. Its first anatomical word is the site of a
    finding, not of the study - "fibromuscular wall" in an excised cyst, "atrium
    of the lateral ventricle" in a brain MRI - and a study filed under a wrong
    site cannot be found (6 of 24 report-derived sites read by eye were wrong)."""
    probe = normalise(name or "")
    return list(dict.fromkeys(label for rx, label in ANATOMY if rx.search(probe)))


def site_of(name: str | None) -> str:
    """The first of them; "" when the name states no site. What the catalogue's mention counts go by."""
    return next(iter(sites_of(name)), "")


def site_words(site: str) -> str:
    return site.replace(" (general)", "").lower()


def listed_name(l1: str, concept: str, site: str | None) -> str:
    """The listed name of a concept, of one site of it ("" = the rest), or of the concept unsplit (None)."""
    if site is None:
        return concept
    return f"{concept} of {site_words(site) if site else REST[l1]}"


def canon(text: str) -> str:
    """A test name as its words: case, punctuation and spacing do not tell two names apart."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def matches(l1: str, name: str | None, test_type: str | None = "") -> list[str]:
    """Every concept whose rule matches the name, in lexicon order; the test type joins only when the name
    alone matches nothing."""
    rules = RULES.get(l1, ())
    for probe in (normalise(name or ""), normalise(f"{name or ''} {test_type or ''}")):
        hits = list(dict.fromkeys(label for rx, label in rules if rx.search(probe)))
        if hits or not test_type:
            return hits
    return []


def choose(hits: list[str], home: dict[str, float], narrows: dict[str, list[str]]) -> str | None:
    """The concept a name goes to, of the concepts whose rules match it (rule 1 of the module docstring).
    `home` holds only the concepts that may be chosen; a hit outside it is passed over."""
    hits = [c for c in hits if c in home]
    if not hits:
        return None
    floor = AT_HOME * max(home[c] for c in hits)
    stands = {c for c in hits if home[c] >= floor}
    for i, c in enumerate(hits):
        if c not in stands and any(wider in stands for wider in hits[i + 1:] if wider in narrows.get(c, ())):
            stands.add(c)
    return next(c for c in hits if c in stands)


class Catalog:
    """{pair: [test, ...]} plus what `name_test` needs to put a record on that list."""

    def __init__(self, data: dict):
        if data.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} file (schema {data.get('schema')!r}); rebuild it with "
                             "`python order_catalog.py`")
        self.data = data
        self.sha = hashlib.sha1(json.dumps([data["pairs"], data["narrows"]], sort_keys=True,
                                           ensure_ascii=False).encode()).hexdigest()[:12]
        self._tests = {pair: [t["test"] for t in entry["tests"]] for pair, entry in data["pairs"].items()}
        self._home = {pair: {c: v["home"] for c, v in entry["concepts"].items()}
                      for pair, entry in data["pairs"].items()}
        self._sites = {pair: {c: v["sites"] for c, v in entry["concepts"].items()}
                       for pair, entry in data["pairs"].items()}
        self._index = {pair: {canon(t): t for t in tests} for pair, tests in self._tests.items()}
        self.codes = {(pair, t["test"]): t for pair, entry in data["pairs"].items() for t in entry["tests"]}

    def tests(self, pair: str) -> list[str]:
        """The list shown for a pair; a pair the catalogue has never seen still offers the catch-all."""
        return self._tests.get(pair) or [OTHER]

    def _concept(self, l1: str, l2: str, name: str | None, test_type: str | None) -> tuple[str | None, list | None]:
        """(the concept a study of this name goes to in pair `l1/l2`, the sites that concept is listed by)."""
        pair = f"{l1}/{l2}"
        concept = choose(matches(l1, name, test_type), self._home.get(pair) or {}, self.data["narrows"].get(l1, {}))
        return concept, (self._sites[pair][concept] if concept else None)

    def name_tests(self, l1: str, l2: str, name: str | None, test_type: str | None = "") -> list[str]:
        """The names on the list of pair `l1/l2` that a study of this name is served under.

        One - except for a test that is ordered by site and a name that states
        several listed sites ("CT of the chest, abdomen, and pelvis"): one per
        site, in lexicon order."""
        concept, sites = self._concept(l1, l2, name, test_type)
        if concept is None:
            return [OTHER]
        if sites is None:
            return [concept]
        stated = [s for s in sites_of(name) if s in sites]
        return [listed_name(l1, concept, s) for s in stated] or [listed_name(l1, concept, "")]

    def name_test(self, l1: str, l2: str, name: str | None, test_type: str | None = "") -> str:
        """The first of them: the one name a study is counted under."""
        return self.name_tests(l1, l2, name, test_type)[0]

    def unsited(self, l1: str, l2: str, name: str | None, test_type: str | None = "") -> bool:
        """Is this a study of a test ordered by site whose name is the test and nothing more?

        "CT", "Contrast-enhanced CT scan", "Repeat MRI": which region was
        examined is in the report, not in the name. Not "Thigh MRI" or
        "Temporal bone CT": a name with a word of its own states something,
        whether or not the lexicon knows that word as a site."""
        concept, sites = self._concept(l1, l2, name, test_type)
        if concept is None or sites is None or sites_of(name):
            return False
        probe = normalise(name or "")
        own = [m.span() for rx, label in RULES[l1] if label == concept for m in rx.finditer(probe)]
        beyond = {m.group(0) for m in re.finditer(r"[a-z]+", probe)
                  if not any(a < m.end() and m.start() < b for a, b in own)}
        return not beyond - _PLAIN

    def rest_of(self, pair: str, test: str) -> str | None:
        """For a listed site of a concept ("CT of chest / lungs"): the entry of the same concept's studies of no
        listed site ("CT of other or unspecified region"). None for any other test."""
        entry = self.codes.get((pair, test))
        if not entry or not entry["site"]:
            return None
        return listed_name(pair.split("/", 1)[0], entry["concept"], "")

    @property
    def example(self) -> str:
        """A well-formed test-level order over the two categories the workup menu uses as its own example."""
        first, second = "Laboratory/Hematology", "Imaging/Computed Tomography"
        return f"{first}: {', '.join(self.tests(first)[:2])}; {second}: {self.tests(second)[0]}"

    def resolve(self, pair: str, typed: str) -> str | None:
        """What the doctor typed -> the test it names on the pair's list, or None.

        The name as listed, whatever its case and punctuation; else the one
        listed name that holds every word typed ("chest CT"); else one close
        spelling. Two candidates are no answer: the doctor is asked again."""
        index = self._index.get(pair) or {canon(OTHER): OTHER}
        key = canon(typed)
        if key in index:
            return index[key]
        words = set(key.split())
        if not words:
            return None
        holds = [name for listed, name in index.items() if words <= set(listed.split())]
        if holds:
            return holds[0] if len(holds) == 1 else None
        near = difflib.get_close_matches(key, list(index), n=2, cutoff=0.88)
        return index[near[0]] if len(near) == 1 else None


_CACHE: dict[str, Catalog] = {}


def load(path: Path | str = DEFAULT_PATH) -> Catalog:
    key = str(Path(path).resolve())
    if key not in _CACHE:
        if not Path(path).is_file():
            raise FileNotFoundError(f"test catalogue {path} not found; build it with `python order_catalog.py`")
        _CACHE[key] = Catalog(json.loads(Path(path).read_text(encoding="utf-8")))
    return _CACHE[key]


# --------------------------------------------------------------------------- #
# Building one
# --------------------------------------------------------------------------- #
# A "form" is one way a test is named in one pair: (l1, pair, matching concepts, site, mentions).

def corpus_forms(taxonomy: Path):
    """The surface forms of the corpus taxonomy, each under the pair sp_consult serves it in."""
    import sp_consult as S
    sections = {l1: section for section, (l1, _, _) in S.TEST_SECTIONS.items()}
    with (taxonomy / "test_items.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            l1 = row["L1_class"]
            if l1 not in RULES:
                continue
            bridge = S.TEST_SECTIONS[sections[l1]][2]
            pair = "/".join(S.served_pair(l1, bridge.get(row["L2_category"]) or bridge["Unmapped"], 2))
            yield l1, pair, matches(l1, row["L4_surface_form"]), row["anatomy_or_specimen"], int(row["n_mentions"])


def staged_forms(profiles: Path):
    """The same, one per study of the staged profiles, as the staged environment files them."""
    import sp_consult as S
    import staged_consult as G
    G.install(order_level="pair")
    try:
        rows = S.load_profiles(profiles)
        tmp = Path(tempfile.mkdtemp())
        cfg = S.Config(profiles=profiles, out=tmp, prompt_version=3, prompt_contract=3, menu_version=2,
                       images_dir=tmp, post_baseline=True)
        for row in rows:
            ep = S.parse_profile(row, cfg)
            seen = set()
            for r, item in zip(ep.records, ep.source_items):
                if r.l1 not in RULES or item["study"] in seen:
                    continue
                seen.add(item["study"])
                yield (r.l1, f"{r.l1}/{r.category}", matches(r.l1, item.get("test_name"), item.get("test_type")),
                       site_of(item.get("test_name")), 1)
    finally:
        G.uninstall()


def build(taxonomy: Path = DEFAULT_TAXONOMY, profiles: Path | None = DEFAULT_PROFILES) -> dict:
    import sp_consult as S
    forms, mentions = [], collections.Counter()
    for source, rows in (("corpus", corpus_forms(taxonomy)), ("staged", staged_forms(profiles) if profiles else ())):
        for form in rows:
            forms.append(form)
            mentions[source] += form[4]

    # where each concept lives, by the lexicon's own first match; and which concepts only narrow another
    first, total = collections.Counter(), collections.Counter()
    matched, both = collections.Counter(), collections.Counter()
    for l1, pair, hits, _, n in forms:
        if hits:
            first[(pair, hits[0])] += n
            total[(l1, hits[0])] += n
        for a in hits:
            matched[(l1, a)] += n
            for b in hits:
                both[(l1, a, b)] += n
    narrows: dict[str, dict[str, list[str]]] = {l1: {} for l1 in RULES}
    for (l1, a, b), n in both.items():
        if a != b and n >= NARROWS * matched[(l1, a)] and matched[(l1, a)] < matched[(l1, b)]:
            narrows[l1].setdefault(a, []).append(b)
    home = collections.defaultdict(dict)
    for (pair, concept), n in first.items():
        if concept != UNMAPPED:
            home[pair][concept] = n / total[(pair.split("/", 1)[0], concept)]

    def assign(listed: dict[str, dict[str, float]]):
        count, sites = collections.Counter(), collections.defaultdict(collections.Counter)
        for l1, pair, hits, site, n in forms:
            concept = choose(hits, listed.get(pair, {}), narrows[l1])
            if concept:
                count[(pair, concept)] += n
                sites[(pair, concept)][site] += n
        return count, sites

    # twice: a concept too rare in a pair to be listed gives its names to the next rule that holds them
    count, _ = assign(home)
    size = collections.Counter()
    for (pair, _), n in count.items():
        size[pair] += n
    listed = {pair: {c: share for c, share in concepts.items()
                     if count[(pair, c)] >= max(MIN_MENTIONS, GUEST_SHARE * size[pair] if share < AT_HOME else 0)}
              for pair, concepts in home.items()}
    count, by_site = assign(listed)

    codes = {}
    with (taxonomy / "concept_ontology.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            codes[(row["L1_class"], row["L3_concept_local"])] = row
    pairs: dict[str, dict] = {}
    for pair in S.test_pairs(2):
        l1 = pair.split("/", 1)[0]
        tests, concepts = [], {}
        for concept in sorted(listed.get(pair, {}), key=lambda c: (-count[(pair, c)], c)):
            n, sites = count[(pair, concept)], by_site[(pair, concept)]
            if not n:
                continue
            code = codes.get((l1, concept), {})
            base = {"concept": concept, "system": code.get("code_system", ""), "code": code.get("code", ""),
                    "standard_name": code.get("normalized_concept_name", "")}
            sited = n - sites.get("", 0)
            top = max((k for s, k in sites.items() if s), default=0)
            keep = [(s, k) for s, k in sites.most_common() if s and k >= max(MIN_MENTIONS, MIN_SITE_SHARE * n)]
            if l1 in REST and sited >= BY_SITE * n and top < ONE_SITE * sited and keep:
                concepts[concept] = {"home": round(listed[pair][concept], 4), "sites": [s for s, _ in keep]}
                tests += [{"test": listed_name(l1, concept, s), **base, "site": s, "n": k} for s, k in keep]
                tests.append({"test": listed_name(l1, concept, ""), **base, "site": "", "n": n - sum(k for _, k in keep)})
            else:
                concepts[concept] = {"home": round(listed[pair][concept], 4), "sites": None}
                tests.append({"test": listed_name(l1, concept, None), **base, "site": None, "n": n})
        tests.append({"test": OTHER, "concept": "", "system": "", "code": "", "standard_name": "", "site": None, "n": 0})
        bad = [t["test"] for t in tests if _FORBIDDEN.search(t["test"])]
        if bad or len({canon(t["test"]) for t in tests}) != len(tests):
            raise ValueError(f"{pair}: test names the order syntax cannot carry, or two alike: {bad}")
        pairs[pair] = {"tests": tests, "concepts": concepts}
    return {"schema": SCHEMA, "sources": {"corpus": str(taxonomy), "staged": str(profiles) if profiles else None},
            "mentions": dict(mentions),
            "rule": {"min_mentions": MIN_MENTIONS, "guest_share": GUEST_SHARE, "at_home": AT_HOME,
                     "narrows": NARROWS, "by_site": BY_SITE, "one_site": ONE_SITE, "min_site_share": MIN_SITE_SHARE},
            "narrows": {l1: {a: sorted(bs) for a, bs in sorted(table.items())} for l1, table in narrows.items()},
            "pairs": pairs}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--taxonomy", type=Path, default=DEFAULT_TAXONOMY,
                   help="corpus taxonomy directory (test_items.csv, concept_ontology.csv)")
    p.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES, help="staged profiles to count as well")
    p.add_argument("--no-profiles", action="store_true", help="build from the corpus taxonomy alone")
    p.add_argument("--out", type=Path, default=DEFAULT_PATH)
    p.add_argument("--show", action="store_true",
                   help="print every category's list, with codes, from the catalogue at --out; build nothing")
    a = p.parse_args()
    if a.show:
        for pair, entry in load(a.out).data["pairs"].items():
            print(f"\n{pair}  ({len(entry['tests'])})")
            for t in entry["tests"]:
                print(f"  - {t['test']}" + (f"   [{t['system']} {t['code']}]" if t["code"] else ""))
        return
    data = build(a.taxonomy, None if a.no_profiles else a.profiles)
    a.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sizes = sorted(len(e["tests"]) for e in data["pairs"].values())
    coded = [t for e in data["pairs"].values() for t in e["tests"] if t["test"] != OTHER]
    print(f"{a.out}: {len(data['pairs'])} pairs, {sum(sizes)} tests listed "
          f"(median {sizes[len(sizes) // 2]}, longest {sizes[-1]}), "
          f"{sum(1 for t in coded if t['code'])} of {len(coded)} carry a code, sha {Catalog(data).sha}")
    print("by code system:", dict(collections.Counter(t["system"] or "none" for t in coded)))


if __name__ == "__main__":
    main()
