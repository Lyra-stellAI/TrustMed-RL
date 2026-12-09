"""Attribute flat, article-level OPD-style records to their indexed patient vignettes."""

import json
import re
import sys
from collections import Counter, defaultdict

from convert_legacy_opd import ARTICLE_SECTIONS, FACT_FIELDS, MEDIA_FIELDS, ROOT, entries, json_pointer, lookup

# Use the same subject/coordination parser as the published phase-tree split.
sys.path.insert(0, str(ROOT / "artifacts/extraction_v2_terra_rl_opd_20261126"))
from split_patients import Singular, Text, numeric_spans


PATIENT = re.compile(r"^\s*Patient\s+(\d+):[ \t]*", re.M | re.I)
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
HEADING = re.compile(r"^[ \t]*(?:\d+(?:\.\d+)*[.)]?[ \t]+)?(?:case report|case presentation|case|patient)"
                     r"[ \t]+(?:no\.?[ \t]*)?([1-9]\d?|[ivx]+)\b"
                     r"(?:[ \t]*[.:]?[ \t]*$|[ \t]*:(?=[ \t]+)|(?=[ \t]+(?:is|was)[ \t]+a[n]?[ \t]+))", re.I | re.M)
END = re.compile(r"^[ \t]*(?:\d+(?:\.\d+)*[.)]?[ \t]+)?(?:discussion|conclusions?|references|"
                 r"acknowledg(?:e)?ments)(?: and conclusions?)?[.: \t]*$", re.I | re.M)
AGE = re.compile(r"\b(\d+(?:\.\d+)?)\s*[- ]?\s*(year|month|week|day)s?[- ]old\b", re.I)
SEX = re.compile(r"\b(man|woman|boy|girl|male|female)\b", re.I)
CONTROL = re.compile(r"\b(?:controls?|unaffected (?:sibling|relative)|normal (?:individual|volunteer)s?)\b", re.I)
GROUP_CAPTION = re.compile(r"\b(?:patients|cases|subjects|probands|families|pedigree|controls?)\b", re.I)
FIGURE = re.compile(r"\b(?:fig(?:ure)?\.?)\s*(\d+)([a-z])?\b", re.I)
WORDS = re.compile(r"[^\W_]+(?:\.\d+)?", re.UNICODE)
NEG = re.compile(r"\b(?:no|not|without|den(?:y|ied|ies)|negative|absent|absence|normal|unremarkable)\b", re.I)
KIN = re.compile(r"\b(?:mother|father|brother|sister|sibling|son|daughter|partner|spouse)\b", re.I)
STOP = set("a an the on at in of to by with and or that which was were is are had has have she he his her "
           "patient patients case cases examination showed shows showing revealed noted reported present "
           "demonstrated observed found test findings consistent results right left".split())
TEXT_FIELDS = ("atomic_fact", "findings", "location", "test_name", "onset", "duration", "severity", "frequency", "timepoint")


def norm(text):
    return " ".join((text or "").split())


def labelled_targets(row, targets):
    """Use the actual assembled vignette, not the number at the end of a RareArena ID."""
    report = row["case_report"]
    headers = list(PATIENT.finditer(report))
    by_text = {norm(t["case_report"]): t for t in targets}
    if len(headers) != len(targets) or len(by_text) != len(targets):
        raise ValueError(f"Cannot uniquely match patient vignettes in {row['pmcid']}")
    ordered = {}
    for k, h in enumerate(headers, 1):
        body = report[h.end():headers[k].start() if k < len(headers) else None]
        if int(h[1]) != k or norm(body) not in by_text:
            raise ValueError(f"Unmatched Patient {k} in {row['pmcid']}")
        ordered[k] = by_text.pop(norm(body))
    return ordered


def records(row):
    for name, items in row["OSCE_Examination"]["Patient_Actor"].items():
        yield from entries(items, ("OSCE_Examination", "Patient_Actor", name))
    for section, items in row["Physical_Examination_Findings"].items():
        yield from entries(items, ("Physical_Examination_Findings", section))
    for section in (*ARTICLE_SECTIONS, "Post_Baseline_Findings"):
        yield from entries(row[section], (section,))


def tokens(text):
    return tuple(WORDS.findall(text.casefold()))


def shingles(text, length=6):
    words = tokens(text)
    return set(zip(*(words[i:] for i in range(length))))


def age_sex(target):
    try:
        ages = {(float(v), str(u).lower().rstrip("s")) for v, u in json.loads(target.get("age") or "[]")}
    except (TypeError, ValueError):
        ages = set()
    return ages, target.get("gender")


def age_owners(text, targets):
    ages = {(float(a), u.lower()) for a, u in AGE.findall(text)}
    sexes = {"F" if s.lower() in {"woman", "girl", "female"} else "M" for s in SEX.findall(text)}
    if len(ages) != 1 or len(sexes) > 1 or KIN.search(text):
        return set()
    owners = {k for k, (a, s) in targets.items() if ages & a and (not sexes or s in sexes)}
    return owners if len(owners) == 1 else set()


def demographics(target):
    ages, sex = age_sex(target)
    parts = []
    if len(ages) == 1:
        value, unit = next(iter(ages))
        parts.append(f"{value:g}-{unit}-old")
    if sex in {"F", "M"}:
        parts.append("female" if sex == "F" else "male")
    return " ".join(parts)


class Owners:
    def __init__(self, targets, article, images):
        self.targets = targets
        self.ages = {k: age_sex(t) for k, t in targets.items()}
        self.text = Text(lambda value: numeric_spans(value, 99), len(targets))
        self.singular = Singular(len(targets), None)
        self.captions = {f["image_id"]: f.get("caption") or "" for f in images}
        self.sentences = {}
        self.vignette_figures = defaultdict(set)
        for k, t in targets.items():
            body = t["case_report"] + "\n" + (t.get("test_results") or "")
            self.sentences[k] = [(tokens(s), bool(NEG.search(s)), bool(KIN.search(s)))
                                 for s in re.split(r"(?<=[.!?])\s+|[;\n]+", body)]
            for m in FIGURE.finditer(body):
                self.vignette_figures["FIG" + m[1]].add(k)
                if m[2]:
                    self.vignette_figures["FIG" + m[1] + m[2].upper()].add(k)
        self.published, self.figure_owners = self.article_sections(article)

    def article_sections(self, article):
        """Join publication headings to indexed patients with distinctive text or a unique age."""
        headers = list(HEADING.finditer(article))
        if headers:
            end = END.search(article, headers[0].end())
            if end:
                article = article[:end.start()]
                headers = [h for h in headers if h.start() < end.start()]
        sections = {}
        for i, h in enumerate(headers):
            subject = h[1].upper()
            if not subject.isdecimal() and subject not in ROMAN:
                continue
            n = int(subject) if subject.isdecimal() else ROMAN.index(subject) + 1
            if n in sections:
                return {}, {}
            sections[n] = END.split(article[h.end():headers[i+1].start() if i+1 < len(headers) else None], maxsplit=1)[0]
        patient_text = {k: shingles(t["case_report"]) for k, t in self.targets.items()}
        choices = defaultdict(set)
        figure_sections = defaultdict(set)
        for n, body in sections.items():
            exact = shingles(body)
            scores = sorted(((len(exact & wanted), k) for k, wanted in patient_text.items()), reverse=True)
            best, k = scores[0]
            textual = {k} if best >= 3 and best >= 3 * max(1, scores[1][0]) else set()
            age = age_owners(body[:260], self.ages)
            if textual and age and textual != age:
                continue
            if textual or age:
                choices[n].update(textual or age)
            for match in FIGURE.finditer(body):
                base = "FIG" + match[1]
                figure_sections[base].add(n)
                if match[2]:
                    figure_sections[base + match[2].upper()].add(n)
        # Some vignettes explicitly reproduce the publication's original patient number.
        for k, t in self.targets.items():
            h = re.match(r"\s*(?:case|patient)\s+(\d+)\b(?![- ](?:year|month))", t["case_report"], re.I)
            if h:
                choices[int(h[1])].add(k)
        mapping = {n: next(iter(s)) for n, s in choices.items() if len(s) == 1}
        tally = Counter(mapping.values())
        mapping = {n: k for n, k in mapping.items() if tally[k] == 1}
        figs = {f: mapping[next(iter(ns))] for f, ns in figure_sections.items() if len(ns) == 1 and ns <= mapping.keys()}
        return mapping, figs

    def clinical_text(self, value):
        """Match a distinctive finding inside a single source-patient sentence, preserving negation and numbers."""
        phrase = tokens(value)
        terms = set(phrase)
        content = terms - STOP
        numbers = {t for t in terms if t[0].isdigit()}
        if len(content) < 2:
            return set()
        long_finding = len(content) >= 4 or bool(numbers and len(content) >= 3)
        negative, relative = bool(NEG.search(value)), bool(KIN.search(value))
        matches = set()
        for k, sentences in self.sentences.items():
            for words, neg_sentence, kin_sentence in sentences:
                if negative != neg_sentence or relative != kin_sentence:
                    continue
                # Side, numbers, and normal/negative terms are all required.
                required = content | (terms & {"right", "left"})
                if required.issubset(words) and (long_finding or any(
                        words[i:i + len(phrase)] == phrase for i in range(len(words) - len(phrase) + 1))):
                    matches.add(k)
                    break
        return matches if len(matches) == 1 else set()

    def split_text(self, raw, ids, mapping):
        """Reject inseparable comparisons instead of placing different results in a shared record."""
        result = {}
        for n in ids:
            if n not in mapping:
                continue
            item = dict(raw)
            for field in TEXT_FIELDS:
                text = raw.get(field) or ""
                if not self.text.owners(text):
                    continue
                if len(ids) == 1:
                    # Keep the source wording for single-subject records.
                    continue
                tally = Counter()
                kept = self.text.for_patient(text, n, tally)
                if tally["unsplit"] or re.search(r"\brespectively\b", kept or "", re.I):
                    return {}
                if not kept and field in {"atomic_fact", "findings"}:
                    break
                item[field] = kept or ""
            else:
                result[mapping[n]] = item
        return result

    def resolve(self, raw):
        finding = raw.get("atomic_fact") or raw.get("findings") or ""
        text = " ".join(raw.get(k) or "" for k in TEXT_FIELDS)
        ids = self.text.owners(text)
        cleaned = finding
        for start, end, _ in reversed(numeric_spans(finding, 99)):
            cleaned = cleaned[:start] + " " + cleaned[end:]
        clinical = self.clinical_text(cleaned)
        age = age_owners(text, self.ages)
        if not age and not ids and not KIN.search(text) and not AGE.search(text):
            subject = re.search(r"(?:^(?:the |a |an )?|\bin the )(male|female|boy|girl|man|woman)\b", finding, re.I)
            sexes = {v[1] for v in self.ages.values()}
            if subject and sexes == {"M", "F"} and len(set(s.lower() for s in SEX.findall(text))) == 1:
                sex = "F" if subject[1].lower() in {"female", "girl", "woman"} else "M"
                candidates = {k for k, (_, s) in self.ages.items() if s == sex}
                if len(candidates) == 1:
                    age = candidates
        if age and clinical and age != clinical:
            return {}, "conflicting patient-specific text and demographics"
        corroborated = clinical or age
        illustrated = bool(raw.get("image_id") or raw.get("panel_id"))
        if illustrated:
            caption = self.captions.get(raw.get("image_id"), "")
            cap = self.text.owners(caption)
            panel = (raw.get("panel_id") or "").upper()
            base = re.sub(r"[A-Z]+$", "", panel)
            fig_owner = self.figure_owners.get(panel) or self.figure_owners.get(base)
            source_owners = self.vignette_figures.get(panel) or self.vignette_figures.get(base, set())
            cap_age = age_owners(caption, self.ages)
            owners = {fig_owner} if fig_owner else set()
            if len(source_owners) == 1:
                owners.update(source_owners)
            owners.update(cap_age)
            if len(owners) > 1:
                return {}, "conflicting figure and patient sources"
            fig_owner = next(iter(owners), None)
            if CONTROL.search(text):
                return {}, "comparison with control or relative in illustrated finding"
            # Figure captions refer to the publication's numbering, which may differ from the assembled vignettes.
            if ids and ids <= self.published.keys():
                chosen = self.split_text(raw, ids, self.published)
                if (chosen and (not cap or ids <= cap) and (not corroborated or corroborated <= chosen.keys())
                        and (not fig_owner or fig_owner in chosen)):
                    return chosen, "verified publication patient label"
            if not ids and len(cap) == 1 and cap <= self.published.keys() and not CONTROL.search(caption):
                owner = self.published[next(iter(cap))]
                if (not corroborated or owner in corroborated) and (not fig_owner or owner == fig_owner):
                    return {owner: raw}, "verified figure caption patient"
            if not ids and fig_owner and not CONTROL.search(caption) and (not cap or cap <= self.published.keys()
                    and {self.published[n] for n in cap} == {fig_owner}) and (not corroborated or fig_owner in corroborated):
                return {fig_owner: raw}, "figure cited in one verified patient section"
            if len(corroborated) == 1 and not (CONTROL.search(caption) or ids or cap or fig_owner):
                # The finding is corroborated, but the panel itself has no secure owner.
                result = {k: v for k, v in raw.items() if k not in MEDIA_FIELDS}
                return {next(iter(corroborated)): result}, "vignette corroborates finding only"
            return {}, "unverified or conflicting ownership of illustrated finding"
        if ids:
            if not ids <= self.targets.keys() or corroborated and not corroborated <= ids:
                return {}, "patient label conflicts with selected vignettes"
            label_sets = [self.text.owners(raw.get(f) or "") for f in ("location", "test_name", "findings")]
            if any(a and b and a.isdisjoint(b) for a in label_sets for b in label_sets):
                return {}, "conflicting patient labels within a record"
            chosen = self.split_text(raw, ids, {k: k for k in ids})
            if chosen and set(chosen) != ids:
                return chosen, "partly separable patient comparison"
            return chosen, "assembled patient label" if chosen else "inseparable patient comparison"
        if corroborated:
            return {next(iter(corroborated)): raw}, "patient-specific source text or demographics"
        shared = re.search(r"\b(?:both patients|all (?:the )?patients)\b", text, re.I)
        if shared and (not shared[0].lower().startswith("both") or len(self.targets) == 2) and not re.search(
                r"\b(?:respectively|one of|one patient|one case|except|whereas|the other)\b", text, re.I):
            return {k: {**raw, **{f: self.singular(raw[f]) for f in TEXT_FIELDS if f in raw}}
                    for k in self.targets}, "explicit shared observation"
        return {}, "no unique patient evidence"

def empty_patient(row, target):
    actor = {k: [] for k in FACT_FIELDS}
    return {**row, "case_report": target["case_report"], "diagnosis": target["diagnosis"], "orpha_name": target["Orpha_name"],
            "OSCE_Examination": {"Objective_for_Doctor": "", "Encounter_Context": {}, "Patient_Actor": actor},
            "Physical_Examination_Findings": {}, **{k: [] for k in (*ARTICLE_SECTIONS, "Post_Baseline_Findings")}}


def restrict_patient_media(row, views, source_maps, review, resolver, figures, by_panel):
    """Keep an image or crop with an individual patient only when its ownership is supported."""
    catalog = {fig["image_id"]: fig for fig in figures}
    uses = defaultdict(set)
    bindings = []
    for n, view in views.items():
        for path, item in records(view):
            panel, image = item.get("panel_id"), item.get("image_id")
            if not (panel or image):
                continue
            candidates = by_panel.get(panel, set())
            if not image and len(candidates) == 1:
                image = next(iter(candidates))
            fig = catalog.get(image)
            unit = (image, panel if fig and fig["segmented"] else None)
            uses[unit].add(n)
            bindings.append((n, path, item, panel, fig, unit))
    original = {json_pointer(path): value for path, value in records(row)}
    reviewed = {r["source_pointer"]: r for r in review}
    for n, path, item, panel, fig, unit in bindings:
        reason = None
        if not fig or fig["segmented"] and panel not in {u["panel_id"] for u in fig["units"]}:
            reason = "referenced image or crop unavailable"
        elif len(uses[unit]) > 1:
            reason = "same image or crop used for multiple patients"
        elif not fig["segmented"]:
            caption = resolver.captions.get(fig["image_id"], "")
            labels = resolver.text.owners(caption)
            named_patient = len(labels) == 1 and resolver.published.get(next(iter(labels))) == n
            if len(labels) > 1 or GROUP_CAPTION.search(caption) or CONTROL.search(caption) or KIN.search(caption):
                reason = "whole image also depicts or refers to other subjects"
            elif panel and re.search(r"[A-Z]$", panel, re.I) and not (named_patient or age_owners(caption, resolver.ages) == {n}):
                reason = "individual panel unavailable and whole image ownership unconfirmed"
        if reason:
            # Each view may still reference the original dict. Replace the copy and retain the original in review.
            lookup(views[n], path[:-1])[path[-1]] = {k: v for k, v in item.items() if k not in MEDIA_FIELDS}
            link = source_maps[n][json_pointer(path)]
            link["withheld_media"] = reason
            pointer = link["source_pointer"]
            if pointer not in reviewed:
                reviewed[pointer] = {"source_pointer": pointer, "reason": "patient finding retained with image sent to review",
                                     "record": original[pointer]}
                review.append(reviewed[pointer])
            reviewed[pointer].setdefault("withheld_media", {})[f"{row['pmcid']}_P{n}"] = reason


def split_row(row, targets, article, figures=(), by_panel=None):
    ordered = labelled_targets(row, targets)
    resolver = Owners(ordered, article, row["images"])
    views = {k: empty_patient(row, t) for k, t in ordered.items()}
    source_maps = {k: {} for k in ordered}
    review = []
    for path, raw in records(row):
        source = json_pointer(path)
        chosen, method = resolver.resolve(raw)
        is_fact = path[0] == "OSCE_Examination"
        is_dem = is_fact and path[2] == "Demographics"
        if is_dem:
            # A merged demographics field frequently contains several ages without individual labels.
            # Use the indexed source's age/sex instead of copying another patient's demographics.
            supplemented = set()
            for k in ordered:
                existing = chosen.get(k, {}).get("atomic_fact", "")
                ages = {(float(n), u.lower()) for n, u in AGE.findall(existing)}
                sexes = {"F" if s.lower() in {"woman", "girl", "female"} else "M" for s in SEX.findall(existing)}
                known_ages, known_sex = resolver.ages[k]
                if existing and not (known_ages and ages and not ages <= known_ages
                                     or known_sex and sexes and sexes != {known_sex}):
                    continue
                chosen.pop(k, None)
                text = demographics(ordered[k])
                if text:
                    chosen[k] = {"fact_id": raw["fact_id"], "atomic_fact": text}
                    supplemented.add(k)
            if supplemented or len(chosen) != len(ordered):
                review.append({"source_pointer": source, "reason": "merged demographics retained for review", "record": raw})
        if not chosen or method in {"vignette corroborates finding only", "partly separable patient comparison"}:
            if not is_dem:
                review.append({"source_pointer": source, "reason": method, "record": raw})
        for k, item in chosen.items():
            view = views[k]
            if is_fact:
                field = path[2]
                dest = view["OSCE_Examination"]["Patient_Actor"][field]
                local = ("OSCE_Examination", "Patient_Actor", field, len(dest))
                item = {**item, "fact_id": f"{FACT_FIELDS[field][1]}-{len(dest)+1:02d}"}
            elif path[0] == "Physical_Examination_Findings":
                dest = view[path[0]].setdefault(path[1], [])
                local = (path[0], path[1], len(dest))
            else:
                dest = view[path[0]]
                local = (path[0], len(dest))
            dest.append(item)
            info = {"source_pointer": source, "attribution": method}
            if is_fact:
                info["legacy_fact_id"] = raw["fact_id"]
            if is_dem and item["atomic_fact"] == demographics(ordered[k]):
                info.update(attribution="indexed patient demographics", source_case_id=ordered[k]["case_id"])
            source_maps[k][json_pointer(local)] = info
    restrict_patient_media(row, views, source_maps, review, resolver, figures, by_panel or {})
    return ordered, views, source_maps, review
