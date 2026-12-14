"""Patient-level availability of chart events in diagnostic workups."""
from __future__ import annotations

import re
import json
import hashlib
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import chain
from pathlib import Path
from types import SimpleNamespace


ACTION = "reassess"
EMPTY = "No report available at this time."
NEXT = "The patient is being reassessed."
END = "There are no further documented updates in this diagnostic workup."
RULE = ("Orders return findings available at the current encounter. "
        "The chart can report an intervention or a change in the patient's condition after an order. "
        "Before an order or a specialist interpretation, record your leading diagnosis in "
        "<differential>...</differential>. "
        "To review the next documented change in the patient's course, use "
        "<action>reassess: your leading diagnosis or uncertain</action>. "
        "Each test category or examination returns one encounter and specimen group at a time, newest first. "
        "You may order again to review an earlier available group or to obtain a new result after a chart update. "
        "You may conclude at any encounter.")
VERSION = "patient-timeline/2"
SOURCE_SHA = hashlib.sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest()
_DIFFERENTIAL = re.compile(r"<differential>\s*([^<>]+?)\s*</differential>", re.I)
_POST_DX = re.compile(r"\b(?:autopsy|post[ -]?mortem|after (?:death|the final diagnosis|definitive treatment)|"
                      r"postdiagnos(?:is|tic))\b", re.I)
_POST = re.compile(r"\b(?:after|following|post[- ]?(?:op\w*|treat\w*|procedur\w*|biopsy|resection)|"
                   r"intra[- ]?operat\w*|on treatment|repeat|follow[- ]?up)\b", re.I)
_RELATION = r"before|prior to|pre[- ]?(?=operative|treatment|biopsy)|after|following|post[- ]?(?=operative|treatment|biopsy)|during"
_DIRECTION = re.compile(rf"\b({_RELATION})\s*([^,;()]*?)(?=\b(?:{_RELATION})|[,;()]|$)", re.I)
_EXPLANATION = re.compile(r"\s*(?:[;\n]|\b(?:(?:which )?(?:showed|revealed|confirmed)|revealing|confirming|"
                          r"showing|demonstrating|consistent with|due to|for (?:suspected|confirmed|presumed)|"
                          r"to (?:confirm|exclude|rule out|treat)))\b.*", re.I)
_WORDS = re.compile(r"[a-z0-9]+")
_STOP = set("the of and with during after before specimen sample specimens samples obtained "
            "tissue mass lesion diagnostic examination result report test performed following a an from on "
            "therapy study initial formal subsequent".split())
_FAMILIES = {
    "biopsy": r"biops\w*|needle|aspirat\w*",
    "surgery": r"excis\w*|resect\w*|operat\w*|surg\w*|laparotom\w*|nephrectom\w*|ectomy",
    "drainage": r"drain\w*",
    "treatment": r"treat\w*|therap\w*|administ\w*|transfus\w*|infus\w*|steroid\w*|antibiotic\w*",
}
_DIAGNOSTIC = (
    (r"bronchoscop|laryngoscop|nasal endoscop", "Airway endoscopy"),
    (r"colonoscop|gastroscop|sigmoidoscop|esophagoscop|gastrointestinal endoscop", "Gastrointestinal endoscopy"),
    (r"cystoscop", "Urologic endoscopy"),
    (r"hysteroscop", "Gynecologic endoscopy"),
    (r"(?:guided|guidance).*?(?:biops|aspirat)|(?:biops|aspirat).*?(?:guided|guidance)", "Image-guided sampling"),
    (r"lumbar puncture|petrosal sinus sampling|CSF opening.pressure measurement", "Diagnostic sampling"),
    (r"right.heart catheteri", "Invasive hemodynamics"),
    (r"diagnostic laparoscopy", "Surgical diagnostic procedures"),
)


def _terms(text):
    words = set(_WORDS.findall(text.lower())) - _STOP
    return words | {key for key, pattern in _FAMILIES.items() if re.search(pattern, text, re.I)}


def _public(text, diagnoses=()):
    value = _EXPLANATION.split(str(text or ""), maxsplit=1)[0].split(";")[0].strip(" .")
    if value.lower() in {"none", "no", "n/a", "not applicable", "null"}:
        return ""
    low = " ".join(_WORDS.findall(value.lower()))
    for diagnosis in diagnoses:
        label = " ".join(_WORDS.findall(str(diagnosis or "").lower()))
        if label and re.search(r"\b" + re.escape(label) + r"\b", low):
            return ""
    return value


def _time(staged, raw):
    when = staged.parse_timeline(raw)
    return when.seconds if when.kind == "exact" else None


@dataclass
class Visit:
    note: str = NEXT
    procedure: int | None = None
    orders: tuple[str, ...] = ()
    time: float | None = None
    response: bool = False


@dataclass
class Timeline:
    visits: list[Visit] = field(default_factory=lambda: [Visit("At presentation.", time=0)])
    available: dict[int, int] = field(default_factory=dict)
    collected: dict[int, int] = field(default_factory=dict)
    withheld: set[int] = field(default_factory=set)


def _best_indices(text, terms):
    probe = _terms(text)
    scores = [len(probe & event) if (probe & event) - {"left", "right"} else 0 for event in terms]
    best = max(scores, default=0)
    return [i + 1 for i, score in enumerate(scores) if best and score == best]


def _collection_only(item):
    if item.get("report_timeline"):
        return False
    note = str(item.get("timeline") or "")
    if not note:
        return bool(item.get("collection_timeline"))
    return bool(re.search(r"\b(?:report|result|reporting)\s+(?:date|time|interval|timing)\s+"
                          r"(?:(?:was|is)\s+)?(?:not (?:reported|specified|stated|given)|unknown|unreported)", note, re.I))


def native_metadata(staged, case):
    """Recover specimen provenance discarded by older flattened chart releases."""
    reports, by_id, after_events = [], {}, []
    for _, _, box in staged.stages(case):
        for field_name, entries in box.items():
            if not any(field_name.startswith(prefix) for prefix, _ in staged.STAGE_SECTIONS):
                continue
            for entry in staged._dicts(entries):
                sample = entry.get("Sample_Source")
                if entry.get("event_id"):
                    by_id[entry["event_id"]] = {k: v for k, v in (
                        ("sample_source", sample), ("collection_timeline", entry.get("Collection_Timeline")),
                        ("report_timeline", entry.get("Report_Timeline"))) if isinstance(v, str) and v}
                for raw in (entry.get("Report_Timeline"), entry.get("Timeline")):
                    raw = str(raw or "")
                    if raw and _time(staged, raw) is None and not _POST_DX.search(raw):
                        after_events.extend(words for direction, words in _DIRECTION.findall(raw)
                                            if direction.lower().startswith(("after", "following", "post")))
                if field_name.lower().startswith("pathology"):
                    after = [words for direction, words in _DIRECTION.findall(str(entry.get("Timeline") or ""))
                             if not direction.lower().startswith(("bef", "pri", "pre"))]
                    reports.append(_terms(" ".join([str(entry.get("Test_Name") or ""),
                                                    str(sample or ""), *after])))
    dated = [at for _, _, box in staged.stages(case) for key, arr in box.items()
             if any(key.startswith(prefix) for prefix, _ in staged.STAGE_SECTIONS)
             for entry in staged._dicts(arr) if (at := _time(staged, entry.get("Timeline"))) and at > 0]
    last = max(dated, default=0)
    response_box = case.get("4_Tx_Response") or {}
    response_value = response_box.get("Clinical_Response") or ""
    response_time = response_box.get("Timeline")
    if isinstance(response_value, dict):
        response_time = response_value.get("Timeline") or response_time
        response_value = response_value.get("Finding") or response_value.get("Response") or ""
    safe_box = {**response_box, "Clinical_Response": response_value if isinstance(response_value, str) else ""}
    candidates, response, _ = staged._course({**case, "4_Tx_Response": safe_box}, float("inf"))
    active = [i for i, e in enumerate(candidates) if not staged.is_prior(staged.parse_timeline(e.get("timeline")))]
    followed = set()
    if response and not _POST_DX.search(f"{response_time or ''} {response}"):
        # A dated response is also a source observation. Its intervention can
        # fall after the last pre-treatment test even with no later specimen.
        last = max(last, _time(staged, response_time) or 0)
        response_context = f"{response_time or ''} {response}"
        relations = _DIRECTION.findall(response_context)
        if _time(staged, response_time) is None:
            after_events.extend(words for direction, words in relations
                                if direction.lower().startswith(("after", "following", "post")))
        if (len(active) == 1 and not response_time and not relations and _public(response)
                and not re.search(r"\b(?:not (?:reported|documented|stated|available)|unknown)\b", response, re.I)):
            # Stage four documents a response to the sole stage-three intervention.
            followed.add(active[0])
    terms = [_terms(candidates[i]["name"]) for i in active]
    for words in after_events:
        matches = _best_indices(words, terms)
        if len(matches) == 1:
            followed.add(active[matches[0] - 1])
    course = []
    for i, event in enumerate(candidates):
        clock = _time(staged, event.get("timeline"))
        if clock is not None and clock > last and i not in followed:
            name = _terms(event["name"])
            site = _terms(str(event.get("sample") or ""))
            # The nominally last numeric date can still precede an explicitly
            # post-excision report whose date is given only in words.
            side = (name | site) & {"left", "right"}
            procedure = name - site - {"surgery", "treatment"}
            anatomy = site - {"left", "right"}
            if not any(procedure & r and anatomy & r and side <= r for r in reports):
                continue
        course.append(event)
    return course, by_id, response, response_time


@lru_cache(maxsize=6)
def _metadata_file(staged, path):
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["case_id"])
            if key in result:
                raise ValueError(f"Duplicate patient {key} in {path}")
            result[key] = native_metadata(staged, row["profile"]["Case_Profile"])
    return result


def compile_timeline(staged, ep):
    """Use event dates, named before/after relations and specimen provenance.

    A slot is the interval after N procedures. Unplaced later findings wait
    until the last eligible procedure. Contradictory explicit bounds are held.
    Numeric dates override section order. Undated etiology phases retain their
    source order within an interval.
    """
    plan = Timeline()
    diagnoses = getattr(ep, "diagnostic_labels", ())
    events = [(i, ev, _time(staged, ev.get("timeline"))) for i, ev in enumerate(ep.course)
              if not staged.is_prior(staged.parse_timeline(ev.get("timeline")))
              and not _POST_DX.search(str(ev.get("timeline") or ""))]
    dated = iter(sorted((e for e in events if e[2] is not None), key=lambda e: e[2]))
    events = [next(dated) if e[2] is not None else e for e in events]
    terms = [_terms(str(e.get("name") or "")) for _, e, _ in events]
    samples = [_terms(str(e.get("sample") or "")) for _, e, _ in events]
    groups = defaultdict(lambda: defaultdict(list))
    phase_placements = defaultdict(list)
    collected = {}
    collection_times = {}
    collection_only = set()
    response = _public(ep.response, diagnoses) if ep.response and not _POST_DX.search(ep.response) else ""
    response = " ".join(sentence for sentence in re.split(r"(?<=[.!?])\s+", response)
                        if not re.search(r"\b(?:pathology|histology|biopsy|laboratory|imaging|PCR|staining) (?:showed|indicated|was positive|found|demonstrated)\b", sentence, re.I))
    response_time = getattr(ep, "response_timeline", None)
    if not response_time and response and _DIRECTION.search(response):
        response_time = response
    response_items = [({"rank": 1, "stage": "tx_response", "timeline": response_time},
                       SimpleNamespace(rid=-1, l1="Clinical response"))] if response_time and response else []
    for item, rec in chain(zip(ep.source_items, ep.records, strict=True), response_items):
        raw = str(item.get("timeline") or "")
        name = str(item.get("test_name") or item.get("location") or "")
        rank = int(item.get("rank") or 0)
        rid = rec.rid
        unknown_report_date = _collection_only(item)
        report_raw = item.get("report_timeline") or raw or item.get("collection_timeline") or ""
        when = staged.parse_timeline(report_raw)
        collection_clock = _time(staged, item.get("collection_timeline"))
        stage = item.get("stage") or "initial"
        if (_POST_DX.search(str(report_raw)) or
                not (stage in {"initial", "tx_response"} or re.fullmatch(r"etiology_\d+", stage)) or
                (when.kind == "exact" and collection_clock is not None and collection_clock > when.seconds)):
            plan.withheld.add(rid)
            continue
        if staged.is_prior(when):
            plan.available[rid] = 0
            if unknown_report_date:
                collection_only.add(rid)
            continue
        clock = when.seconds if when.kind == "exact" else None
        lower, upper = 0, len(events)
        for n, (_, _, time) in enumerate(events, 1):
            if clock is not None and time is not None:
                # T0 and day-level dates can cover a baseline measurement and
                # a subsequent procedure. The source section and specimen
                # links resolve ties, an equal timestamp alone cannot do so.
                if time < clock or (time == clock and rank > 0):
                    lower = max(lower, n)
                elif time > clock:
                    upper = min(upper, n - 1)
        after, before = [], []
        for direction, words in _DIRECTION.findall(str(report_raw)):
            matches = _best_indices(words, terms)
            if direction.lower().startswith(("bef", "pri", "pre")):
                before.extend(matches)
            else:
                after.extend(matches)
        if after:
            lower = max(lower, max(after))
        if before:
            upper = min(upper, min(before) - 1)
        specimen = None
        possible_specimens = []
        site = _terms(str(item.get("sample_source") or "")) - {"blood", "serum", "plasma", "urine"}
        if rec.l1 == "Pathology" or site:
            candidates = _best_indices(name + " " + str(item.get("sample_source") or ""), [
                (t | s) if s else set() for t, s in zip(terms, samples)])
            possible_specimens = [n for n in candidates if n <= upper]
            named_donor = set(after).intersection(possible_specimens)
            if len(possible_specimens) > 1 and len(named_donor) == 1:
                possible_specimens = list(named_donor)
            if candidates and not possible_specimens:
                plan.withheld.add(rid)
                continue
            if possible_specimens:
                # With two plausible donors we can safely show the report after
                # both, but cannot register it as pending on either specimen.
                lower = max(lower, max(possible_specimens))
                if len(possible_specimens) == 1:
                    specimen = possible_specimens[0]
        if lower > upper:
            plan.withheld.add(rid)
            continue
        late = bool(rank or when.kind == "after" or _POST.search(raw) or clock or possible_specimens)
        # An explicit upper bound also excludes all subsequent interventions.
        slot = lower if not late or after or possible_specimens or (clock is not None and all(t is not None for _, _, t in events)) else upper
        if specimen:
            collected[rid] = specimen
        if collection_clock is not None:
            collection_times[rid] = collection_clock
        if unknown_report_date:
            collection_only.add(rid)
            if clock is not None:
                collection_times[rid] = clock
        if not slot and not late:
            plan.available[rid] = 0
        else:
            phase_placements[rank].append((slot, clock, upper, rid))

    # A specimen can be reviewed several phases after it was taken. A link to
    # an old specimen gives a collection date, never an early reporting date.
    # Preserve the order of undated diagnostic phases across procedures.
    phase_floor = 0
    for rank in sorted(phase_placements):
        furthest = phase_floor
        for slot, clock, upper, rid in phase_placements[rank]:
            if rank and clock is None:
                slot = max(slot, min(phase_floor, upper))
            groups[slot][(rank, clock)].append(rid)
            furthest = max(furthest, slot)
        phase_floor = furthest

    procedure_visits = {}
    for slot in range(len(events) + 1):
        event_clock = None
        if slot:
            index, event, event_clock = events[slot - 1]
            name = _public(event.get("name"), diagnoses)
            sample = _public(event.get("sample"), diagnoses)
            when = staged.parse_timeline(event.get("timeline"))
            label = f"{when.span} after presentation" if when.span and event_clock and event_clock > 0 else ""
            intervention = f"Intervention performed — {name}." if name else "An intervention was performed."
            note = (f"Chart update ({label}). " if label else "Chart update. ") + intervention
            if sample:
                note += f" Specimen obtained: {sample}."
            category = next((f"Diagnostic procedures/{cat}" for pattern, cat in _DIAGNOSTIC
                             if re.search(pattern, name, re.I)), None)
            orders = (category,) if category and "surgery" not in terms[slot - 1] else ()
            procedure_visits[slot] = len(plan.visits)
            plan.visits.append(Visit(note, index, orders, event_clock))
        # Undated groups follow the preceding dated phase. Exact report dates
        # retain their order even when two numbered sections interleave.
        anchor = event_clock or 0
        ordered = []
        for rank in sorted({key[0] for key in groups[slot]}):
            keys = [key for key in groups[slot] if key[0] == rank]
            last = max((at for _, at in keys if at is not None), default=anchor)
            for key in keys:
                ordered.append((key[1] if key[1] is not None else max(last, anchor), rank, key))
            anchor = max(anchor, last)
        previous = None
        for at, rank, key in sorted(ordered, key=lambda e: (e[0], e[1], e[2][1] is None)):
            same = previous and at == previous[0] and (rank == previous[1] or key[1] is not None and previous[2])
            response_here = -1 in groups[slot][key]
            if not same and not (slot and previous is None and not response_here and (key[1] is None or at == event_clock)):
                plan.visits.append(Visit(time=key[1]))
            for rid in groups[slot][key]:
                if rid == -1:
                    plan.visits[-1].note += " " + response.rstrip(".") + "."
                    plan.visits[-1].response = True
                else:
                    plan.available[rid] = len(plan.visits) - 1
            previous = at, rank, key[1] is not None
    plan.collected = {rid: procedure_visits[slot] for rid, slot in collected.items() if rid in plan.available}
    for rid, at in collection_times.items():
        if at is not None and rid in plan.available:
            index = next((n for n, v in enumerate(plan.visits) if v.time is not None and v.time >= at), None)
            if index is not None and index <= plan.available[rid]:
                plan.collected[rid] = max(index, plan.collected.get(rid, 0))
    # If the source dates collection only, a result can be requested at that
    # visit. The first subsequent report review has no imputed calendar date.
    reviews = defaultdict(list)
    for rid in collection_only.intersection(plan.available):
        visit = plan.available[rid]
        if plan.collected.setdefault(rid, visit) == visit:
            reviews[visit].append(rid)
    if reviews:
        original, plan.visits = plan.visits, []
        shift = {}
        for i, visit in enumerate(original):
            shift[i] = len(plan.visits)
            plan.visits.append(visit)
            if i in reviews:
                plan.visits.append(Visit())
        plan.available = {rid: shift[at] for rid, at in plan.available.items()}
        plan.collected = {rid: shift[at] for rid, at in plan.collected.items()}
        for at, rids in reviews.items():
            for rid in rids:
                plan.available[rid] = shift[at] + 1
    plan.withheld.discard(-1)
    plan.available.pop(-1, None)
    if response and not response_items:
        plan.visits.append(Visit("At reassessment. " + response.rstrip(".") + ".", response=True))
    return plan


def workup_prompt(text):
    """Put the action in the menu before case text. Never customize by future availability."""
    for old in ("Never repeat an already ordered category or an already examined system.",
                "Another test of a previously ordered category counts as the same category."):
        text = text.replace(old, "")
    text = text.replace("never repeat a category, pair, query, or consult already used", "request one result group per category at a time")
    text = text.replace('and "This test is not available." is final', "as of this encounter")
    text = text.replace("Already used (inadmissible, never repeat)", "Already used this encounter")
    return RULE + "\n\n" + text


def install(harness, native_files=()):
    """Install after hospital-category initialization, also in the isolated RL reader."""
    core, staged = harness.S, harness.G
    if native_files:
        harness.timeline_native_files = tuple(Path(p) for p in native_files)
    if getattr(core.Env, "patient_timeline", False):
        return
    base = core.Env
    # The existing action reader already validates reasoning, action syntax,
    # terminal actions and the workup budget. Add this verb to that reader.
    if ACTION not in core.VERBS:
        core.VERBS = (*core.VERBS, ACTION)
    parse = core.parse_profile
    def parse_profile(row, *args, **kwargs):
        ep = parse(row, *args, **kwargs)
        ep.diagnostic_labels = tuple(str(row.get(key) or "") for key in ("diagnosis", "orpha_name", "gold_answer"))
        cfg = args[0] if args else kwargs["cfg"]
        input_path = Path(cfg.profiles)
        paths = getattr(harness, "timeline_native_files", ()) or ([input_path.with_name("cases.jsonl")] if input_path.name == "profiles_a4.jsonl" else [])
        key = str(row.get("case_id") or row.get("pmcid"))
        metadata = (row.get("staged") or {}).get("timeline_metadata")
        if isinstance(row.get("profile"), dict) and "Case_Profile" in row["profile"]:
            metadata = native_metadata(staged, row["profile"]["Case_Profile"])
        elif metadata is None:
            for path in paths:
                if path.is_file():
                    metadata = _metadata_file(staged, path).get(key)
                    if metadata is not None:
                        break
        if metadata is not None:
            ep.course, by_id, ep.response, ep.response_timeline = metadata
            ep.source_items = [{**item, **by_id.get(item.get("event_id"), {})} for item in ep.source_items]
        return ep
    core.parse_profile = parse_profile
    read = core.parse_doctor_ex
    def parse_action(text, *args, **kwargs):
        action = read(text, *args, **kwargs)
        env = getattr(harness._TL, "env", None)
        if env is not None:
            match = _DIFFERENTIAL.search(text or "")
            env.working_differential = match[1].strip() if match else None
        return action
    core.parse_doctor_ex = parse_action
    count_attempt = getattr(harness, "empty_attempt", None)
    if count_attempt is not None:
        def count_doctor_attempt(empty):
            if getattr(getattr(harness._TL, "env", None), "delivering", None) is None:
                count_attempt(empty)
        harness.empty_attempt = count_doctor_attempt

    class TimelineEnv(base):
        patient_timeline = True

        def __init__(self, cfg, ep, swap_pool=()):
            super().__init__(cfg, ep, swap_pool)
            self.timeline = compile_timeline(staged, ep)
            ep.course_events = [v.procedure for v in self.timeline.visits if v.procedure is not None]
            self.visit = 0
            self.working_differential = None
            self.pending_reports = defaultdict(set)
            self.delivering = None
            self.image_visit = {}
            for rec in ep.records:
                for key in (rec.asset_id, rec.asset_path):
                    if key:
                        self.image_visit[key] = max(self.image_visit.get(key, 0), self.timeline.available.get(rec.rid, float("inf")))
            # Uniform closure within a visit. Reopen all order categories at the
            # next visit, including categories with no later result in the case.
            self.later_hint = True
            self._protect_prior()
            self.update_visits = [i for i, v in enumerate(self.timeline.visits) if i and (v.procedure is not None or v.response)]
            self.ordered_units = set()
            self.followup_visit = {}
            self._index_test_orders()

        def _index_test_orders(self):
            # Several menu entries can order the same source test. A split lab
            # panel may instead require different orders for different values.
            self.required_units = defaultdict(set)
            self.test_dates = defaultdict(dict)
            for key, groups in self.ep.steps.items():
                if not key.startswith("test:"):
                    continue
                for rid in {rid for group in groups for rid in group}:
                    reported = self.timeline.available.get(rid)
                    r = self.ep.records[rid]
                    if reported is None or not ((r.findings or "").strip() or
                                                (r.asset_path and Path(r.asset_path).is_file())):
                        continue
                    item = self.ep.source_items[rid]
                    study = (r.l1, r.event_id or item.get("study", rid))
                    collected = self.timeline.collected.get(rid, reported)
                    period = bisect_right(self.update_visits, collected)
                    self.test_dates[key][rid] = (study, collected, reported)
                    if (rid not in self.prior_test_ids and period < len(self.update_visits)
                            and reported < self.update_visits[period]):
                        self.required_units[period].update((study, part) for part in self._units(key, rid))

        def _order_update(self):
            period = bisect_right(self.update_visits, self.visit)
            if period == len(self.update_visits):
                return None
            boundary = self.update_visits[period]
            requested = set()
            repeats = {}
            for item, (key, _, _, _) in self._turn.items():
                dates = self.test_dates.get(key, {})
                # Credit only the specimen and panel parts this order reached.
                # A single CT order can leave other pre-intervention CTs unread.
                for rid, part in self._taken[item]:
                    if rid in dates:
                        study, collected, _ = dates[rid]
                        if bisect_right(self.update_visits, collected) == period:
                            requested.add((study, part))
                before = {study for study, collected, reported in dates.values()
                          if reported <= self.visit and bisect_right(self.update_visits, collected) == period}
                if not before:
                    continue
                # A late interpretation of the original specimen is not a
                # second measurement. It can arrive via pending_reports.
                later = [reported for study, collected, reported in dates.values()
                         if collected >= boundary and study not in before]
                if later:
                    repeats[key] = min(later)
            self.ordered_units.update(requested)
            if repeats:
                self.followup_visit.update(repeats)
                return boundary, "test_before_and_after"
            required = self.required_units[period]
            if requested and required and required <= self.ordered_units:
                return boundary, "all_pre_update_tests_ordered"
            return None

        def _response_after(self, target):
            # A separately timed response follows its own intervention in the
            # notice only when no intervening test needs its own ordering turn.
            period = bisect_right(self.update_visits, target)
            if self.timeline.visits[target].procedure is not None and period < len(self.update_visits):
                following = self.update_visits[period]
                event = self.timeline.visits[following]
                if event.response and event.procedure is None and not self.required_units[period]:
                    return following
            return target

        def _order_encounter(self, keys):
            # A fresh order for a documented repeat can reach its follow-up
            # report across ordinary chart reviews. Another intervention must
            # be announced separately before the repeat can reach beyond it.
            due = [self.followup_visit[k] for k in keys if k in self.followup_visit and self.followup_visit[k] > self.visit]
            if due:
                target = min(due)
                if all(v.procedure is None for v in self.timeline.visits[self.visit + 1:target + 1]):
                    return target
            # Some baseline collections are dated after presentation but
            # before the intervention. Resolve an order for them during
            # that pre-intervention workup, including a mixed-category order.
            period = bisect_right(self.update_visits, self.visit)
            if period == len(self.update_visits):
                return self.visit
            boundary = self.update_visits[period]
            target = self.visit
            for key in keys:
                if self.has_later(key):
                    continue
                dates = [reported for rid, (_, collected, reported) in self.test_dates.get(key, {}).items()
                         if self.visit < collected == reported < boundary and self._left(key, rid)]
                if dates:
                    target = max(target, min(dates))
            return target

        def _protect_prior(self):
            prior = []
            self.prior_event_ids = set()
            self.prior_test_ids = set()
            for item, rec in zip(self.ep.source_items, self.ep.records):
                when = staged.parse_timeline(item.get("timeline"))
                # Source date notes can name a subsequent procedure or diagnosis.
                if when.context and rec.name.endswith(")"):
                    suffix = rec.name.rfind(" (")
                    if suffix >= 0 and when.context in rec.name[suffix:]:
                        rec.name = rec.name[:suffix]
                        if when.span:
                            rec.name += f" ({when.span} {'before' if staged.is_prior(when) else 'after'} presentation)"
                reported = staged.parse_timeline(item.get("report_timeline") or item.get("timeline"))
                if _collection_only(item):
                    name = item.get("test_name") or rec.name
                    taken = staged.parse_timeline(item.get("collection_timeline") or item.get("timeline"))
                    label = (f"collected {taken.span} {'before' if staged.is_prior(taken) else 'after'} presentation"
                             if taken.span else "collected previously")
                    rec.name = f"{name} ({label}, report time undocumented)"
                elif item.get("collection_timeline") and item.get("report_timeline"):
                    taken = staged.parse_timeline(item["collection_timeline"])
                    def date_label(w):
                        if w.span:
                            return f"{w.span} {'before' if staged.is_prior(w) else 'after'} presentation"
                        return "at presentation" if w.kind == "exact" and w.seconds == 0 else ""
                    dates = [f"{label} {date_label(w)}" for label, w in (("collected", taken), ("reported", reported)) if date_label(w)]
                    if dates:
                        rec.name += " (" + ", ".join(dates) + ")"
                if staged.is_prior(reported) and self.timeline.available.get(rec.rid) == 0:
                    if (rec.findings or "").strip():
                        self.prior_test_ids.add(rec.rid)
                    line = ("Examination, " if rec.l1 == "Physical_Examination" else "") + f"{rec.name}: {rec.findings or '(no findings text)'}"
                    line = staged._PANEL_TOKEN.sub(lambda m: staged.plain_panel(m[0]), staged._PANEL_RANGE.sub(staged._spell_range, line))
                    prior.append((reported.seconds or 0, line))
                    if rec.event_id and rec.findings:
                        self.prior_event_ids.add(rec.event_id)
            for event in self.ep.course:
                when = staged.parse_timeline(event.get("timeline"))
                if staged.is_prior(when):
                    clean = _public(event.get("name"), getattr(self.ep, "diagnostic_labels", ())) or "Prior intervention"
                    prior.append((when.seconds or 0, clean))
            self.ep.prior = list(dict.fromkeys(text for _, text in sorted(prior, key=lambda e: e[0])))

        def _portion(self, record, left, gone):
            result = super()._portion(record, left, gone)
            at = self.timeline.available.get(record.rid)
            if at is not None and at < self.visit:
                origin = "presentation" if at == 0 else f"earlier encounter {at + 1}"
                result = replace(result, name=f"{result.name} [from {origin}]")
            if any(self.image_visit.get(key, 0) > self.visit for key in (result.asset_id, result.asset_path)):
                return replace(result, asset_id=None, asset_path=None)
            return result

        def _stages(self, verb, item, match):
            key = staged.order_item(verb, item)
            visible, awaiting = defaultdict(list), defaultdict(set)
            for group in self.ep.steps.get(key, ()):
                for rid in group:
                    available = self.timeline.available.get(rid)
                    if available is None:
                        continue
                    if self.delivering is not None and rid not in self.delivering.get(item, ()):
                        continue
                    collection = self.timeline.collected.get(rid, available)
                    if available <= self.visit:
                        visible[available, collection].append(self.ep.records[rid])
                    elif (verb == "order_tests" and not key.startswith("pe:") and self.delivering is None
                          and collection <= self.visit):
                        awaiting[collection].add(rid)
            if awaiting:
                # A pending request is for the most recent collected specimen
                # of this order. A future collection requires another order.
                self.pending_reports[item].update(awaiting[max(awaiting)])
            return [visible[group] for group in sorted(visible, reverse=True)]

        def _course_notes(self, lines):
            return None

        def _unsited_entry(self, verb, item, items, gone):
            entry = super()._unsited_entry(verb, item, items, gone)
            if entry:
                groups = self.ep.steps.get(staged.order_item(verb, entry), ())
                if any(rid in self.ep.unsited and self.timeline.available.get(rid, float("inf")) <= self.visit
                       and (rid, 0) not in gone for group in groups for rid in group):
                    return entry
            return None

        def has_later(self, key):
            return any(self.timeline.available.get(rid, float("inf")) <= self.visit and self._left(key, rid)
                       for group in self.ep.steps.get(key, ()) for rid in group)

        def validate(self, verb, payload, phase, asks_used, must_end, wk_used=0, dropped=()):
            if verb == ACTION:
                if phase != "workup" or must_end:
                    return "Reassessment is available during the workup."
                if not isinstance(payload, str) or not payload.strip():
                    return "Give your current working differential with reassess."
                return None
            return super().validate(verb, payload, phase, asks_used, must_end, wk_used, dropped)

        def _advance(self):
            if self.visit + 1 >= len(self.timeline.visits):
                return END
            self.visit += 1
            visit = self.timeline.visits[self.visit]
            if visit.procedure is not None or visit.response:
                self.ordered_units.clear()
            self.used.difference_update([k for k in self.used if k.startswith(("order_tests:", "physical_examination:"))])
            self.staged_label.clear()
            if visit.procedure is not None:
                self.course_shown.add(visit.procedure)
            if visit.response:
                self.response_shown = True
            return visit.note

        def _advance_to(self, target):
            notes = []
            while self.visit < target:
                note = self._advance()
                if note != NEXT:
                    notes.append(note)
            return notes

        def execute(self, verb, payload):
            before = self.visit
            images_before = len(self.returned_assets)
            reason = None
            if verb == ACTION:
                text, parts, extras = self._advance(), [], {}
            else:
                notes = []
                if verb == "order_tests":
                    keys = [staged.order_item(verb, item) for item in payload]
                    target = self._order_encounter(keys)
                    if target > self.visit:
                        notes = self._advance_to(target)
                        reason = "scheduled_test_order"
                    for key in keys:
                        if self.followup_visit.get(key, float("inf")) <= self.visit:
                            self.followup_visit.pop(key)
                ordered_at = self.visit
                text, parts, extras = super().execute(verb, payload)
                if notes:
                    text = "\n".join([*notes, text])
                if verb == "consult_specialist":
                    extras["timeline"] = {"before": before, "after": before, "returned": [], "reported": [],
                                          "written_events": [rec.event_id for r in extras.get("released", [])
                                                             if (rec := self.ep.records[r["rid"]]).event_id and rec.findings]}
                    if self.working_differential:
                        extras["working_differential"] = self.working_differential
                if verb not in core.LIST_VERBS:
                    return text, parts, extras
                for old in (harness.W.FROZEN, harness.W.TEST_LINE, harness.W.EXAM_LINE, staged.NO_LATER_LINE):
                    text = text.replace(old, EMPTY)
                if verb == "order_tests":
                    update = self._order_update()
                    if update is None and ordered_at + 1 < len(self.timeline.visits):
                        if set(payload).intersection(self.timeline.visits[ordered_at + 1].orders):
                            update = ordered_at + 1, "procedure_order"
                    if update is not None:
                        target, reason = update
                        text = "\n".join([text, *self._advance_to(self._response_after(target))])
            per_order = {name: [r.rid for r in out] for name, (_, _, _, out) in self._turn.items()} if verb in core.LIST_VERBS else {}
            newly_returned = [rid for rids in per_order.values() for rid in rids]
            due_groups = defaultdict(lambda: defaultdict(set))
            if before != self.visit:
                for item, rids in self.pending_reports.items():
                    for rid in rids:
                        if self.timeline.available[rid] <= self.visit:
                            due_groups[self.timeline.available[rid], self.timeline.collected[rid]][item].add(rid)
            delivered = []
            for group in sorted(due_groups):
                delivery_items = due_groups[group]
                self.delivering = delivery_items
                try:
                    receipt, more_parts, more = super().execute("order_tests", list(delivery_items))
                finally:
                    self.delivering = None
                for item, rids in delivery_items.items():
                    self.pending_reports[item].difference_update(rids)
                    key = staged.order_item("order_tests", item)
                    self.staged_label.pop(key, None)
                    self._reopen(key, item)
                returned = [r.rid for _, _, _, out in self._turn.values() for r in out]
                if not returned:
                    continue
                delivered.extend(returned)
                text += f"\nPreviously requested reports (collection encounter {group[1] + 1}):\n" + receipt
                parts.extend(more_parts)
                for key in ("gate_assets", "ordered_items"):
                    if key in more:
                        extras.setdefault(key, []).extend(more[key])
                extras.setdefault("reported_orders", []).append(more.get("staged", {}))
            extras["timeline"] = {"before": before, "after": self.visit, "returned": newly_returned, "per_order": per_order,
                                  "reported": delivered, "image_events": list(dict.fromkeys(
                                      r.event_id for r in self.returned_assets[images_before:] if r.event_id)),
                                  "written_events": [
                                      r.event_id for rid in dict.fromkeys(newly_returned + delivered)
                                      if (r := self.ep.records[rid]).event_id and r.findings
                                      and (r.findings in text or self._name_panels(r.findings) in text)]}
            if verb == "order_tests":
                extras["timeline"]["ordered_at"] = ordered_at
                if reason:
                    extras["timeline"]["advance_reason"] = reason
            if verb == ACTION:
                extras["working_differential"] = payload
            elif self.working_differential:
                extras["working_differential"] = self.working_differential
            return text, parts, extras

    core.Env = TimelineEnv
    core.render_used_line = staged._BASE_USED_LINE
    original_prompt = core.render_workup_prompt
    def render(*args, **kwargs):
        return workup_prompt(original_prompt(*args, **kwargs))
    core.render_workup_prompt = render
    chooser = harness.CHOOSER
    if chooser is not None:
        ledger = chooser.ledger
        def current_ledger(turns):
            start = next((i + 1 for i in range(len(turns) - 1, -1, -1)
                          if turns[i].get("timeline", {}).get("after", 0) > turns[i].get("timeline", {}).get("before", 0)), 0)
            # Only closed items are masked. A second order for a publicly
            # available older group is admissible in either arm.
            return ledger([{**t, "staged": {item: receipt for item, receipt in t["staged"].items()
                                            if receipt.get("closed", True)}}
                           if isinstance(t.get("staged"), dict) else t for t in turns[start:]])
        chooser.ledger = current_ledger
        # context_inputs only reads a whitelist of public workup receipts.
        # Put reassessment observations through its ordinary clinical cleaner.
        as_trained = chooser._as_trained
        def selector_observation(turn):
            if turn.get("verb") == ACTION:
                turn = {**turn, "verb": "consult_specialist"}
            return as_trained(turn)
        chooser._as_trained = selector_observation


def stamp(record, env):
    record["budgets"].update(staged_release=VERSION, staged_rule_sha=SOURCE_SHA, later_hint=False)
    record["metrics"].update(course_visits_reached=env.visit, course_events_on_record=len(env.ep.course_events),
                             course_events_reported=len(env.course_shown), prior_written_events=sorted(env.prior_event_ids),
                             timeline_records_withheld=len(env.timeline.withheld))
