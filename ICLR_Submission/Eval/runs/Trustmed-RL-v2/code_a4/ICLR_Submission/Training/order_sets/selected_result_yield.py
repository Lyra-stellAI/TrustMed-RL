"""Audit recorded and chart-supported yield per selected test category on the paired RL validation turns."""
import argparse
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

from skip_order_data import ROOT, SKIP, legacy_crosswalk, read, records, write
from skip_result_evidence import INDEX, PROFILES, materialized, norm
from tool_catalog import PE


SOURCE = ROOT / "analysis/order_tools_verb_skip_rsi_ab_20261206"
OUT = ROOT / "analysis/order_tools_result_yield_20261207"
MODELS = ("full_rsi_off", "rsi_off", "full_joint_rsi", "joint_rsi")
MEDICAL = {"order_tests", "physical_examination"}
IMAGE = re.compile(r"^\[image (IMG-\d+) attached\b", re.I)
SAME = re.compile(r"^\[same image as (IMG-\d+) above\]", re.I)
EXPOSED_IMAGE = re.compile(r"\[image (IMG-\d+) attached\b", re.I)
UNAVAILABLE = {"not available in record.", "not available in the record."}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clean_text(value):
    return " ".join(value.casefold().split())


def has_finding(text):
    return materialized(text) and clean_text(text).rstrip(".") not in {
        "not assessed", "not performed", "not reported", "not available", "no findings text", "(no findings text)"}


class Case:
    def __init__(self, chart):
        self.chart = chart
        self.by_name = defaultdict(list)
        self.by_class = defaultdict(set)
        self.baseline = defaultdict(set)
        self.with_generic = set()
        for i, r in enumerate(chart):
            self.by_name[norm(r["served"])].append(i)
            if not (has_finding(r["findings"]) or r["image"]):
                continue
            for cat in r["named"]:
                self.by_class[cat].add(i)
                if not r["post"]:
                    self.baseline[cat].add(i)
            if not r["post"]:
                self.with_generic.update(r["named"] + r["other"])

    def match(self, old, name, finding, asset):
        candidates = self.by_name.get(norm(name), ())
        legacy = [i for i in candidates if self.chart[i]["legacy"].casefold() == old]
        candidates = legacy or candidates
        if asset:
            parent = asset.partition("#")[0]
            return [i for i in candidates if self.chart[i]["image"] == parent]
        return [i for i in candidates if clean_text(self.chart[i]["findings"]) == clean_text(finding)]


def original_outcomes(turn, case, aliases, image_check, *, legacy_matches=None):
    matched = defaultdict(list)
    clean_records, keys, na_categories, taken = set(), set(), set(), set()
    if turn.get("verb") != "order_tests" or turn.get("error") or turn.get("noop"):
        return matched, clean_records, keys, na_categories, taken
    payload = {item.strip().casefold() for item in turn["payload"]}
    for line in (turn.get("observation") or "").splitlines():
        category, sep, rest = line.partition(" — ")
        if not sep or ": " not in rest:
            old, _, value = line.partition(": ")
            if old.casefold() in payload and clean_text(value) in UNAVAILABLE:
                na_categories.add(old.casefold())
                taken.add(old.casefold())
            continue
        old = category.strip().casefold()
        if old not in payload:
            continue
        taken.add(old)
        name, _, value = rest.partition(": ")
        pic = IMAGE.match(value) or SAME.match(value)
        if not pic and not has_finding(value):
            continue
        asset = aliases[pic[1]] if pic else ""
        if pic:
            assert image_check is not None and asset in image_check[0]
        ids = case.match(old, name, value, asset)
        key = ("image", asset) if pic else ("text", norm(name), clean_text(value))
        wrong = bool(asset and asset == image_check[1])
        if legacy_matches is not None:
            # The original response identifies the legacy service even when its modern category is ambiguous.
            legacy_matches[old].append((key, not wrong, bool(ids) and all(not case.chart[i]["post"] for i in ids)))
        if not wrong:
            keys.add(key)
            clean_records.update(ids)
        if not ids:
            continue
        # An ambiguous record name proves only the native categories shared by all matching records.
        cats = set.intersection(*(set(case.chart[i]["named"]) for i in ids))
        for cat in cats:
            matched[cat].append((key, {"legacy_category": category, "record_name": name,
                "finding": value, "asset": asset, "swapped_image": wrong,
                "baseline": all(not case.chart[i]["post"] for i in ids)}))
    return matched, clean_records, keys, na_categories, taken


def update_history(turn, case, aliases, corrupt, known_ids, known_keys, ids, keys):
    known_ids.update(ids)
    known_keys.update(keys)
    obs = turn.get("observation") or ""
    for tag in EXPOSED_IMAGE.findall(obs):
        asset = aliases.get(tag)
        if asset and asset != corrupt:
            known_keys.add(("image", asset))
    gate = turn.get("gate") or {}
    for asset,name in (gate.get("batch") or {}).get("records", ()):
        if gate["gt_mismatch"] and asset == corrupt:
            continue
        known_keys.add(("image", asset))
        for i in case.by_name.get(norm(name), ()):
            if case.chart[i]["image"] == asset.partition("#")[0]:
                known_ids.add(i)
    if turn.get("verb") == "consult_specialist":
        # The consultation releases the named record's written report. Match the whole report and its name.
        for line in obs.splitlines():
            name, sep, value = line.lstrip("- ").partition(": ")
            if not sep:
                continue
            matches = case.by_name.get(norm(name.rsplit(" (", 1)[0]), ())
            for i in matches:
                r = case.chart[i]
                if clean_text(value) == clean_text(r["findings"]):
                    known_ids.add(i)
                    known_keys.add(("text", norm(r["served"]), clean_text(value)))


def yield_flags(cat, case, matched, known_ids, known_keys, na_categories, cross, executed, taken):
    proof = matched.get(cat, ())
    good = [(key,r) for key,r in proof if not r["swapped_image"]]
    base = [(key,r) for key,r in good if r["baseline"]]
    # An empty old coarse call can cover several current tools. Keep that distinct from a one-to-one empty call.
    empty_old = sorted(v for v in na_categories if cat in cross.get(v, ()))
    exact_empty = any(cross[k] == {cat} for k in empty_old)
    if good:
        status = "verified_patient_result"
    elif any(r["swapped_image"] for _,r in proof):
        status = "only_swapped_image"
    elif exact_empty:
        status = "one_to_one_legacy_call_explicitly_empty"
    elif empty_old:
        status = "overlapping_broad_legacy_call_explicitly_empty"
    elif not executed:
        status = "original_turn_executed_no_test_order"
    elif not any(cat in cross.get(v, ()) for v in taken):
        status = "selected_category_not_covered_by_executed_legacy_order"
    else:
        status = "compatible_legacy_order_without_attributable_result"
    flags = {"selected": 1, "observed_any_stage": bool(good), "observed_baseline": bool(base),
             "observed_new_baseline": any(key not in known_keys for key,r in base),
             "observed_including_swapped": bool(proof), "chart_any_stage": bool(case.by_class.get(cat)),
             "chart_baseline": bool(case.baseline.get(cat)), "chart_unseen_baseline": bool(case.baseline.get(cat, set()) - known_ids),
             "chart_baseline_with_generic_route": cat in case.with_generic}
    assert flags["observed_any_stage"] <= flags["chart_any_stage"]
    assert flags["observed_new_baseline"] <= flags["observed_baseline"] <= flags["chart_baseline"]
    return flags, status, empty_old, [r for _,r in proof]


def summarize(counter):
    counts = dict(counter)
    n = counts["selected"]
    metrics = ("observed_any_stage", "observed_baseline", "observed_new_baseline", "chart_any_stage",
               "chart_baseline", "chart_unseen_baseline", "chart_baseline_with_generic_route", "observed_including_swapped")
    return {"counts": counts, "rates": {k: counter[k]/n for k in metrics}}


def run(chart):
    OUT.mkdir(parents=True, exist_ok=True)
    archived_chart = OUT / "case_evidence.json"
    expected = read(ROOT/"analysis/order_tools_precision_rsi_20261206/result_supported_misses.json")
    if chart is None:
        chart = archived_chart if archived_chart.is_file() else Path(tempfile.gettempdir())/"trustmed_order_result_compare_20261206/case_evidence.json"
    assert digest(chart) == expected["chart_index_sha256"] and digest(PROFILES) == expected["profiles_sha256"]
    if chart.resolve() != archived_chart.resolve():
        if not archived_chart.is_file():
            tmp = archived_chart.with_suffix(".part")
            shutil.copyfile(chart, tmp)
            tmp.replace(archived_chart)
        assert digest(archived_chart) == digest(chart)
    cases = {k: Case(v) for k,v in read(archived_chart).items()}
    reference = read(INDEX)
    assert reference["source_index_sha256"] == digest(archived_chart)
    for k,b in cases.items():
        assert set(b.baseline) == {cat for x in reference["patients"][k]["tests"] for cat in x["categories"]}
    metrics = read(SOURCE/"comparison.json")
    predictions = SOURCE/"validation_predictions.jsonl"
    assert digest(predictions) == metrics["predictions_sha256"]
    source = list(records(predictions))
    menu = read(ROOT/"ICLR_Submission/Training/order_sets/clinical_test_categories.json")["categories"]
    assert len(menu) == 82
    cross = legacy_crosswalk(set(menu))
    requested = defaultdict(lambda: defaultdict(dict))
    for r in source:
        o = r["origin"]
        bucket = requested[o["episode_file"]][o["episode_line"]]
        assert r["turn"] not in bucket
        bucket[r["turn"]] = r
    totals, people, grouped = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    included_turns, medical_cases = defaultdict(set), defaultdict(set)
    hashes, visited = {}, set()
    outfile = OUT / "selected_orders.jsonl"
    tmp = outfile.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for path, by_line in requested.items():
            file = ROOT/path
            hashes[path] = digest(file)
            with file.open(encoding="utf-8") as f:
                for line_no,text in enumerate(islice(f,max(by_line)),1):
                    if line_no not in by_line:
                        continue
                    ep = json.loads(text)
                    pmcid = ep["meta"]["pmcid"]
                    case = cases[pmcid]
                    aliases = {alias:key for key,alias in ep["budgets"]["asset_aliases"].items()}
                    corruption = ep.get("corruption") or {}
                    assert not corruption or ep["metrics"]["corrupt_channel"] == "image"
                    corrupt = corruption.get("asset_id")
                    checks = {}
                    for event in ep["turns"]:
                        g = event.get("gate") or {}
                        batch = g.get("batch") or {}
                        if batch.get("k") == 1:
                            checks[batch["order_turn"]] = (set(g["assets"]), corrupt if g["gt_mismatch"] else None)
                    known_ids, known_keys = set(), set()
                    turns = by_line[line_no]
                    for t in ep["turns"]:
                        matched, ids, keys, na, taken = original_outcomes(t, case, aliases, checks.get(t["turn"]))
                        if t["turn"] in turns:
                            r = turns[t["turn"]]
                            assert r["pmcid"] == pmcid and r["row_id"] not in visited
                            visited.add(r["row_id"])
                            groups = ["all"]
                            if r["doctor_action"] in MEDICAL:
                                groups.append("medical_proposal")
                                medical_cases[r["split"]].add(pmcid)
                            if r["doctor_action"] == "order_tests":
                                groups.append("test_proposal")
                            for g in groups:
                                included_turns[g].add(r["row_id"])
                            picks = {k: {a for a in r["models"][k]["decision_actions"] if a != SKIP and not a.startswith(PE)} for k in MODELS}
                            executed = t.get("verb") == "order_tests" and not (t.get("error") or t.get("noop"))
                            for cat in sorted(set.union(*picks.values())):
                                flags, status, empty, proof = yield_flags(cat,case,matched,known_ids,known_keys,na,cross,executed,taken)
                                arms = [k for k in MODELS if cat in picks[k]]
                                on_target = cat in r["Y"]
                                for arm in arms:
                                    for g in groups:
                                        c = totals[g,arm]
                                        c.update(flags)
                                        c["status/"+status] += 1
                                        c["selected_in_Y"] += on_target
                                        c["verified_outside_Y"] += flags["observed_any_stage"] and not on_target
                                    if "medical_proposal" in groups:
                                        people[r["split"],pmcid,arm].update(flags)
                                        grouped[arm,cat].update(flags)
                                item = {"row_id":r["row_id"], "pmcid":pmcid, "turn":t["turn"], "split":r["split"],
                                   "doctor_verb":r["doctor_action"], "executed_verb":t.get("verb"), "category":cat,
                                   "arms":arms, "in_Y":on_target, "status":status, **flags, "matched_empty_old_categories":empty,
                                   "acknowledged_old_categories":sorted(taken),
                                   "same_turn_proof":proof, "baseline_chart_names":sorted({case.chart[i]["raw_name"] for i in case.baseline.get(cat,())}),
                                   "origin":r["origin"]}
                                stream.write(json.dumps(item,ensure_ascii=False)+"\n")
                        update_history(t,case,aliases,corrupt,known_ids,known_keys,ids,keys)
            print("Read",path,flush=True)
    assert len(visited) == len(source) == 8068
    for group, ref in (("all","all"),("medical_proposal","order_proposals"),("test_proposal","dispatched_family")):
        for arm in MODELS:
            assert totals[group,arm]["selected"] == metrics["pooled"]["metrics"][ref][arm]["tests"]["orders"]
    tmp.replace(outfile)
    assert sum(map(len,medical_cases.values())) == 431
    intervals = bootstrap(people, medical_cases)
    result = {"unit":"One selected native test category per original validation turn; Skip and physical examinations omitted.",
              "turn_counts":{k:len(v) for k,v in included_turns.items()}, "cases":len(cases),
              "source_sha256":{"predictions":digest(predictions),"chart":digest(archived_chart),"profiles":digest(PROFILES),
                               "orders":digest(outfile),"trajectories":hashes},
              "groups":{g:{k:summarize(totals[g,k]) for k in MODELS} for g in included_turns},
              "medical_proposal_paired_case_bootstrap":intervals,
              "medical_proposal_by_category":{k:{c:summarize(v) for (a,c),v in grouped.items() if a == k} for k in MODELS}}
    write(OUT/"summary.json", result)
    print("Medical proposals", {k:dict(totals["medical_proposal",k]) for k in MODELS},flush=True)


def bootstrap(people, medical_cases):
    metrics = ("observed_any_stage", "observed_baseline", "observed_new_baseline", "chart_baseline", "chart_unseen_baseline")
    rng = np.random.default_rng(71211)
    sums = np.zeros((4000,len(MODELS),len(metrics)+1))
    for group in sorted(medical_cases):
        patients = sorted(medical_cases[group])
        x = np.array([[[people[group,p,a][k] for k in ("selected",*metrics)] for a in MODELS] for p in patients])
        indices = rng.integers(0,len(patients),(len(sums),len(patients)))
        sums += x[indices].sum(1)
    rates = 100*sums[:,:,1:] / np.maximum(sums[:,:,:1],1)
    def bounds(arr):
        return {m:np.quantile(arr[:,i],[.025,.975]).tolist() for i,m in enumerate(metrics)}
    pairs = ((0,2),(1,3),(2,3))
    return {"percent_95ci":{a:bounds(rates[:,k]) for k,a in enumerate(MODELS)},
            "difference_pp_95ci":{f"{MODELS[i]} to {MODELS[j]}":bounds(rates[:,j]-rates[:,i]) for i,j in pairs}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart-index", type=Path)
    run(parser.parse_args().chart_index)
