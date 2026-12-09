"""Replay frozen checkpoints at the final executed order turns on the original 2,706-case trajectories."""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from decision_context import digest
from experiment import write_json
from mimic_decision_model import ChartDecisionPolicy, probabilities
from mimic_transfer_data import teacher_prob
from semantic_router import SemanticOrderAgent
from tool_catalog import PE


def records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def same_values(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(same_values(v, right[k]) for k,v in left.items())
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(same_values(a,b) for a,b in zip(left,right))
    return left == right


def verify_action_parent(parent_path, child_path):
    parent = torch.load(parent_path, map_location="cpu", weights_only=True)
    child = torch.load(child_path, map_location="cpu", weights_only=True)
    checksum = digest(parent_path)
    if child.pop("parent_sha256", None) != checksum or not child["config"].pop("doctor_action_head", None):
        raise ValueError("The action readout does not identify this frozen parent")
    if child["config"]["arm"] != parent["config"]["arm"] + "_doctor_action":
        raise ValueError("Unexpected action readout arm")
    child["config"]["arm"] = parent["config"]["arm"]
    if not same_values(parent, child):
        raise ValueError("The action comparison requires identical parent weights, configuration and thresholds")
    return checksum


@torch.inference_mode()
def run(args):
    ids_file = getattr(args, "case_ids", None)
    selected = None
    if ids_file is not None:
        ids = [s.strip() for s in ids_file.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        selected = set(ids)
        if not selected or len(ids) != len(selected):
            raise ValueError("The requested case list must be nonempty and unique")
    frozen = args.package/"code/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204"
    sys.path[:0] = [str(frozen),str(frozen/"scripts")]
    from decision import Chooser
    import selection_compare as original

    clean = next((args.package/"runs/testset_2706").glob("*/pass0/clean"))
    rerun = next((args.package/"runs/testset_1519_sol_a4").glob("*/pass0/clean"))
    cohort = {ep["meta"]["pmcid"] for ep in records(rerun/"trajectories.jsonl")}
    chooser = Chooser(args.models/"mimic.pt")
    torch.set_num_threads(4)
    models = {"mimic":chooser.policy, "scratch":ChartDecisionPolicy(args.models/"scratch.pt")}
    action_path = getattr(args, "doctor_action_model", None)
    action_parent = getattr(args, "action_parent", "mimic")
    on_a4 = action_parent == "released_a4"
    action_key = "a4_doctor_action" if on_a4 else "mimic_doctor_action"
    matched_key = "a4_action_same_count" if on_a4 else "mimic_action_same_count"
    action_chooser = Chooser(action_path) if action_path else None
    if action_chooser:
        parent_checksum = verify_action_parent(args.a4 if on_a4 else args.models/"mimic.pt", action_path)
        if not action_chooser.action_input or action_chooser.actions != models["mimic"].actions:
            raise ValueError("The action readout must serve the same ordered tool vocabulary")
    comparator_path = getattr(args, "mimic_comparator", None)
    comparator = None
    if comparator_path:
        if not (action_chooser and on_a4):
            raise ValueError("A simultaneous MIMIC comparator requires an A4 action readout")
        verify_action_parent(args.models/"mimic.pt", comparator_path)
        comparator = Chooser(comparator_path)
        if not comparator.action_input or comparator.actions != chooser.actions:
            raise ValueError("The MIMIC comparator requires the same ordered tool vocabulary")
    a4 = SemanticOrderAgent(torch.load(args.a4,map_location="cpu",weights_only=True),torch.device("cpu"))
    counters = {g:defaultdict(Counter) for g in ("original_1187","original_1519","all")}
    entries = {(r["pmcid"],str(r["step"])):r for r in records(clean/"order_entry.jsonl")
               if selected is None or r["pmcid"] in selected}
    episodes = [ep for ep in records(clean/"trajectories.jsonl") if selected is None or ep["meta"]["pmcid"] in selected]
    if selected is not None and (len(episodes) != len(selected) or {ep["meta"]["pmcid"] for ep in episodes} != selected):
        raise ValueError("The archive must contain exactly one episode for each requested case")
    executed = {(ep["meta"]["pmcid"],str(t["turn"])) for ep in episodes for t in ep["turns"]
                if t["verb"]=="order_tests" and isinstance(t.get("staged"),dict)}
    wanted = {k:r for k,r in entries.items() if k in executed and r["verb"]=="order_tests" and not r.get("error")}
    launcher = json.loads((clean/"launcher.json").read_bytes())
    i = launcher["argv"].index("--test-catalog")
    launcher["argv"][i+1] = str(args.package/"data/test_2706/hospital_catalog_coarse.json")
    reader = original.Reader(launcher,episodes[0]["budgets"])
    reasoning, bodies = {}, {}
    for r in records(clean/"dialogue.jsonl"):
        if r["agent"]!="doctor" or r["phase"]!="workup":
            continue
        key = r["pmcid"],str(r["step"])
        if key not in wanted:
            continue
        raw = r.get("doctor_raw") or r.get("raw") or ""
        a = reader.S.ACTION_RE.search(raw)
        if a and " ".join(a.group(1).split()) == wanted[key]["doctor_action"]:
            t = reader.S.THINK_RE.search(raw)
            reasoning[key] = t.group(1).strip() if t else re.sub(r"</?(?:think|thinking|reasoning)>", "",raw[:a.start()],flags=re.I).strip()
            if action_chooser:
                bodies[key] = a.group(1).strip()
    print("Verified original doctor answers",len(reasoning),"of",len(wanted),flush=True)
    logged = defaultdict(dict)
    with args.orders.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            logged[r["case_id"],r["turn"]][r["test_category"].lower()] = (r["in_doctor_proposal"],r["observed_result"])
    names = models["mimic"].actions
    tests = [j for j,a in enumerate(names) if not a.startswith(PE)]
    test_names = {names[j].lower() for j in tests}
    caps = reader.cap["order_tests"]
    rows, audit = [], Counter()
    people = defaultdict(set)
    per_case_path = getattr(args, "per_case", None)
    item_path = getattr(args, "choice_audit", None)
    item_rows = []
    per_case = defaultdict(Counter)
    serving_checks, checked_cases = {}, set()
    comparator_checks = {}
    options = ["logged_original", *models, "released_a4"]
    if action_chooser:
        options.extend((action_key, matched_key, "doctor_list"))
        if on_a4:
            options.append("a4_action_mimic_count")
        if comparator:
            options.extend(("mimic_doctor_action", "mimic_action_same_count"))

    def score_batch():
        if not rows:
            return
        states = [x[0] for x in rows]
        features = models["mimic"].encoder.batch(states)
        scores = {m:probabilities(*net.net(features,net.tools)).numpy() for m,net in models.items()}
        scores["released_a4"] = teacher_prob(a4,states).numpy()
        thresholds = {m:net.cfg["test_threshold"] for m,net in models.items()}
        thresholds["released_a4"] = a4.cfg["test_threshold"]
        if action_chooser:
            with_action = [dict(state, doctor_action=bodies[key], doctor_action_menu="native") for state, key, _, _ in rows]
            scores[action_key] = action_chooser.policy.batch_intent(with_action).numpy()
            thresholds[action_key] = thresholds[action_parent]
            if comparator:
                # The frozen MIMIC probabilities are the exact input to its deployed action readout.
                base = torch.from_numpy(scores["mimic"])
                scores["mimic_doctor_action"] = comparator.policy.condition_on_action(with_action, base).numpy()
                thresholds["mimic_doctor_action"] = thresholds["mimic"]
        for n,(_,key,closed,ordered_proposal) in enumerate(rows):
            proposal = set(ordered_proposal)
            observed = logged[key]
            chosen = {"logged_original":[s.lower() for s in wanted[key]["names"]]}
            for m,pp in scores.items():
                ranked = sorted((j for j in tests if pp[n,j]>=thresholds[m] and names[j].lower() not in closed),
                                key=lambda j:-pp[n,j])
                chosen[m] = [names[j].lower() for j in ranked[:caps]]
            if action_chooser:
                eligible = [name for name in ordered_proposal if name in test_names and name not in closed]
                chosen["doctor_list"] = eligible[:caps]
                # The comparison budget is the baseline's own pre-execution count on this turn.
                ranked = sorted((j for j in tests if names[j].lower() not in closed),
                                key=lambda j: -scores[action_key][n,j])
                ranked_names = [names[j].lower() for j in ranked]
                chosen[matched_key] = ranked_names[:len(chosen[action_parent])]
                if on_a4:
                    chosen["a4_action_mimic_count"] = ranked_names[:len(chosen["mimic"])]
                if comparator:
                    mimic_rank = sorted(ranked, key=lambda j: (-scores["mimic_doctor_action"][n,j], j))
                    chosen["mimic_action_same_count"] = [names[j].lower() for j in mimic_rank[:len(chosen["mimic"])]]
                    if key in comparator_checks:
                        if chosen["mimic_doctor_action"] != comparator_checks[key]:
                            raise ValueError("Online MIMIC comparator selection disagrees with batch replay")
                        audit["comparator_serving_turns_checked"] += 1
                if key in serving_checks:
                    if chosen[action_key] != serving_checks[key]:
                        raise ValueError("Online Chooser selection disagrees with batch replay")
                    audit["serving_turns_checked"] += 1
            if item_path is not None:
                for name in sorted(set(ordered_proposal).union(*chosen.values())):
                    item_rows.append([*key, name, int(name in proposal), int(name in closed),
                                      observed[name][1] if name in observed else "not_observed",
                                      *(int(name in chosen[m]) for m in options)])
            groups = ("all", "original_1519" if key[0] in cohort else "original_1187")
            for group in groups:
                people[group].add(key[0])
            for m, pred in chosen.items():
                hit = set(pred) & proposal
                visible = hit & observed.keys()
                counts = dict(turns=1, selections=len(pred), hits=len(hit), outcomes_known_for_hits=len(visible),
                              observed_new_among_hits=sum(observed[a][1]=="new_result" for a in visible))
                if action_chooser:
                    counts.update(eligible_doctor_items=len(eligible), max_hits_with_cap=min(caps, len(eligible)))
                for group in groups:
                    counters[group][m].update(counts)
                if per_case_path is not None:
                    per_case[key[0],m].update(counts)
        rows.clear()

    progress_every = getattr(args, "progress_every", 0)
    for number, ep in enumerate(episodes, 1):
        case = ep["meta"]["pmcid"]
        prior, closed = [], set()
        for t in ep["turns"]:
            key = case,str(t["turn"])
            if key in reasoning and t["verb"]=="order_tests" and isinstance(t.get("staged"),dict):
                r = wanted[key]
                state = chooser.state((ep.get("opening") or {}).get("answer"),prior,reasoning[key])
                state.pop("_stray")
                if (len(state["prior_history"]),len(state["prior_workup"])) != (r["n_history"],r["n_workup"]):
                    raise ValueError("Reconstructed patient history/workup count differs from router log")
                if state["turn"] != t["turn"]:
                    raise ValueError("Reconstructed turn differs from the original decision")
                if comparator and case not in checked_cases:
                    result = comparator.choose((ep.get("opening") or {}).get("answer"), prior, reasoning[key],
                                               doctor_action=bodies[key], doctor_action_menu="native")
                    comparator_checks[key] = [a.lower() for a in result["tests"] if a.lower() not in closed][:caps]
                if action_chooser and (on_a4 or case not in checked_cases):
                    official = action_chooser.choose((ep.get("opening") or {}).get("answer"), prior, reasoning[key],
                                                     doctor_action=bodies[key], doctor_action_menu="native")
                    serving_checks[key] = [a.lower() for a in official["tests"] if a.lower() not in closed][:caps]
                    checked_cases.add(case)
                items, _, _ = reader.read(r["doctor_action"])
                proposal = list(dict.fromkeys(a.lower() for kind,a in items if kind=="test"))
                audit["parsed_chart_labels_checked"] += sum(v[0] in ("0","1") for v in logged[key].values())
                audit["parsed_chart_label_differences"] += sum((a in proposal)!=(v[0]=="1") for a,v in logged[key].items() if v[0] in ("0","1"))
                rows.append((state,key,closed.copy(),proposal))
                if len(rows)==96:
                    score_batch()
            if t["verb"]=="order_tests":
                closed.update(a.lower() for a,s in (t.get("staged") or {}).items() if isinstance(s,dict) and s.get("closed"))
            prior.append(t)
        if progress_every and number % progress_every == 0:
            print("Processed", number, "of", len(episodes), "cases,", counters["all"]["logged_original"]["turns"],
                  "batched order turns", flush=True)
    score_batch()
    if len(reasoning) != len(wanted) or audit["parsed_chart_label_differences"]:
        raise ValueError("Archived reasoning or the doctor's proposal does not reproduce the original order record")
    if item_path is not None:
        item_path.parent.mkdir(parents=True, exist_ok=True)
        with item_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["pmcid", "turn", "test_category", "in_doctor_proposal", "closed", "observed_result", *options])
            writer.writerows(item_rows)
    if per_case_path is not None:
        fields = ["turns", "selections", "hits", "outcomes_known_for_hits", "observed_new_among_hits"]
        if action_chooser:
            fields += ["eligible_doctor_items", "max_hits_with_cap"]
        per_case_path.parent.mkdir(parents=True, exist_ok=True)
        with per_case_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["pmcid", "router", *fields])
            for case in sorted(ep["meta"]["pmcid"] for ep in episodes):
                for model in options:
                    writer.writerow([case, model, *(per_case[case,model][f] for f in fields)])
    if action_chooser:
        audit["serving_cases_checked"] = len(checked_cases)
    info = {"cohort_cases":len(episodes),"full_test_frozen":selected is None,"cases_with_orders":{k:len(v) for k,v in people.items()},
            "eligible_executed_test_turns":len(wanted),"with_matched_original_reasoning":len(reasoning),
            "validation":dict(audit),"groups":counters}
    if action_chooser:
        info.update(checkpoint_sha256=action_chooser.sha256, parent_sha256=parent_checksum, action_parent=action_parent,
                    test_threshold=action_chooser.policy.cfg["test_threshold"], checked_raw_actions=len(bodies))
    if comparator:
        info.update(mimic_comparator_sha256=comparator.sha256, mimic_parent_sha256=chooser.sha256,
                    mimic_test_threshold=comparator.policy.cfg["test_threshold"])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.out,info)
    print(json.dumps(info),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("package","models","a4","orders","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--case-ids", type=Path, help="Score only the archived cases listed in this file, one ID per line")
    p.add_argument("--per-case", type=Path, help="Write the counts for each case and router to CSV")
    p.add_argument("--doctor-action-model", type=Path, help="Also replay the readout that sees the original action")
    p.add_argument("--action-parent", choices=("mimic", "released_a4"), default="mimic")
    p.add_argument("--mimic-comparator", type=Path, help="Replay the other frozen action readout in the same A4 run")
    p.add_argument("--progress-every", type=int, default=0, help="Report progress after this many cases")
    p.add_argument("--choice-audit", type=Path, help="Write selected categories, proposal matches and logged result status")
    params=p.parse_args()
    params.package=params.package.resolve()
    run(params)
