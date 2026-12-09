"""Recover ordered pilot validation IDs and run the first, single-action selector on public prefixes."""
import json
import sys
from collections import Counter, defaultdict
from itertools import islice

import numpy as np
import torch

from all_model_outcomes import ANALYSIS, GROUPS, OUT
from reasoning_labels import PlanLabels
from skip_order_data import ROOT, read, records, write
from tool_catalog import PE, named_tests


def unfiltered():
    path = ANALYSIS/"order_tools_reasoning_20261203"
    label = PlanLabels(read(path/"tool_catalog.json"), named_tests())
    # Before the inline-action filter was added, both deduplication and labeling used the raw reasoning.
    label.text = lambda text: text
    saved = read(path/"pilot_before_inline_filter/dataset_summary.json")
    actions = read(path/"actions.json")
    columns = {a:i for i,a in enumerate(actions)}
    archive = path/"pilot_before_inline_filter/models"
    ids, seen = {}, set()
    for group in GROUPS:
        keys = []
        targets, complete = [], []
        counts, positives = Counter(), Counter()
        for r in records(path/"reasonings"/(group+".jsonl")):
            raw = r["reasoning"]
            if raw in seen:
                continue
            seen.add(raw)
            y = label(raw)
            if y is None:
                continue
            keys.append(r["row_id"])
            targets.append([columns[a] for a in y["target"]])
            complete.append(y["complete"])
            counts["complete" if y["complete"] else "partial"] += 1
            counts["empty"] += not y["target"]
            counts["multi"] += len(y["target"]) > 1
            positives.update(y["target"])
        s = saved[group]
        assert len(keys) == s["counts"]["rows"] and all(s["counts"][k] == v for k,v in counts.items()), (group, counts, len(keys))
        assert positives == Counter(s["per_category_positive_rows"])
        truth = np.zeros((len(keys),len(actions)),bool)
        for i,cols in enumerate(targets):
            truth[i,cols] = True
        mask = np.array(complete)
        for file in archive.glob("*_scores.npz"):
            report = read(file.with_name(file.name.replace("_scores.npz","_metrics.json")))
            with np.load(file) as z:
                for k, variant in report["variants"].items():
                    p = z[k+"_"+group][mask] >= variant["threshold"]
                    expected = variant["evaluation"][group]["complete"]
                    assert np.isclose((p == truth[mask]).all(1).mean(),expected["exact_set"])
                    assert np.isclose((p & truth[mask]).sum()/p.sum(),expected["micro_precision"])
        ids[group] = keys
    write(OUT/"pilot_ids.json", ids)


def single():
    directory = ANALYSIS/"order_agent_20261203"
    sys.path.insert(0,str(ROOT/"ICLR_Submission/Training/order_agent"))
    from order_agent import OrderAgent
    from train import Menu
    menu, agent = Menu(), OrderAgent(directory/"order_agent.pt")
    blocked = {r["pmcid"] for r in records(directory/"pilot_training_examples.jsonl")
               if r["split"] in ("train","calibration")}
    wanted = defaultdict(lambda:defaultdict(dict))
    for r in records(OUT/"turn_evidence.jsonl"):
        if r["pmcid"] not in blocked:
            o = r["origin"]
            wanted[o["episode_file"]][o["episode_line"]][r["turn"]] = r["row_id"]
    out = {}
    for file, lines in wanted.items():
        with (ROOT/file).open(encoding="utf-8") as f:
            for num, line in enumerate(islice(f,max(lines)),1):
                if num not in lines:
                    continue
                ep = json.loads(line)
                history, prior = [ep["opening"].get("answer","")], []
                for t in ep["turns"]:
                    verb = t.get("verb")
                    if t["turn"] in lines[num]:
                        state = {"reasoning":t["think"], "history":"\n".join(history), "workup":prior}
                        result = agent.choose(state, category_only=True)
                        picks = result["payload"]
                        out[lines[num][t["turn"]]] = (picks if result["verb"] == "order_tests" else
                            [PE+x for x in picks] if result["verb"] == "physical_examination" else [])
                    if verb == "ask":
                        history.extend([str(t.get("payload","")), (t.get("patient") or {}).get("answer","")])
                    elif verb in ("order_tests","physical_examination"):
                        prior.append(menu.release(t))
                    elif t.get("observation") and t["phase"]=="workup":
                        prior.append({"result":t["observation"]})
        print("Replayed single selector", file, flush=True)
    assert len(out) == sum(len(turns) for lines in wanted.values() for turns in lines.values())
    write(OUT/"single_action_predictions.json", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "ids":
        unfiltered()
    elif sys.argv[1] == "single":
        single()
