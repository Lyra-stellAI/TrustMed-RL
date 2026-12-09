"""Fit a local intent correction on patient-held-out predictions, then evaluate the locked checkpoint."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from audit_semantic_router import language_probe
from decision_context import digest
from experiment import OrderSetAgent, read_json, write_json
from reasoning_labels import PlanLabels
from report_context_gru import paired_f1
from rlcd_data import OUT as RLCD, save_pt
from rlcd_evaluate import paired_brier
from rlcd_model import marginal
from rlcd_refinement import MediumSelector
from rlcd_train import budget_cut
from rsi_feedback import ROOT, run_lock
from semantic_crossfit import aligned_logits
from semantic_mention import MentionReadout, adjust, components, mention_pairs, pair_input
from semantic_router import SemanticOrderAgent, intent_probability
from semantic_states import episode_states
from semantic_supervision import targets
from skip_order_data import DATA, SOURCE, LedgerMapper, records
from skip_order_features import partition
from tool_catalog import PE, named_tests
from train_semantic_router import VALIDATION, encode_rows, held_out, indexed, load_training, metrics, predict


RUN = ROOT/"analysis/order_tools_semantic_recovery_20261207"
PREVIOUS = ROOT/"analysis/order_tools_semantic_20261207"
SFT = ROOT/"ICLR_Submission/split/sft_v1"
CHECKPOINT = "A4_mention.pt"


def f1(p, y, threshold):
    pred, truth = p >= threshold, y.bool()
    return 2*int((pred & truth).sum())/max(1, int(pred.sum()+truth.sum()))


def select_setting(probabilities, y, groups, budget, reference_cut):
    fit, cut, promote = (groups == g for g in ("probability", "threshold", "promotion"))
    if not (fit.any() and promote.any() and cut.sum() == budget["turns"]):
        raise ValueError("Incomplete development partitions for the reference budget")
    brier = lambda p, mask: (p[mask].double()-y[mask]).square().mean().item()
    ranking = {a: brier(p, fit) for a,p in probabilities.items()}
    weight = min(ranking, key=lambda a: (ranking[a], a))
    ref = probabilities[0.]
    candidate = probabilities[weight]
    point = budget_cut(candidate[cut], y[cut], budget["orders_cap"], budget["extra_orders_cap"]) if weight else None
    threshold = point["threshold"] if point else reference_cut
    old = {"brier": brier(ref, promote), "micro_f1": f1(ref[promote], y[promote], reference_cut)}
    new = {"brier": brier(candidate, promote), "micro_f1": f1(candidate[promote], y[promote], threshold)}
    passed = bool(weight and new["brier"] < old["brier"] and new["micro_f1"] >= old["micro_f1"])
    return {"probability_fit_brier": ranking, "fitted_weight": weight, "candidate_budget_point": point,
            "reference_promotion": old, "candidate_promotion": new, "promoted": passed,
            "weight": weight if passed else 0., "threshold": threshold if passed else reference_cut}


@torch.no_grad()
def training_pairs(rows, raw, policy, reference, refcfg, annotations, *, feature_batch=None):
    parts = {k: [] for k in ("features", "column", "reference", "target")}
    actions = refcfg["actions"]
    index = {a:j for j,a in enumerate(actions)}
    for i in range(0, len(rows), 128):
        chunk = rows[i:i+128]
        texts = [r["reasoning"] for r in chunk]
        b = (policy.encoder.batch(chunk, raw[i:i+len(chunk)]) if feature_batch is None
             else feature_batch(i, i+len(chunk)))
        ix, col, ctx = mention_pairs(texts, policy.encoder.terms)
        y = targets(chunk, annotations, actions)["intent"]
        for k,row in enumerate(chunk):
            if not row["intent_complete"]:
                reviewed = annotations.get(row["row_id"], {}).get("intent", {})
                keep = [index[a] for a,v in reviewed.items() if v and (v.get("gold") is not None or v.get("teacher") is not None)]
                omit = torch.ones(len(actions), dtype=torch.bool)
                omit[keep] = False
                y[k, omit] = torch.nan
        known = y[ix,col].isfinite()
        if not known.any():
            continue
        ix, col, ctx = ix[known], col[known], ctx[known]
        z, lp = reference(b)
        p = intent_probability(marginal(z, lp), texts, refcfg)
        parts["features"].append(pair_input(policy.net(b), ix, col, ctx))
        parts["column"].append(col)
        parts["reference"].append(torch.logit(p[ix,col].clamp(1e-7,1-1e-7)))
        parts["target"].append(y[ix,col])
        if i and i % 4096 == 0:
            print(f"Encoded named candidates in {i:,} of {len(rows):,} turns", flush=True)
    return {k:torch.cat(v) for k,v in parts.items()}


def fit_readout(data, n_actions, design, slope, *, brier_weight=0.5):
    torch.manual_seed(design["mention_seed"])
    head = MentionReadout(n_actions)
    opt = torch.optim.AdamW(head.parameters(), lr=design["mention_lr"], weight_decay=.005)
    gen = torch.Generator().manual_seed(design["mention_seed"])
    losses = []
    for _ in range(design["mention_epochs"]):
        total = 0.
        for ix in torch.randperm(len(data["column"]), generator=gen).split(design["mention_batch_size"]):
            delta = head(data["features"][ix], data["column"][ix])
            z = data["reference"][ix] + slope*delta
            y = data["target"][ix]
            loss = F.binary_cross_entropy_with_logits(z, y) + brier_weight*(z.sigmoid()-y).square().mean()
            loss = loss + design["mention_l2_penalty"]*delta.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()*len(ix)
        losses.append(total/len(data["column"]))
    return head.eval(), losses


@torch.inference_mode()
def development_predictions(rows, policy, reference, head, cfg, weights):
    scores = {a: [] for a in weights}
    for i in range(0, len(rows), 128):
        chunk = rows[i:i+128]
        texts = [policy.encoder.clinical.clean.reasoning(r["reasoning"]) for r in chunk]
        b = policy.encoder.batch(chunk)
        raw, ix, col, delta, _, _ = components(reference, head, b, policy.net(b), texts, policy.encoder.terms)
        for w in weights:
            scores[w].append(intent_probability(adjust(raw, ix, col, delta, w), texts, cfg))
    return {w: torch.cat(p) for w,p in scores.items()}


def fit(args, design):
    ref_path = ROOT/design["reference"]
    ref = torch.load(ref_path, weights_only=True, map_location="cpu")
    a4_path = args.run/"crossfit/A4.pt"
    ck = torch.load(a4_path, weights_only=True, map_location="cpu")
    protocol = read_json(args.run/"crossfit/protocol.json")
    oof = args.run/"parent_oof.npz"
    ann_path = args.previous/"teacher_annotations.jsonl"
    visit_paths = [args.previous/f"round1_seed{k}.jsonl" for k in (1,2)]
    stamp = {"design":digest(args.run/"design.json"), "reference":digest(ref_path), "semantic":digest(a4_path),
             "oof":digest(oof), "train":digest(args.data/"train.jsonl"), "calibration":digest(args.data/"calibration.jsonl"),
             "annotations":digest(ann_path), "visits":[digest(p) for p in visit_paths]}
    if (stamp["oof"] != protocol["parent_oof_sha256"] or stamp["reference"] != protocol["reference_sha256"] or
            stamp["train"] != protocol["inputs"]["train"] or stamp["calibration"] != protocol["inputs"]["calibration"] or
            [stamp["annotations"]] != protocol["annotations_sha256"] or stamp["visits"] != protocol["visited_sha256"]):
        raise ValueError("The fitted A4 and its locked inputs differ")
    receipt = args.out/"selection.json"
    if receipt.exists():
        old = read_json(receipt)
        if old["inputs"] != stamp or digest(args.out/CHECKPOINT) != old["checkpoint_sha256"]:
            raise ValueError("Changed recovery inputs or weights. Use a separate output directory.")
        print("Reused frozen mention checkpoint", flush=True)
        return
    cfg = ref["config"]
    policy = SemanticOrderAgent(ck, "cpu")
    reference = MediumSelector(len(cfg["actions"])).eval()
    reference.load_state_dict(ref["state_dict"])
    base, extra, seen, _, ann = load_training(args.data, indexed([ann_path], annotations=True), indexed(visit_paths),
                                               policy.encoder.clinical.clean, cfg["tools"], None)
    rows = [r for r in base+extra if r["intent_complete"] or ann.get(r["row_id"], {}).get("intent")]
    raw = aligned_logits(oof, rows, cfg["actions"], stamp["reference"], stamp["train"])
    print(f"Fitting the local correction on {len(rows):,} eligible archive and visited turns", flush=True)
    data = training_pairs(rows, raw, policy, reference, cfg, ann)
    head, losses = fit_readout(data, len(cfg["actions"]), design, cfg["affine"]["slope"])
    cal, cases = held_out(args.data, "calibration")
    if cases & seen:
        raise ValueError("Training and development patients overlap")
    weights = design["residual_weights"]
    scored = development_predictions(cal, policy, reference, head, cfg, weights)
    groups = np.asarray([partition(r, "calibration") for r in cal])
    partition_cases = [{r["pmcid"] for r,g in zip(cal,groups) if g==p} for p in np.unique(groups)]
    if any(x & y for i,x in enumerate(partition_cases) for y in partition_cases[:i]):
        raise ValueError("Overlapping development partitions")
    y = targets(cal, {}, cfg["actions"])["intent"]
    chosen = select_setting(scored, y, groups, read_json(RLCD/"selection.json")["threshold_fit"], cfg["threshold"])
    updated = {**ck["config"], "arm":"A4_mention", "mention_weight":chosen["weight"], "threshold":chosen["threshold"],
               "rules":cfg["rules"], "affine":cfg["affine"]}
    count = sum(p.numel() for net in (policy.encoder.base, policy.net, reference, head) for p in net.parameters())
    if count >= 1_000_000:
        raise ValueError("Exceeded the decision model parameter budget")
    save_pt(args.out/CHECKPOINT, {**ck,"config":updated,"intent_reference":reference.state_dict(),"mention_state":head.state_dict()})
    write_json(receipt, {"inputs":stamp, "params":count, "turns":len(rows), "named_known_pairs":len(data["target"]),
                         "loss":losses, "selection":chosen, "checkpoint_sha256":digest(args.out/CHECKPOINT)})
    print("Locked", chosen, flush=True)


def sft_validation(policy, excluded):
    patients = set(read_json(SFT/"split_manifest.json")["val_pmcids"])
    frozen = set((SFT.parent/"test_pmcids.FROZEN.txt").read_text(encoding="utf-8-sig").split())
    if patients & (excluded | frozen):
        raise ValueError("Independent SFT cases overlap a previous split")
    clean = policy.encoder.clinical.clean
    mapper = LedgerMapper(policy.catalog)
    labeler = PlanLabels(policy.catalog, named_tests())
    rows, seen_states = [], set()
    for path in sorted((SFT/"records").glob("kept_*.jsonl")):
        for line, ep in enumerate(records(path), 1):
            if ep["meta"]["pmcid"] not in patients:
                continue
            for row in episode_states(ep, f"sft_validation/{path.stem}/{line}", clean, mapper):
                if row["state_sha256"] in seen_states:
                    continue
                seen_states.add(row["state_sha256"])
                label = labeler(row["reasoning"]) or {}
                if label.get("complete") or label.get("target"):
                    rows.append({**row,"intent_complete":label["complete"],"intent_target":label["target"]})
    return rows, patients


def reviewed_validation(policy):
    """Restore the decision-time ledger without using the simulator action as the reviewed target."""
    review = {r["row_id"]:r for r in records(SOURCE/"reasoning_review.jsonl")}
    byfile = defaultdict(lambda: defaultdict(list))
    for row in records(ROOT/"analysis/order_tools_reasoning_20261203/reasonings/rl_validation.jsonl"):
        rid = row["row_id"]
        if rid in review:
            orig = row["origin"]
            byfile[orig["episode_file"]][orig["episode_line"]].append(rid)
    mapper, rows = LedgerMapper(policy.catalog), []
    for file, lines in byfile.items():
        with (ROOT/file).open("rb") as src:
            for n, buf in enumerate(src,1):
                if n not in lines:
                    continue
                ep = json.loads(buf)
                selected = [review[rid] for rid in lines[n]]
                ledger = mapper.ledger(ep["turns"], {r["turn"] for r in selected})
                for r in selected:
                    if r["pmcid"] != ep["meta"]["pmcid"]:
                        raise ValueError("Reviewed article and episode disagree")
                    rows.append({**r,"prior_orders":ledger[r["turn"]][0],
                                 "intent_complete":r["complete"],"intent_target":r["target"]})
                if n == max(lines):
                    break
    if len(rows) != len(review):
        raise ValueError("A reviewed turn lacks its recorded history")
    return rows


def evaluate(args, design):
    receipt = read_json(args.out/"selection.json")
    if receipt["checkpoint_sha256"] != digest(args.out/CHECKPOINT) or receipt["inputs"]["design"] != digest(args.run/"design.json"):
        raise ValueError("The evaluation requires a frozen selection")
    paths = {"A0_73": ROOT/design["reference"], "A0_41": ROOT/design["secondary_reference"],
             "A4_previous": ROOT/design["previous_candidate"], "A4_oof": args.run/"crossfit/A4.pt",
             "A4_mention": args.out/CHECKPOINT}
    if digest(paths["A0_73"]) != receipt["inputs"]["reference"] or digest(paths["A4_oof"]) != receipt["inputs"]["semantic"]:
        raise ValueError("The comparator differs from the locked model")
    split_hashes = {g:digest(args.data/(g+".jsonl")) for g in ("train","calibration",*VALIDATION)}
    if split_hashes != read_json(args.run/"crossfit/protocol.json")["inputs"]:
        raise ValueError("A development or validation data file changed since fitting")
    cks = {k:torch.load(v,weights_only=True,map_location="cpu") for k,v in paths.items()}
    parent = cks["A0_73"]["parent"]
    for ck in cks.values():
        other = ck["parent"]
        if (other["config"] != parent["config"] or not torch.equal(other["tool_vectors"],parent["tool_vectors"]) or
                any(not torch.equal(v,other["state_dict"][k]) for k,v in parent["state_dict"].items())):
            raise ValueError("This comparison requires the same frozen PairHead and catalog")
    agents = {k:OrderSetAgent(p,"cpu") for k,p in paths.items()}
    operating = receipt["selection"]
    if not operating["promoted"] and operating["fitted_weight"]:
        provisional = OrderSetAgent(paths["A4_mention"],"cpu")
        provisional.cfg["mention_weight"] = operating["fitted_weight"]
        provisional.cfg["threshold"] = operating["candidate_budget_point"]["threshold"]
        agents["A4_mention_unpromoted"] = provisional
    policy = agents["A4_mention"].tool_policy
    excluded = {r["pmcid"] for g in ("train","calibration") for r in records(args.data/(g+".jsonl"))}
    cohorts = {}
    for g in VALIDATION:
        rows, cases = held_out(args.data,g)
        if excluded & cases:
            raise ValueError(f"Overlap for {g}")
        cohorts[g] = rows
        excluded.update(cases)
    cohorts["sft_validation"], sft_ids = sft_validation(policy, excluded)
    cohorts["reasoning_review"] = reviewed_validation(policy)
    if not {r["pmcid"] for r in cohorts["reasoning_review"]} <= {r["pmcid"] for r in cohorts["rl_validation"]}:
        raise ValueError("Unexpected provenance for the separate reviewed-label audit")
    result = {"checkpoints":{k:digest(p) for k,p in paths.items()}, "sft_manifest_cases":len(sft_ids),
              "split_sha256":split_hashes, "sft_manifest_sha256":digest(SFT/"split_manifest.json"),
              "review_sha256":digest(SOURCE/"reasoning_review.jsonl"), "cohorts":{}}
    for g, rows in cohorts.items():
        features = encode_rows(rows,policy.encoder)
        texts = [policy.encoder.clinical.clean.reasoning(r["reasoning"]) for r in rows]
        complete = np.array([r["intent_complete"] for r in rows])
        cases = np.array([r["pmcid"] for r in rows])[complete]
        truth = targets(rows,{},policy.cfg["actions"])["intent"][complete].bool().numpy()
        scores, summary = {}, {}
        for name,agent in agents.items():
            runner = agent.tool_policy
            raw = (predict(runner.net,features,"cpu",baseline=True)["intent"] if name.startswith("A0")
                   else runner.raw_intent_scores(features,texts))
            p = intent_probability(raw,texts,agent.cfg)
            summary[name] = metrics(p,rows,agent.cfg["actions"],agent.cfg["threshold"])
            scores[name] = p[complete].numpy()
            exam = np.array([a.startswith(PE) for a in agent.cfg["actions"]])
            families = {}
            for family, cols in (("tests", ~exam), ("physical_examinations", exam)):
                sel = scores[name][:,cols] >= agent.cfg["threshold"]
                target = truth[:,cols]
                hits = int((sel & target).sum())
                families[family] = {"micro_f1":2*hits/max(1,int(sel.sum()+target.sum())),
                                    "fp":int(sel.sum())-hits, "fn":int(target.sum())-hits}
            summary[name]["by_family"] = families
        pairs = {}
        for left,right in (("A4_oof","A4_previous"),("A4_oof","A0_73"),("A4_mention","A0_73"),("A4_mention","A0_41")):
            l, r = scores[left],scores[right]
            a, b = l >= agents[left].cfg["threshold"], r >= agents[right].cfg["threshold"]
            comparison = {
                "brier": paired_brier(truth,l,r,cases), "micro_f1_ci95": paired_f1(truth,a,b,cases),
                "predictions_corrected": int(((b!=truth)&(a==truth)).sum()),
                "new_errors": int(((b==truth)&(a!=truth)).sum())}
            if left == "A4_mention":
                reference_cut = agents[right].cfg["threshold"]
                same_cut = l >= reference_cut
                comparison["candidate_at_reference_cutoff"] = {
                    "threshold": reference_cut,
                    "micro_f1": 2*int((same_cut & truth).sum())/max(1,int(same_cut.sum()+truth.sum())),
                    "fp": int((same_cut & ~truth).sum()), "fn": int((~same_cut & truth).sum())}
            pairs[left+"_minus_"+right] = comparison
        result["cohorts"][g] = {"all_labelled_turns":len(rows), "metrics":summary, "paired":pairs}
        print(g, {k:round(v["micro_f1"],5) for k,v in summary.items()}, flush=True)
    result["mri_probes"] = {k:language_probe(a) for k,a in agents.items()}
    write_json(args.out/"results.json",result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("fit","evaluate"))
    cli.add_argument("--run",type=Path,default=RUN)
    cli.add_argument("--previous",type=Path,default=PREVIOUS)
    cli.add_argument("--data",type=Path,default=DATA)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--threads",type=int,default=4)
    args = cli.parse_args()
    args.out = args.out or args.run/"mention"
    torch.set_num_threads(args.threads)
    with run_lock(args.out):
        design = read_json(args.run/"design.json")
        (fit if args.command=="fit" else evaluate)(args,design)
