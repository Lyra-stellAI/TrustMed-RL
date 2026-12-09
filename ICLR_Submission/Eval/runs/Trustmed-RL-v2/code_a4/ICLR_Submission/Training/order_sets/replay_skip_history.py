"""Reconstruct archived Skip head ablations, seed predictions and rankings for the three-order limit."""
import numpy as np
import torch

from all_model_outcomes import GROUPS, OUT
from compare_skip_choices import CONTROL, MODEL, current_scores
from doctor_action_model import limit_orders
from evaluate_catalog_descriptions import CHECKPOINT, select_batches
from experiment import OrderSetAgent
from rlcd_refine_heads import load_pt
from rlcd_refinement import add_rules
from rsi_learning import PhraseIndex
from skip_order_data import DATA, ROOT, SKIP, read, records, write
from skip_order_evaluate import metrics
from skip_order_features import WORK
from skip_order_model import SkipSelector, calibrated_scores, decode, indices
from skip_order_train import cuts, margins, scope_data
from tool_catalog import PE
from train_precision_rsi import load_group, sigmoid


def replay():
    selected = read(DATA.parent/"selection.json")
    ablation = read(DATA.parent/"medium_joint_dedup_ablation.json")
    catalog = read(DATA.parent.parent/"order_tools_history_gru_20261204/actions.json")
    cases = {r["row_id"] for r in records(OUT/"turn_evidence.jsonl")}
    clinical = {k:OrderSetAgent(CHECKPOINT, "cpu", **kw) for k,kw in [
        ("clinical_l3",{"clinical_catalog":True}),("descriptions_only",{"descriptions_only":True})]}
    clinical["without_any_rsi"] = OrderSetAgent(CONTROL,"cpu",clinical_catalog=True)
    cfg = load_pt(MODEL)
    description_results = {}
    for group in GROUPS:
        data = load_pt(WORK/(group+".pt"))
        ids = np.array(data["row_id"])
        keep = np.array([rid in cases for rid in ids])
        packed = load_group(group)
        assert data["row_id"] == packed["row_id"] and catalog==packed["actions"]
        dest = {"ids":ids[keep], "actions":np.array(catalog), "seen":data["seen"].numpy()[keep]}
        ranks = {"base":sigmoid(packed["margin"].numpy())[keep],"rsi":current_scores(packed,cfg)[0][keep]}
        rows = [r for r in records(DATA/(group+".jsonl")) if r["complete"] and r["row_id"] in cases]
        assert dest["ids"].tolist() == [r["row_id"] for r in rows]
        for key, agent in clinical.items():
            ranks[key] = select_batches(agent, rows, dest["seen"], return_scores=True)
        for key,p in ranks.items():
            dest["rank_"+key] = np.argsort(np.argsort(-p,axis=1,kind="stable"),axis=1).astype(np.uint8)
        report = {}
        for size in ("medium","large"):
            for strategy, scopes in [("joint",("joint",)), ("split",("tests","exams"))]:
                arm = size+"_"+strategy
                winner = selected["models"][arm]["seed"]
                names = {s:[catalog[j] for j in indices(catalog,s)] for s in scopes}
                for seed_rec in selected["seed_comparisons"][arm]:
                    seed = seed_rec["seed"]
                    cut = cuts(seed_rec["thresholds"],scopes,names)
                    masks, probs = [], []
                    for scope in scopes:
                        j = indices(catalog,scope)
                        source = WORK/f"{size}_{scope}_{seed}.pt"
                        h = load_pt(source)["head"]
                        net = SkipSelector(size,len(j))
                        net.load_state_dict(h["state"])
                        ix = np.arange(len(ids))
                        def get(source_data):
                            scoped = scope_data(source_data,j,size)
                            m = margins(net,scoped,ix,"cpu")
                            ph = PhraseIndex(data["reasoning"],{r["term"] for r in h["rules"]})
                            m = add_rules(m,ph,h["rules"],names[scope]+[SKIP])
                            p = calibrated_scores(m,scoped["seen"],h)
                            return decode(p,cut[scope]),p[:,:-1]
                        pred,p = get(data)
                        masks.append(pred);probs.append(p)
                        if scope=="joint" and size=="medium" and seed==winner:
                            hidden,hp = get(dict(data,seen=torch.zeros_like(data["seen"])))
                            for label, mask in [("hidden_ledger",hidden),("output_filter_only",hidden & ~data["seen"].numpy())]:
                                expected = ablation["groups"][group]["conditions"][label]
                                check = metrics(mask,data["y"].numpy(),data["seen"].numpy(),np.array(data["kind"]),catalog)
                                assert all(check[k]==expected[k] for k in ("correct","extra","missed"))
                                dest[label] = mask[keep]
                                dest[label+"__top3"] = limit_orders(mask,hp)[keep]
                    p,mask = np.column_stack(probs),np.column_stack(masks)
                    stem = f"{arm}_{seed}"
                    restored = 0
                    if winner==seed:
                        ref = list(records(DATA.parent/(group+"_predictions.jsonl")))
                        assert [r["row_id"] for r in ref] == ids.tolist()
                        selected_mask = np.array([[a in r["predictions"][arm] for a in catalog] for r in ref])
                        with np.load(DATA.parent/"scores.npz") as archive:
                            np.testing.assert_array_equal(archive[group+"_ids"],ids)
                            saved_p = archive[group+"_"+arm]
                        different = mask != selected_mask
                        restored = int(different.sum())
                        if restored:
                            assert np.max(np.abs(saved_p[different] - p[different])) < .002
                        mask, p = selected_mask, saved_p
                        if strategy=="split":
                            for domain in scopes:
                                ix = indices(catalog,domain)
                                part = np.zeros_like(mask)
                                part[:,ix] = mask[:,ix]
                                dest[size+"_"+domain+"__top3"] = limit_orders(part,p)[keep]
                    dest[stem] = mask[keep]
                    dest[stem+"__top3"] = limit_orders(mask,p)[keep]
                    report[stem] = {"sources":[(WORK/f"{size}_{s}_{seed}.pt").relative_to(ROOT).as_posix() for s in scopes],
                                    "thresholds":seed_rec["thresholds"], "archived_decisions_restored":restored}
        path = OUT/(group+"_skip_history.npz")
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f,**dest)
        path.with_suffix(".part").replace(path)
        description_results[group] = report
        print("Replayed Skip seeds, rankings and ledger ablations",group,flush=True)
    write(OUT/"skip_history.json",description_results)


if __name__=="__main__":
    torch.set_num_threads(3)
    replay()
