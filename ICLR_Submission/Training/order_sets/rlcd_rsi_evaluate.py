"""One-way evaluation of the frozen RLCD capacity and self-improvement experiment."""
import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent, evaluate, read_json, write_json
from report_context_gru import paired_f1
from rlcd_data import DATA, OUT as PRIOR, encode_rows, read_rows
from rlcd_evaluate import calibration_scores, paired_brier
from rlcd_model import EvidenceEncoder, affine
from rlcd_refine_heads import OUT, PRIMARY, SEEDS, SIZES, load_pt
from rlcd_refinement import add_rules, calibrated, selector, to_margin
from rlcd_train import predict
from rsi_evaluate import cases_in
from rsi_feedback import run_lock
from rsi_learning import PhraseIndex
from tool_catalog import tool_calls


def measure(prob, raw, y, complete, threshold, actions, top):
    yy = y[complete].numpy()
    p = prob[complete].numpy()
    selected = p >= threshold
    result = evaluate(prob, y, complete, threshold, actions)
    result.update(threshold=threshold, all_tools=calibration_scores(p, yy),
                  raw_all_tools=calibration_scores(raw[complete].numpy(), yy),
                  fixed_top5=calibration_scores(np.take_along_axis(p, top, 1), np.take_along_axis(yy, top, 1)),
                  selected=calibration_scores(p[selected], yy[selected]) if selected.any() else None)
    return result


def validate():
    frozen = read_json(OUT / "selection.json")
    old = read_json(PRIOR / "selection.json")
    inputs = old["inputs"]["data"]
    prep = read_json(OUT / "heads.json")
    if (digest(OUT / "heads.json") != frozen["inputs"]["heads"] or digest(PRIOR / "selection.json") != prep["inputs"]["prior"]
            or any(digest(OUT / f) != h for f,h in frozen["round_ledgers"].items())):
        raise ValueError("The frozen run no longer matches its development audit.")
    weights = {}
    for key, rec in frozen["models"].items():
        path = OUT / rec["file"]
        if digest(path) != rec["sha256"]:
            raise ValueError(f"Weight checksum mismatch for {key}")
        weights[key] = load_pt(path)
    if digest(PRIOR / "models/rlcd.pt") != old["weights"]["models/rlcd.pt"]:
        raise ValueError("The previous release changed.")
    previous = load_pt(PRIOR / "models/rlcd.pt")
    old_cfg = previous["config"]
    actions, catalog = old_cfg["actions"], old_cfg["tools"]
    encoder = EvidenceEncoder(previous["parent"])
    files = read_json(DATA / "experiment_splits.json")["files"]
    dev = set()
    for g in ("train", "calibration"):
        if digest(DATA / files[g]) != inputs[g]:
            raise ValueError(f"Development split changed: {g}")
        dev.update(cases_in(DATA / files[g]))
    if digest(DATA / "tool_catalog.json") != inputs["catalog"]:
        raise ValueError("Catalog mismatch.")
    groups = ("rl_validation", "rl_validation_extended", "reasoning_review")
    ids = {g: cases_in(DATA / files[g]) for g in groups}
    if any(dev & s for s in ids.values()) or ids[groups[0]] & ids[groups[1]] or not ids[groups[2]] <= ids[groups[0]]:
        raise ValueError("Unexpected overlap between cases.")
    chosen = frozen["chosen"]
    primary = [k for k in weights if k.startswith(f"{PRIMARY}_")]
    serving = {k: OrderSetAgent(OUT / frozen["models"][k]["file"], "cpu") for k in primary}
    terms = {r["term"] for ck in weights.values() for r in ck["config"]["rules"]}
    result = {"selection_sha256":digest(OUT/"selection.json"),"groups":{},"serving_checks":[],
              "shared_parent_parameter_count":sum(v.numel() for v in previous["parent"]["state_dict"].values())}
    scores, examples = {}, {}
    with np.load(PRIOR / "scores.npz", allow_pickle=False) as previous_scores:
        for group in groups:
            rows = read_rows(group)
            data = encode_rows(rows, encoder)
            y, complete = data["y"], data["complete"]
            yy = y[complete].numpy()
            cases = np.asarray([r["pmcid"] for r in rows])[complete.numpy()]
            # This is the exact same fixed candidate pool used by the original RLCD evaluation.
            top = np.argsort(-data["parent"][complete].float().sigmoid().clamp(1e-7,1-1e-7).numpy(),
                             axis=1, kind="stable")[:, :5]
            idx = PhraseIndex([encoder.clinical.clean.reasoning(r["reasoning"]).strip() for r in rows], terms)
            ids_here = np.array([r["row_id"] for r in rows])
            np.testing.assert_array_equal(ids_here, previous_scores[group+"_ids"])
            scores[group+"_ids"] = ids_here
            metrics, probs, decisions = {}, {}, {}
            def record(key, raw, p, cut):
                metrics[key] = measure(p, raw, y, complete, cut, actions, top)
                if key in primary or key == "published":
                    probs[key] = p[complete].numpy()
                    decisions[key] = probs[key] >= cut
                    scores[group+"_"+key] = p.numpy()
            for seed in SEEDS:
                for size in SIZES:
                    stem = f"{seed}_{size}_"
                    base = weights[stem+"base"]
                    net = selector(size, len(actions))
                    net.load_state_dict(base["state_dict"])
                    p0 = predict(net, data, "cpu")[0]
                    margin = to_margin(p0)
                    if seed == PRIMARY and size == "small":
                        assert all(torch.equal(t, previous["state_dict"][k]) for k,t in net.state_dict().items())
                        pub_p = affine(p0, **old_cfg["affine"])
                        np.testing.assert_allclose(pub_p.numpy(), previous_scores[group+"_41_rlcd"], rtol=1e-5, atol=1e-6)
                        record("published", p0, pub_p, old_cfg["threshold"])
                    for kind in ("base", "rsi"):
                        key = stem + kind
                        cfg = weights[key]["config"]
                        assert all(torch.equal(base["state_dict"][k], t) for k,t in weights[key]["state_dict"].items())
                        m = add_rules(margin, idx, cfg["rules"], actions)
                        record(key, calibrated(m, {"slope":1.,"intercept":0.}), calibrated(m, cfg["affine"]), cfg["threshold"])
            pairings = [("small_rsi_vs_base", f"{PRIMARY}_small_rsi", f"{PRIMARY}_small_base"),
                        ("medium_rsi_vs_base", f"{PRIMARY}_medium_rsi", f"{PRIMARY}_medium_base"),
                        ("capacity_before_rsi", f"{PRIMARY}_medium_base", f"{PRIMARY}_small_base"),
                        ("capacity_after_rsi", f"{PRIMARY}_medium_rsi", f"{PRIMARY}_small_rsi"),
                        ("chosen_vs_published", chosen, "published")]
            paired = {label: {"brier":paired_brier(yy, probs[a], probs[b], cases),
                              "micro_f1_delta":metrics[a]["complete"]["micro_f1"]-metrics[b]["complete"]["micro_f1"],
                              "micro_f1_ci95":paired_f1(yy, decisions[a], decisions[b], cases)} for label,a,b in pairings}
            for key, agent in serving.items():
                p = scores[group+"_"+key]
                cut = agent.cfg["threshold"]
                pred = p >= cut
                tests = np.unique(np.r_[np.linspace(0,len(rows)-1,3,dtype=int),np.flatnonzero(pred.sum(1)>1)[:1],
                                        np.flatnonzero(pred.sum(1)==0)[:1]])
                for i in tests.tolist():
                    row = rows[i]
                    out = agent.choose(row)
                    got = np.array([out["order_probabilities"][a] for a in actions])
                    np.testing.assert_allclose(got, p[i], rtol=4e-4, atol=4e-5)
                    assert out["tool_calls"] == tool_calls([a for a,b in zip(actions,pred[i]) if b],catalog)
                    poison = dict(row,actual_action="hidden",target=[],tool_calls=["hidden"],
                                  prior_workup=[*row["prior_workup"],{"turn":row["turn"],"result":"future result"}],
                                  prior_history=[*row["prior_history"],{"turn":row["turn"]+1,"answer":"future answer"}])
                    assert out == agent.choose(poison)
                    result["serving_checks"].append([group, key, row["row_id"]])
            summary = {"cases":len(ids[group]),"rows":len(rows),"complete":int(complete.sum()),
                       "sha256":digest(DATA/files[group]),"models":metrics,"paired":paired}
            result["groups"][group] = summary
            if group == groups[0]:
                pred = decisions[chosen]
                perfect = (pred == yy).all(1)
                previous_exact = (decisions["published"] == yy).all(1)
                for title, mask in (("gained_exact",perfect & ~previous_exact),("lost_exact",~perfect & previous_exact)):
                    js = np.flatnonzero(mask)
                    if len(js):
                        i = np.flatnonzero(complete.numpy())[js[0]]
                        row, p = rows[i], scores[group+"_"+chosen][i]
                        top_ids = np.argsort(-p, kind="stable")[:8]
                        examples[title] = {**row, "cutoff":frozen["models"][chosen]["threshold"],
                                           "top_probabilities":{actions[j]:float(p[j]) for j in top_ids},
                                           "calls":serving[chosen].choose(row)["tool_calls"]}
            m = metrics[chosen]
            print(group, "frozen choice", chosen, "F1", m["complete"]["micro_f1"], "Brier",m["all_tools"]["brier"],flush=True)
    with (OUT/"scores.part").open("wb") as stream:
        np.savez_compressed(stream, **scores)
    (OUT/"scores.part").replace(OUT/"scores.npz")
    write_json(OUT/"metrics.json", result)
    write_json(OUT/"example_predictions.json", examples)
    from rlcd_rsi_report import write_report
    write_report(frozen, result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    with run_lock(OUT):
        validate()
