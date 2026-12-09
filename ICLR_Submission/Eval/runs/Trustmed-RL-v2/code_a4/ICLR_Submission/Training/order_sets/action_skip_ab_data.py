"""Prepare genuine no-RSI medium scores for a patient-matched action and Skip experiment."""
import argparse

import numpy as np
import torch

from decision_context import digest
from doctor_action_data import OUT as ACTION_DATA
from evaluate_catalog_descriptions import STATE
from experiment import OrderSetAgent
from rlcd_data import save_pt
from rlcd_model import marginal
from rlcd_refine_heads import load_pt
from rlcd_refinement import calibrated, to_margin
from rsi_policy import empty_policy
from skip_comparison_control import CONTROL
from skip_order_data import DATA, ROOT, read, records
from train_precision_rsi import MODEL as RSI_BASE, load_group


OUT = ROOT / "analysis/order_tools_action_skip_rsi_ab_20261206"
WORK = OUT / "scores"
SELECTION = OUT / "selection.json"


def score_file(group):
    return WORK / (group + "_without_rsi.pt")


def bypass_rsi(ck):
    """Switch off the three learned corrections in a freshly loaded RSI checkpoint."""
    stage = ck["original"]
    stage["parent"]["config"]["rsi_policy"] = empty_policy()
    stage["config"]["rules"] = []
    stage["config"].pop("precision_rsi")
    return ck


@torch.inference_mode()
def prepare(groups):
    frozen = read(CONTROL.parent/"no_rsi_selection.json")["checkpoint_sha256"]
    assert digest(CONTROL) == frozen
    WORK.mkdir(parents=True, exist_ok=True)
    model = OrderSetAgent(CONTROL, "cpu", clinical_catalog=True).tool_policy.intent
    assert not model.cfg["rules"] and "precision_rsi" not in model.cfg
    up = model.encoder.cfg["rsi_policy"]
    assert not up["rules"] and not any(up["shared"])
    switch = None
    for group in groups:
        validation = group.startswith("rl_validation")
        if validation and not (SELECTION.is_file() and (OUT/"joint_selection.json").is_file()):
            raise ValueError("Freeze both arms before preparing validation scores.")
        if validation and switch is None:
            from skip_order_guard import GuardOrderAgent
            switch = GuardOrderAgent(bypass_rsi(load_pt(RSI_BASE)), "cpu").intent
            assert torch.equal(switch.encoder.tool_text_vectors, model.encoder.tool_text_vectors)
            assert all(torch.equal(v, model.encoder.base.state_dict()[k]) for k,v in switch.encoder.base.state_dict().items())
            for k in ("actions", "tools", "legacy_arguments", "context_weight", "rsi_origin_threshold", "rsi_policy"):
                assert switch.encoder.cfg[k] == model.encoder.cfg[k]
        pack = load_group(group)
        dest = score_file(group)
        if dest.is_file():
            cached = load_pt(dest)
            if ((cached["checkpoint_sha256"], cached["data_sha256"], cached["row_id"]) == (frozen, pack["data_sha256"], pack["row_id"])
                and (not validation or cached.get("switch_source_sha256") == digest(RSI_BASE))):
                continue
        states = [{**{k: r[k] for k in STATE}, "row_id": r["row_id"]} for r in records(DATA/(group+".jsonl"))
                  if r["complete"] and (group != "calibration" or r["origin"]["source"] == "RL")]
        assert pack["row_id"] == [r.pop("row_id") for r in states]
        chunks, switched = [], []
        for start in range(0, len(states), 96):
            batch = model.encoder.batch(states[start:start+96])
            z, pi = model.net(batch)
            chunks.append(calibrated(to_margin(marginal(z, pi)), model.cfg["affine"]))
            if validation:
                z, pi = switch.net(batch)
                switched.append(calibrated(to_margin(marginal(z, pi)), switch.cfg["affine"]))
            if start and start % 4032 == 0:
                print(group, start, "/", len(states), flush=True)
        p = torch.cat(chunks)
        p[~pack["present"]] = 0
        for i in np.linspace(0, len(states)-1, 7, dtype=int):
            torch.testing.assert_close(p[i], model.probabilities(states[i]), rtol=.0001, atol=.00003)
        cache = {"checkpoint_sha256": frozen, "data_sha256": pack["data_sha256"], "row_id": pack["row_id"], "p": p}
        if validation:
            q = torch.cat(switched)
            q[~pack["present"]] = 0
            for i in np.linspace(0, len(states)-1, 7, dtype=int):
                torch.testing.assert_close(q[i], switch.probabilities(states[i]), rtol=.0001, atol=.00003)
            cache.update(switch_source_sha256=digest(RSI_BASE), switch_off=q)
        save_pt(dest, cache)
        print("Verified scores", group, len(p), flush=True)


def proposal_rows(group, pack):
    path = ACTION_DATA / (group + "_actions.jsonl")
    inventory = read(ACTION_DATA / (group + "_sources.json"))
    assert digest(path) == inventory["rows_sha256"] and pack["data_sha256"] == inventory["input_sha256"]
    rows = list(records(path))
    assert [(r["row_id"], r["pmcid"], r["turn"]) for r in rows] == list(zip(pack["row_id"], pack["pmcid"], pack["turn"]))
    return rows, inventory["rows_sha256"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=("train", "calibration", "rl_validation", "rl_validation_extended"))
    torch.set_num_threads(3)
    prepare(parser.parse_args().groups)
