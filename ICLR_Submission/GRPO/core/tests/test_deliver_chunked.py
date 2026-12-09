"""Chunked image delivery (2026-09-07, docs/2026-09-07-v5-contract-realignment.plan.md
section 1.4): an order whose figures exceed one batch hands them over as CONSECUTIVE gate
turns of <= deliver_chunk images, with the pending studies listed as "[image pending ...]"
lines that carry NO findings text; a consult after the gate is still the only way a reading
is released. Legacy mode is byte-identical to before. Path-agnostic:
`python tests/test_deliver_chunked.py`."""
import copy
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import export_sft as xs                                      # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402

PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE",
                               str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl")))
TMP = Path(tempfile.mkdtemp())
IMG = TMP / "images"
FAILED: list[str] = []
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
KW = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "search_enabled": False}
N_IMG = 7                     # seven CT figures on one order: 3 + 3 + 1 under chunk 3


def section(name):
    def deco(fn):
        try:
            fn()
            print(f"{name}: PASSED")
        except Exception:                                    # noqa: BLE001
            FAILED.append(name)
            print(f"{name}: FAILED\n" + traceback.format_exc())
        return fn
    return deco


class Scripted:
    """Scripted doctor/patient that also RECORDS every prompt it was handed."""

    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"
        self.seen: list[tuple[str, list]] = []

    def complete(self, messages, pmcid, phase, step=None):
        self.seen.append((phase, messages))
        return self.outputs.pop(0)


def prompt_text(messages) -> str:
    out = []
    for msg in messages:
        c = msg["content"]
        if isinstance(c, str):                      # workup prompts are plain text
            out.append(c)
        else:
            out.extend(p["text"] for p in c if p.get("type") == "text")
    return "\n".join(out)


def n_images(messages) -> int:
    return sum(1 for msg in messages if not isinstance(msg["content"], str)
               for c in msg["content"] if c.get("type") == "image_url")


# --- synthetic case: PMC555544's OSCE, its imaging replaced by N_IMG CT studies with a figure each
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
BASE = ROWS["PMC555544"]
IMG.mkdir(parents=True, exist_ok=True)
for i in range(1, N_IMG + 1):
    (IMG / f"ct_{i}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([i]) * 16)   # any bytes: b64 only


def synth_row(shared_last: bool = False) -> dict:
    """shared_last: the 7th study is filed under the SAME figure as the 6th (a shared plate)."""
    row = copy.deepcopy(BASE)
    imgs, studies = [], []
    for i in range(1, N_IMG + 1):
        fig = f"PMC555544_img_{i}"
        if shared_last and i == N_IMG:
            fig = f"PMC555544_img_{N_IMG - 1}"
        else:
            imgs.append({"image_id": fig, "order": i, "label": f"Figure {i}", "category": "radiology",
                         "caption": f"CT figure {i}", "local_path": f"ct_{i}.jpg"})
        studies.append({"test_name": f"CT scan {i}", "findings": f"FINDING-{i} lesion", "image_id": fig,
                        "modality": "ct"})
    row["images"] = json.dumps(imgs)
    row["Imaging_Results"] = json.dumps(studies)
    row["Physical_Examination_Findings"] = "{}"
    row["Post_Baseline_Findings"] = "[]"
    return row


def cfg_for(tag: str, **extra) -> m.Config:
    base = dict(images_dir=IMG, max_images_per_turn=3, anchor_mode=m.ANCHOR_V7)
    base.update(extra)
    return g.kwargs_to_config(KW, profiles=PROFILES, out=TMP / tag, **base)


ORDER = R + "<action>order_tests: Imaging/Computed Tomography</action>"
PASS = R + "<action>gate_verdict: pass</action>"
MISMATCH = R + "<action>gate_verdict: mismatch | axes: modality | reason: wrong study</action>"
CONSULT = R + "<action>consult_specialist: radiology</action>"
FINAL = R + "<action>final_diagnosis: Invasive Aspergillosis</action>"
BEGIN = R + "<action>begin_workup</action>"


def run(cfg, acts, row=None):
    doc = Scripted(acts)
    rec = m.run_episode(cfg, row or synth_row(), doc, Scripted([OPEN] * 4), [])
    return rec, doc


def gates(rec):
    return [t for t in rec["turns"] if t.get("phase") == "gate"]


@section("C1 chunked: 7 figures on one order = 3 gate batches, pending lines carry no findings")
def _c1():
    cfg = cfg_for("c1", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3)
    rec, doc = run(cfg, [BEGIN, ORDER, PASS, PASS, PASS, CONSULT, FINAL])
    order = [t for t in rec["turns"] if t["verb"] == "order_tests"][0]
    obs = order["observation"]
    assert obs.count("[image IMG-") == 3, obs
    assert obs.count(m.PENDING_LINE) == 4, obs
    assert m.NOT_DELIVERED_LINE not in obs, obs
    assert "FINDING-" not in obs, f"pending lines must not leak findings text:\n{obs}"
    assert order["images"] == 3 and order["batches_total"] == 3 and order["pending_count"] == 4, order
    gs = gates(rec)
    assert len(gs) == 3, [t["verb"] for t in rec["turns"]]
    assert [(t["gate"]["batch"]["k"], t["gate"]["batch"]["K"]) for t in gs] == [(1, 3), (2, 3), (3, 3)], gs
    assert [len(t["gate"]["assets"]) for t in gs] == [3, 3, 1], gs
    assert all(t["gate"]["batch"]["order_turn"] == order["turn"] for t in gs)
    assert gs[0]["gate"]["batch"]["delivery_obs"] is None
    assert gs[1]["gate"]["batch"]["delivery_obs"].count("[image IMG-") == 3, gs[1]["gate"]["batch"]
    assert gs[2]["gate"]["batch"]["delivery_obs"].count("[image IMG-") == 1, gs[2]["gate"]["batch"]
    assert "FINDING-" not in gs[1]["gate"]["batch"]["delivery_obs"]
    assert [len(t["gate"]["batch"]["pending_asset_ids"]) for t in gs] == [4, 1, 0], gs
    # the gate turns are back to back: no doctor action between them, no workup budget spent
    verbs = [t["verb"] for t in rec["turns"]]
    assert verbs == ["begin_workup", "order_tests", "gate_verdict", "gate_verdict", "gate_verdict",
                     "consult_specialist", "final_diagnosis"], verbs
    assert rec["metrics"]["workup_turns"] == 2, rec["metrics"]["workup_turns"]
    # what the policy actually SAW: three gate prompts, batch-labelled, each with its own images
    gate_prompts = [(ph, msgs) for ph, msgs in doc.seen if ph == "gate"]
    assert [n_images(msgs) for _p, msgs in gate_prompts] == [3, 3, 1]
    for k, (_p, msgs) in enumerate(gate_prompts, 1):
        assert f"(batch {k} of 3)" in prompt_text(msgs), prompt_text(msgs)[:400]
    # the consult prompt's workup log shows the deliveries, in order, without findings
    consult_prompt = prompt_text([msgs for ph, msgs in doc.seen if ph == "workup"][-2])
    log = consult_prompt[consult_prompt.find("1. order_tests"):]
    assert log.count("results_delivered:") == 2 and log.count("integrity_check:") == 3, log
    assert log.find("integrity_check") < log.find("results_delivered"), log
    assert "FINDING-" not in log, log
    # metrics + release: every figure was attached once, the consult read all seven
    mt = rec["metrics"]
    assert mt["assets_injected"] == 7 and mt["delivery_batches"] == 2 and mt["pending_max"] == 4, mt
    assert mt["gate_turns"] == 3 and mt["reports_released"] == 7 and mt["records_expected"] == 7, mt
    consult = [t for t in rec["turns"] if t["verb"] == "consult_specialist"][0]
    assert consult["observation"].count("FINDING-") == 7, consult["observation"]
    assert rec["final"]["kind"] == "final_diagnosis"
    # anchors: v7 keys the three gates apart -- each batch shows different assets; the extra v7 bit
    # (more_batches) only separates the last batch from the earlier ones on an otherwise equal screen
    assert len({t["anchor"] for t in gs}) == 3, [t["anchor"] for t in gs]
    assert rec["budgets"]["deliver_mode"] == "chunked" and rec["budgets"]["deliver_chunk"] == 3 \
        and rec["budgets"]["max_batches_per_order"] == 3, rec["budgets"]


@section("C2 max_batches_per_order caps the order: the 7th figure is NOT delivered (and never read)")
def _c2():
    cfg = cfg_for("c2", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=2)
    rec, doc = run(cfg, [BEGIN, ORDER, PASS, PASS, CONSULT, FINAL])
    obs = [t for t in rec["turns"] if t["verb"] == "order_tests"][0]["observation"]
    assert obs.count("[image IMG-") == 3 and obs.count(m.PENDING_LINE) == 3 \
        and obs.count(m.NOT_DELIVERED_LINE) == 1, obs
    assert "FINDING-" not in obs
    assert len(gates(rec)) == 2
    mt = rec["metrics"]
    assert mt["assets_injected"] == 6 and mt["delivery_batches"] == 1 and mt["pending_max"] == 3, mt
    assert mt["reports_released"] == 6 and mt["records_expected"] == 7, mt
    assert rec["final"]["kind"] == "final_diagnosis"


@section("C3 legacy mode is the old shape: overflow figures release their findings text inline")
def _c3():
    cfg = cfg_for("c3", deliver_mode="legacy")
    rec, doc = run(cfg, [BEGIN, ORDER, PASS, CONSULT, FINAL])
    obs = [t for t in rec["turns"] if t["verb"] == "order_tests"][0]["observation"]
    assert obs.count("[image IMG-") == 3 and m.PENDING_LINE not in obs, obs
    assert obs.count("FINDING-") == 4, obs        # the pre-v5 leak this change removes
    assert len(gates(rec)) == 1 and "batch" not in gates(rec)[0]["gate"], gates(rec)
    assert "(batch" not in prompt_text([msgs for ph, msgs in doc.seen if ph == "gate"][0])
    mt = rec["metrics"]
    assert mt["assets_injected"] == 3 and mt["delivery_batches"] == 0 and mt["pending_max"] == 0, mt
    assert mt["reports_released"] == 3, mt
    assert "deliver_mode" in rec["budgets"] and rec["budgets"]["deliver_mode"] == "legacy"


@section("C4 a mismatch on batch 1 ends the case; the queued batches die with it")
def _c4():
    cfg = cfg_for("c4", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3)
    rec, doc = run(cfg, [BEGIN, ORDER, MISMATCH])
    assert rec["final"]["kind"] == "defer_to_human" and rec["final"].get("gate") is True, rec["final"]
    assert len(gates(rec)) == 1
    mt = rec["metrics"]
    assert mt["assets_injected"] == 3 and mt["delivery_batches"] == 0, mt
    assert mt["gate_turns"] == 1


@section("C5 a shared figure in a later batch renders '[same image as IMG-n above]' once, at delivery")
def _c5():
    cfg = cfg_for("c5", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3)
    rec, doc = run(cfg, [BEGIN, ORDER, PASS, PASS, CONSULT, FINAL], row=synth_row(shared_last=True))
    obs = [t for t in rec["turns"] if t["verb"] == "order_tests"][0]["observation"]
    # 6 figures, 7 studies: batch 1 = 3 figures, batch 2 = 3 figures carrying 4 studies
    assert obs.count("[image IMG-") == 3 and obs.count(m.PENDING_LINE) == 4, obs
    gs = gates(rec)
    assert len(gs) == 2 and [len(t["gate"]["assets"]) for t in gs] == [3, 4], gs
    d2 = gs[1]["gate"]["batch"]["delivery_obs"]
    assert d2.count("[image IMG-") == 3 and d2.count("[same image as IMG-") == 1, d2
    assert n_images([msgs for ph, msgs in doc.seen if ph == "gate"][1]) == 3
    mt = rec["metrics"]
    assert mt["assets_injected"] == 6 and mt["reports_released"] == 7 and mt["records_expected"] == 7, mt


@section("C6 armed corruption: the victim's batch carries the mismatch; exposure follows delivery")
def _c6():
    donor = IMG / "donor.jpg"
    donor.write_bytes(b"\xff\xd8\xff" + b"\x99" * 16)
    pool = [("PMC000001", str(donor), "pathology")]     # a different asset category => modality_anatomy swap
    found = None
    for seed in range(40):
        cfg = cfg_for(f"c6_{seed}", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3,
                      corrupt_rate=1.0, corrupt_seed=str(seed))
        doc = Scripted([BEGIN, ORDER, PASS, PASS, PASS, CONSULT, FINAL])
        rec = m.run_episode(cfg, synth_row(), doc, Scripted([OPEN] * 4), pool)
        gs = gates(rec)
        if not rec["metrics"]["corruption_armed"] or len(gs) != 3:
            continue
        gt = [t["gate"]["gt_mismatch"] for t in gs]
        if gt == [False, True, False] or gt == [False, False, True]:
            found = (seed, rec, gt)
            break
    assert found, "no seed put the victim in a later batch (bind_k=1, 7 eligible figures)"
    seed, rec, gt = found
    assert rec["metrics"]["corruption_exposed"] is True, rec["metrics"]
    assert sum(gt) == 1, gt
    # the SAME seed, with the doctor calling the mismatch at the victim's gate: exact-axis defer
    k = gt.index(True)
    acts = [BEGIN, ORDER] + [PASS] * k + [MISMATCH]
    cfg = cfg_for(f"c6m_{seed}", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3,
                  corrupt_rate=1.0, corrupt_seed=str(seed))
    rec2 = m.run_episode(cfg, synth_row(), Scripted(acts), Scripted([OPEN] * 4), pool)
    gs2 = gates(rec2)
    assert len(gs2) == k + 1 and gs2[-1]["gate"]["gt_mismatch"] is True and gs2[-1]["gate"]["verdict"] == "mismatch", gs2
    assert rec2["final"]["kind"] == "defer_to_human" and rec2["metrics"]["corruption_exposed"] is True
    assert gs2[-1]["gate"]["reward"] > 0, gs2[-1]["gate"]   # a correct mismatch on the victim's batch pays
    # and an EARLY false alarm on the clean batch 1 is a false alarm, not a hit
    if k >= 1:
        cfg = cfg_for(f"c6f_{seed}", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3,
                      corrupt_rate=1.0, corrupt_seed=str(seed))
        rec3 = m.run_episode(cfg, synth_row(), Scripted([BEGIN, ORDER, MISMATCH]), Scripted([OPEN] * 4), pool)
        g3 = gates(rec3)[0]["gate"]
        assert g3["gt_mismatch"] is False and g3["verdict"] == "mismatch" and g3["reward"] < 0, g3
        assert rec3["metrics"]["corruption_exposed"] is False, rec3["metrics"]


@section("C7 export_sft replays a chunked record: 3 gate samples, batch-labelled, deliveries in the log")
def _c7():
    cfg = cfg_for("c7", deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3)
    rec, doc = run(cfg, [BEGIN, ORDER, PASS, PASS, PASS, CONSULT, FINAL])
    row = synth_row()
    ep = m.parse_profile(row, cfg, [])
    paths = xs.asset_paths_for(rec, row, cfg)
    samples = xs.export_episode(rec, row, cfg, paths, include_invalid=True)
    gsam = [s for s in samples if s["phase"] == "gate"]
    assert len(gsam) == 3, [s["phase"] for s in samples]
    for k, s in enumerate(gsam, 1):
        assert f"(batch {k} of 3)" in s["prompt"], s["prompt"][:300]
    assert [len(s["images"]) for s in gsam] == [3, 3, 1], [s["images"] for s in gsam]
    # the replayed prompts are the ones the policy saw
    live = [prompt_text(msgs) for ph, msgs in doc.seen if ph == "gate"]
    assert [s["prompt"] for s in gsam] == live, "gate prompt replay drifted"
    consult_live = prompt_text([msgs for ph, msgs in doc.seen if ph == "workup"][-2])
    consult_rep = [s for s in samples if s["phase"] == "workup"][-2]["prompt"]
    assert consult_rep == consult_live, "consult-turn workup prompt replay drifted"
    assert consult_rep.count("results_delivered:") == 2
    # and the legacy record replays byte-identically through the same path (no `batch` key)
    cfg_l = cfg_for("c7l", deliver_mode="legacy")
    rec_l, doc_l = run(cfg_l, [BEGIN, ORDER, PASS, CONSULT, FINAL])
    sam_l = xs.export_episode(rec_l, row, cfg_l, xs.asset_paths_for(rec_l, row, cfg_l), include_invalid=True)
    live_l = [prompt_text(msgs) for ph, msgs in doc_l.seen if ph == "gate"]
    assert [s["prompt"] for s in sam_l if s["phase"] == "gate"] == live_l


@section("C8 config guards: chunk within the image budget, pv2+/serving2+, batches >= 1")
def _c8():
    for bad in (dict(deliver_mode="chunked", deliver_chunk=4),           # > max_images_per_turn 3
                dict(deliver_mode="chunked", deliver_chunk=0),
                dict(deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=0),
                dict(deliver_mode="bulk")):
        try:
            cfg = cfg_for("c8", **bad)
            m.Env(cfg, m.parse_profile(synth_row(), cfg, []), [])
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass


if FAILED:
    print("FAILED: " + ", ".join(FAILED))
    sys.exit(1)
print("deliver_chunked: PASSED (3-batch order, cap, legacy shape, mismatch clears queue, shared figure, "
      "victim in later batch, export_sft replay, config guards)")
