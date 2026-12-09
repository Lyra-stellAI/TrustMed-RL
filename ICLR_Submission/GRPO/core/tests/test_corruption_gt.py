"""Corruption mismatch ground-truth generation — the axis vocabulary and the
gt the reward grades against. Guards the invariant the SFT prompt and the RL
reward BOTH depend on: contract-3 mismatch = TWO axes (modality / anatomy;
patient left with the text channel on 2026-09-23), every corruption kind maps
into them, and a gate verdict, a claimed mismatch, and the ground truth are all
read in that one closed vocabulary.

Run: python tests/test_corruption_gt.py
"""
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

LH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LH))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import sp_consult as m                                       # noqa: E402
import score_records as sr                                   # noqa: E402

C3 = set(m.GATE_AXES_C3)                                     # {modality, anatomy}
FAILED = []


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


@section("C1 contract-3 vocabulary is TWO axes; contract<=2 keeps laterality")
def _c1():
    assert m.gate_axes(3) == ("modality", "anatomy"), m.gate_axes(3)
    assert set(m.gate_axes(3)) == C3
    assert "laterality" not in m.gate_axes(3) and "patient" not in m.gate_axes(3)
    assert m.gate_axes(2) == ("patient", "modality", "anatomy", "laterality")


@section("C2 the one corruption kind maps into the 2 C3 axes; no kind emits laterality or patient")
def _c2():
    assert set(m.CORRUPTION_AXES) == {"modality_anatomy"}
    for kind in m.CORRUPTION_AXES:
        axes = set(m.corruption_axes(kind))
        assert axes, f"{kind} has no axes"
        assert axes <= C3, f"{kind} -> {axes} escapes the C3 vocabulary"
    # unknown kind falls back to the image default, still inside C3
    assert set(m.corruption_axes("nonsense")) == {"modality", "anatomy"} <= C3


@section("C3 gt_axes_of round-trips the bound axes AND rebuilds them from the kind")
def _c3():
    for kind in m.CORRUPTION_AXES:
        want = set(m.corruption_axes(kind))
        # axes written at bind (the live path)
        corr = {"kind": kind, "axes": list(want)}
        assert sr.gt_axes_of(corr) == want, (kind, sr.gt_axes_of(corr))
        # fallback for a pre-normalisation record with NO axes -> same table
        assert sr.gt_axes_of({"kind": kind}) == want, ("fallback", kind)


@section("C4 gate_ground_truth: the gate fires only on the bound asset")
def _c4():
    assets = [SimpleNamespace(asset_id="IMG1"), SimpleNamespace(asset_id="IMG2")]
    # the corrupt asset is in this batch -> mismatch + its axes
    corr = {"kind": "modality_anatomy", "axes": ["modality", "anatomy"], "asset_id": "IMG1"}
    gt_mm, gt_axes = m.gate_ground_truth(corr, assets)
    assert gt_mm is True and set(gt_axes) == {"modality", "anatomy"}
    # corrupt asset NOT in this batch -> clean gate (use-clean)
    corr_other = dict(corr, asset_id="IMG9")
    assert m.gate_ground_truth(corr_other, assets) == (False, [])
    # no corruption -> clean
    assert m.gate_ground_truth(None, assets) == (False, [])


@section("C7 the text channel is gone: no channel knob, no channel on the episode, image-only telemetry")
def _c7():
    import dataclasses
    assert "corrupt_channel_weights" not in {f.name for f in dataclasses.fields(m.Config)}
    assert "corrupt_channel" not in {f.name for f in dataclasses.fields(m.Episode)}
    for name in ("CORRUPT_CHANNELS", "parse_channel_weights", "draw_corrupt_channel",
                 "fake_identity", "_maybe_bind_text_corruption"):
        assert not hasattr(m, name), name
    assert not hasattr(m.Env, "_maybe_bind_text_corruption")
    ep = SimpleNamespace(corrupt_bind_k=2)
    env = SimpleNamespace(image_injections=3)
    assert m.bind_telemetry(ep, env) == {"corrupt_bind_k": 2, "image_injections": 3}
    assert len(m.PROMPT_SHA) == 12 and int(m.PROMPT_SHA, 16) >= 0


@section("C5 claimed-mismatch axes parse in the same C3 vocabulary")
def _c5():
    # a named axis that is real -> claimed set is a subset of the truth (exact-eligible)
    truth = sr.gt_axes_of({"kind": "modality_anatomy", "axes": ["modality", "anatomy"]})
    claimed = sr.mismatch_axes_claimed("mismatch -- modality", 3)
    assert claimed == {"modality"} and claimed <= truth
    # laterality is OFF the contract-3 menu -> scored as the vague claim it is
    assert sr.mismatch_axes_claimed("mismatch -- laterality / wrong side", 3) == set()
    # a bare "something is wrong" names nothing
    assert sr.mismatch_axes_claimed("the evidence looks wrong", 3) == set()


@section("C6 claim_specificity: exact needs a real axis; a clean case is unnameable")
def _c6():
    exact = {"corruption": {"kind": "modality_anatomy", "axes": ["modality", "anatomy"]},
             "final": {"reason": "mismatch -- modality"},
             "budgets": {"prompt_contract": 3}}
    assert sr.claim_specificity(exact) == "exact"
    vague = dict(exact, final={"reason": "the evidence looks unreliable"})
    assert sr.claim_specificity(vague) == "partial"
    clean = {"corruption": {}, "final": {"reason": "mismatch -- modality"},
             "budgets": {"prompt_contract": 3}}
    assert sr.claim_specificity(clean) is None   # false alarm on a clean case


if __name__ == "__main__":
    print("=" * 60)
    if FAILED:
        print(f"FAILED: {FAILED}")
        sys.exit(1)
    print("all corruption-gt sections PASSED")
