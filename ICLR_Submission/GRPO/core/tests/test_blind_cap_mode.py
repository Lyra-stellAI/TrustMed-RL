"""blind_cap mode C (docs/2026-08-30-blind-cap-c-and-bind-telemetry.plan.md):
the versioned predicate, its three guards, matrix/CLI transport, replay
byte-identity for matrices without the key, bind telemetry, and the
reward_health bind watch.

Run: python tests/test_blind_cap_mode.py
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

CORE = Path(__file__).resolve().parents[1]
GRPO = CORE.parent
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(GRPO / "launch"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import export_gigpo as gx                                    # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402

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


def armed_rec(released, expected, outcome=1.0, matrix=None):
    """A minimal armed-unbound dx record (no corruption bound)."""
    mt = {"outcome_kind": "dx", "outcome_reward": outcome,
          "corruption_armed": True,
          "reports_released": released, "records_expected": expected}
    if matrix is not None:
        mt["reward_matrix"] = matrix
    return {"metrics": mt, "meta": {"task_kind": "corrupt"}}


NEW = {"blind_cap_mode": "incomplete_coverage"}


@section("B1 validate_rewards: both modes pass, junk refused, floats untouched")
def _b1():
    r = gx.validate_rewards({"blind_cap_mode": "incomplete_coverage"})
    assert r["blind_cap_mode"] == "incomplete_coverage" and r["blind_cap"] == 0.4
    assert "blind_cap_mode" not in gx.validate_rewards({})   # absent stays absent
    gx.validate_rewards({"blind_cap_mode": "legacy"})
    try:
        gx.validate_rewards({"blind_cap_mode": "v2"})
        raise AssertionError("unknown mode must refuse")
    except ValueError:
        pass


@section("B2 predicate: exactly the guarded full-coverage image row is exempt")
def _b2():
    rows = [
        # (rec, matrix, expected) — dx=1.0 throughout, no coverage_floor
        (armed_rec(5, 5), NEW, 1.0),                   # full measured image cov -> exempt
        (armed_rec(4, 5), NEW, 0.4),                   # partial cov -> capped
        (armed_rec(0, 0), NEW, 0.4),                   # unmeasured (0-image case) -> capped
        (armed_rec(5, 5), {}, 0.4),                    # legacy matrix -> capped
        (armed_rec(5, 5), {"blind_cap_mode": "legacy"}, 0.4),
    ]
    for i, (rec, mx, want) in enumerate(rows):
        got = gx.terminal_reward(rec, gx.validate_rewards(dict(mx)))
        assert abs(got - want) < 1e-9, (i, got, want)
    # bound corruption: the cap branch is not taken at all, mode irrelevant
    rec = armed_rec(5, 5)
    rec["corruption"] = {"kind": "modality_anatomy", "channel": "image"}
    rec["metrics"]["corruption_exposed"] = True
    got = gx.terminal_reward(rec, gx.validate_rewards(dict(NEW)))
    assert abs(got - 1.0) < 1e-9, got


@section("B3 coverage multiplier still applies before the exemption")
def _b3():
    # floor 0.4, cov 1.0 -> dx unchanged, exempt -> 1.0
    r = gx.validate_rewards({**NEW, "coverage_floor": 0.10, "ook": 0.15,
                             "blind_cap": 0.15})
    assert abs(gx.terminal_reward(armed_rec(5, 5), r) - 1.0) < 1e-9
    # cov 0.6 -> multiplied 0.10+0.90*0.6**0.5=0.797, then capped at 0.15 (not exempt)
    got = gx.terminal_reward(armed_rec(3, 5), r)
    assert abs(got - 0.15) < 1e-9, got


@section("B4 replay byte-identity: recorded matrix without the key = legacy")
def _b4():
    # a pilot-24-shaped record: live matrix recorded WITHOUT the mode key
    live_matrix = {"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.15,
                   "blind_cap": 0.15, "coverage_floor": 0.10}
    rec = armed_rec(5, 5, matrix=live_matrix)
    want = min(1.0, live_matrix["blind_cap"])          # the pre-C scalar
    got = gx.terminal_reward(rec, gx.matrix_for_record(rec, None))
    assert abs(got - want) < 1e-9, (got, want)
    # explicit CLI override re-prices the SAME record under the new predicate
    got2 = gx.terminal_reward(rec, gx.matrix_for_record(
        rec, {"blind_cap_mode": "incomplete_coverage"}))
    assert abs(got2 - 1.0) < 1e-9, got2


@section("B5 cli_reward_overrides carries the mode as a string (no float cast)")
def _b5():
    a = SimpleNamespace(r_mismatch=None, r_mismatch_partial=None, r_ook=None,
                        blind_dx_cap=None, coverage_floor=None,
                        blind_cap_mode="incomplete_coverage")
    out = gx.cli_reward_overrides(a)
    assert out == {"blind_cap_mode": "incomplete_coverage"}, out
    a2 = SimpleNamespace(r_mismatch=None, r_mismatch_partial=None, r_ook=None,
                         blind_dx_cap=0.2, coverage_floor=None,
                         blind_cap_mode=None)
    out2 = gx.cli_reward_overrides(a2)
    assert out2 == {"blind_cap": 0.2}, out2


@section("B6 rewards_for_visit passes the mode through while dragging blind_cap")
def _b6():
    r = g.rewards_for_visit({"blind_cap_mode": "incomplete_coverage",
                             "coverage_floor": 0.10}, {"r_ook": 0.15})
    assert r["blind_cap_mode"] == "incomplete_coverage"
    assert abs(r["blind_cap"] - 0.15) < 1e-9 and abs(r["ook"] - 0.15) < 1e-9


@section("B7 bind_telemetry serializes the two fields")
def _b7():
    ep = SimpleNamespace(corrupt_bind_k=2)
    env = SimpleNamespace(image_injections=3)
    t = m.bind_telemetry(ep, env)
    assert t == {"corrupt_bind_k": 2, "image_injections": 3}, t


@section("B8 reward_health bind watch reads full trajectories")
def _b8():
    import reward_health as rh
    def rec(armed, bind_k, inj, exposed):
        return {"metrics": {"corruption_armed": armed, "corrupt_bind_k": bind_k,
                            "image_injections": inj, "corruption_exposed": exposed}}
    records = [rec(True, 1, 1, True), rec(True, 2, 1, False),
               rec(True, 2, 3, True), rec(True, 1, 2, True),
               rec(False, 0, 2, False),
               {"metrics": {"corruption_armed": True}}]   # pre-PC3: no bind_k, skipped
    bw = rh.bind_watch(records)
    assert bw["armed"] == 4 and bw["armed_image"] == 4
    assert bw["single_batch"] == 2 and abs(bw["single_batch_share"] - 0.5) < 1e-9
    assert bw["k2"] == 2 and bw["k2_exposed"] == 1 and abs(bw["k2_exposure"] - 0.5) < 1e-9
    assert rh.bind_watch([{"metrics": {"corruption_armed": True}}]) is None  # pre-PC3 run
    # end-to-end through the file loader
    tmp = Path(tempfile.mkdtemp(prefix="bw_"))
    (tmp / "episodes").mkdir()
    (tmp / "episodes" / "trajectories.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    assert rh.bind_watch(rh.load_trajectories(tmp)) == bw


print()
if FAILED:
    print(f"blind cap mode: FAILED sections: {FAILED}")
    sys.exit(1)
print("blind cap mode: PASSED (mode validation, guarded predicate rows, coverage "
      "interaction, replay byte-identity + CLI re-price, string override transport, "
      "visit passthrough, bind telemetry, reward_health watch)")
