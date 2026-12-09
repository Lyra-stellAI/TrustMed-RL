"""The rollout-batch probe (tools/rollout_probe.py) on a real 8-rollout group,
scripted policy + patient, judge=ontology — no network, no GPU. Confirms the
env-side GiGPO wiring: terminal row, anchor timing, group ids, and that the
reference step-advantage is computable. The served-2B run on the box uses the
same tool with POLICY_URL set.

Run: python tests/test_rollout_probe.py
"""
import sys
import tempfile
import traceback
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LH / "tools"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import rollout_probe as rp                                   # noqa: E402

FAILED = []


def section(name, fn):
    try:
        fn()
        print(f"{name}: PASSED")
    except Exception:                                        # noqa: BLE001
        FAILED.append(name)
        print(f"{name}: FAILED\n" + traceback.format_exc())


def _run():
    out = Path(tempfile.mkdtemp()) / "batch.json"
    rep = rp.run_batch("PMC555544", 8, out, Path(
        str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl")))
    # 1. terminal row: R_term on the last step of every rollout
    assert rep["returned"] == 8, rep["returned"]
    assert rep["check_1_terminal_row"] is True
    # 2. anchor timing: an anchor per turn, the group shares s1, a real collision
    at = rep["check_2_anchor_timing"]
    assert at["per_turn"] and at["share_opener"]
    assert at["collision"]["collided"] >= 1, at["collision"]
    # 3. group ids: one uid for all 8, distinct from another visit
    gi = rep["check_3_group_ids"]
    assert gi["all_equal"] and gi["distinct_from_other_visit"]
    # 4. reference advantage for every returned rollout; the shared opener is 0,
    #    and the diverging step carries a non-zero step advantage
    adv = {a["rollout"]: a["per_step"] for a in rep["check_4_reference_advantage"]}
    assert len(adv) == 8
    assert all(row[0] == 0.0 for row in adv.values()), "opener excluded -> 0"
    assert any(any(abs(x) > 0.5 for x in row) for row in adv.values()), \
        "a collided post-decision anchor must place a real advantage"


section("R1 real 8-rollout batch: terminal row, anchors, group ids, reference advantage", _run)

if FAILED:
    print("FAILED:", FAILED)
    sys.exit(1)
print("test_rollout_probe: all sections passed")
