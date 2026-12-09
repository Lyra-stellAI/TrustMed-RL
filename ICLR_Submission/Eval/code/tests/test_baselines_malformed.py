"""baselines/record_malformed_actions.py — the doctor-quality audit."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import record_malformed_actions as M   # noqa: E402


def _ep(pmcid, turns):
    return {"meta": {"pmcid": pmcid}, "turns": turns}


def _write(path, episodes):
    path.write_text("".join(json.dumps(e) + "\n" for e in episodes), encoding="utf-8")


def test_error_taxonomy_maps_format_vs_semantic():
    assert M.classify_error("missing <reasoning> </reasoning> block") == ("missing_reasoning", "format")
    assert M.classify_error("missing <action> </action> block") == ("missing_action", "format")
    assert M.classify_error("this substantially repeats an earlier question")[1] == "semantic"
    assert M.classify_error("the search budget (3) is exhausted") == ("budget_exhausted", "semantic")
    assert M.classify_error("search is not available in this run") == ("unavailable", "semantic")
    assert M.classify_error("could not parse the action JSON")[1] == "format"


def test_scan_counts_invalid_and_records_raw(tmp_path):
    tj = tmp_path / "trajectories.jsonl"
    _write(tj, [
        _ep("PMC1", [
            {"turn": 1, "phase": "history", "verb": "invalid", "fallback": True,
             "error": "missing <reasoning> </reasoning> block",
             "raw": "<action>ask: cough?</action>"},
            {"turn": 2, "phase": "history", "verb": "ask", "fallback": False},
            {"turn": 3, "phase": "history", "verb": "invalid", "fallback": True,
             "error": "this substantially repeats an earlier question"},
            {"turn": 4, "phase": "workup", "verb": "final_diagnosis", "fallback": False},
        ]),
        _ep("PMC2", [
            {"turn": 1, "phase": "workup", "verb": "invalid", "fallback": "True",
             "error": "missing <action> </action> block", "raw": "just some prose"},
            {"turn": 2, "phase": "workup", "verb": "order_tests", "fallback": False},
        ]),
    ])
    rows, agg = M.scan_file(tj, "huatuo", "clean")
    assert agg["episodes"] == 2 and agg["turns"] == 6 and agg["invalid_turns"] == 3
    assert agg["invalid_rate"] == 0.5
    assert agg["format_malformed"] == 2 and agg["semantic_invalid"] == 1
    assert agg["by_category"]["missing_reasoning"] == 1
    assert agg["by_category"]["missing_action"] == 1
    assert agg["by_category"]["duplicate_ask"] == 1
    # per-phase invalid rate: history 2/3, workup 1/3
    assert agg["by_phase_invalid_rate"]["history"] == round(2 / 3, 4)
    # raw is captured when present, None-safe when absent (per specific turn)
    by_key = {(r["pmcid"], r["turn"]): r["raw"] for r in rows}
    assert by_key[("PMC1", 1)] == "<action>ask: cough?</action>"
    assert by_key[("PMC1", 3)] is None       # the duplicate turn had no raw
    assert by_key[("PMC2", 1)] == "just some prose"
    assert all(r["kind"] in ("format", "semantic") for r in rows)


def test_scan_splits_noop_from_charged(tmp_path):
    """2026-09-11 rule_violation=noop: an uncharged no-op turn is an invalid turn in the scan but not a charged forfeit."""
    tj = tmp_path / "trajectories.jsonl"
    ep = _ep("PMC9", [
        {"turn": 1, "phase": "workup", "verb": "invalid", "fallback": True,
         "error": "missing <action> </action> block", "raw": "prose", "reward": -0.01, "forfeit_class": "format"},
        {"turn": 2, "phase": "workup", "verb": "invalid", "fallback": True, "noop": True, "reward": 0.0,
         "error": "nothing to execute: general: already examined, skipped", "forfeit_class": "rule"},
        {"turn": 3, "phase": "workup", "verb": "physical_examination", "fallback": False,
         "notes": ["at most 4 per action: neck not taken"]},
        {"turn": 4, "phase": "workup", "verb": "final_diagnosis", "fallback": False},
    ])
    ep["metrics"] = {"partial_lists": 1, "rule_noops": 1, "format_forfeits": 1}
    _write(tj, [ep])
    rows, agg = M.scan_file(tj, "rl", "clean")
    assert agg["invalid_turns"] == 2 and agg["charged_forfeits"] == 1 and agg["rule_noops"] == 1
    assert agg["partial_lists"] == 1
    charged = {r["turn"]: (r["charged"], r["noop"]) for r in rows}
    assert charged == {1: (True, False), 2: (False, True)}


def test_summary_and_table(tmp_path):
    tj = tmp_path / "a" / "pass0" / "clean" / "trajectories.jsonl"
    tj.parent.mkdir(parents=True)
    _write(tj, [_ep("PMC1", [
        {"turn": 1, "phase": "history", "verb": "invalid", "fallback": True,
         "error": "missing <action> </action> block", "raw": "x"},
        {"turn": 2, "phase": "history", "verb": "ask", "fallback": False},
    ])])
    rows, aggs = M.scan_runs(tmp_path)
    assert len(aggs) == 1 and aggs[0]["arm"] == "a" and aggs[0]["segment"] == "clean"
    summary = M.summarize(aggs)
    assert summary["totals"]["invalid_turns"] == 1
    assert summary["totals"]["format_malformed"] == 1
    assert "missing_action" in summary["by_category"]
    assert "invalid%" in M.table(summary) and "TOTAL" in M.table(summary)


def test_cli_writes_outputs(tmp_path, capsys):
    tj = tmp_path / "trajectories.jsonl"
    _write(tj, [_ep("PMC1", [
        {"turn": 1, "phase": "history", "verb": "invalid", "fallback": True,
         "error": "missing <reasoning> block", "raw": "bad"},
    ])])
    rc = M.main(["--trajectories", str(tj), "--arm", "h", "--segment", "clean"])
    assert rc == 0
    rows = [json.loads(l) for l in (tj.parent / "malformed_actions.jsonl")
            .read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows and rows[0]["category"] == "missing_reasoning" and rows[0]["raw"] == "bad"
    summ = json.loads((tj.parent / "quality_summary.json").read_text(encoding="utf-8"))
    assert summ["schema"] == M.SCHEMA and summ["totals"]["invalid_turns"] == 1
