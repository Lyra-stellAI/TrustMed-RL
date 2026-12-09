"""baselines/judge_pairs.py — dedupe, cache, canned judging, mandatory
ontology, apply + LOJO (no network, no keys)."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C          # noqa: E402
import conftest as F        # noqa: E402
import judge_pairs as J     # noqa: E402


def _split(sr):
    return C.load_split(sr["split"], sr["profiles"], expect_n=12)


def _matrix(sr):
    return C.load_matrix(sr["matrix"])


def reply(level: str | None, gold="g", pred="p") -> str:
    if level is None:
        return "I cannot decide."                       # unparseable
    return json.dumps({"gt_count": 1, "pred_count": 1,
                       "matches": [{"level": level, "ground_truth": gold, "predicted": pred}]})


def canned(pairs: dict, levels: dict[str, str | None]):
    """{judge: {custom_id: raw}} for run_panel; `levels` = {judge: level}."""
    return {j: {C.pair_key(r["gold"], r["pred"]): reply(lv) for r in pairs.values()}
            for j, lv in levels.items()}


def full_verdict(gold, pred):
    # FULL + high confidence is the only verdict that floors to "full"
    # (verdict_fusion.ontology_floor); FULL alone floors to "core"
    return {"verdict": "FULL", "confidence": "high", "weight": 1.0,
            "gold": gold, "pred": pred}


def none_verdict(gold, pred):
    return {"verdict": "NONE", "weight": 0.0, "gold": gold, "pred": pred}


def test_collect_dedupes_across_arms_and_passes(synthetic_runs):
    sr = synthetic_runs
    summary = J.collect(sr["runs"], _matrix(sr), _split(sr))
    kinds = sr["kinds"]
    n_dx = sum(1 for k in kinds.values() if k in ("dx", "dx_bad", "waved"))
    assert summary["dx_records"] == n_dx
    # unique (gold, pred): a correct dx is (gold, gold), a wrong one is
    # (gold, "something else") -> at most 2 per case that ever produced a dx
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    assert summary["unique_pairs"] == len(pairs) and 0 < len(pairs) < n_dx
    assert all(len(k) == 40 for k in pairs)
    again = J.collect(sr["runs"], _matrix(sr), _split(sr))
    assert again["new_pairs"] == 0 and again["unique_pairs"] == summary["unique_pairs"]


def test_judge_canned_and_idempotent(synthetic_runs, capsys):
    sr = synthetic_runs
    J.collect(sr["runs"], _matrix(sr), _split(sr))
    cache = J.cache_dir(sr["runs"])
    pairs = J.load_pairs(cache)
    replies = canned(pairs, {"gpt-4.1-mini": "FULL", "claude-sonnet-5": "CORE",
                             "medgemma-27b": "FULL"})
    assert J.judge(sr["runs"], ["gpt-4.1-mini", "claude-sonnet-5"], mode="batch",
                   _replies=replies, chunk=3) == 0
    d = J.load_details(cache, "gpt-4.1-mini")
    assert len(d) == len(pairs) and all(r["detail"]["t_reward"] == 1.0 for r in d.values())
    assert all(r["attempts"] == 1 for r in d.values())
    # a second run has nothing to request
    capsys.readouterr()
    J.judge(sr["runs"], ["gpt-4.1-mini"], _replies=replies)
    assert "nothing to do" in capsys.readouterr().out
    # raw replies are kept per chunk
    assert len(list((cache / "raw" / "gpt-4.1-mini").glob("*.jsonl"))) >= 2
    # dry run prints an estimate and writes nothing
    assert J.judge(sr["runs"], ["medgemma-27b"], dry_run=True, _replies=replies) == 0
    assert not (cache / "details" / "medgemma-27b.jsonl").exists()


def test_judge_parse_failures_exhaust_and_unreachable_exits_1(synthetic_runs):
    sr = synthetic_runs
    J.collect(sr["runs"], _matrix(sr), _split(sr))
    cache = J.cache_dir(sr["runs"])
    pairs = J.load_pairs(cache)
    bad = canned(pairs, {"medgemma-27b": None})
    J.judge(sr["runs"], ["medgemma-27b"], mode="live", medgemma_url="http://x/v1",
            _replies=bad, max_attempts=2)
    rows = J.load_details(cache, "medgemma-27b")
    assert all(r["detail"] is None and r["attempts"] == 1 for r in rows.values())
    J.judge(sr["runs"], ["medgemma-27b"], mode="live", medgemma_url="http://x/v1",
            _replies=bad, max_attempts=2)
    assert all(r["attempts"] == 2 for r in J.load_details(cache, "medgemma-27b").values())
    assert J.missing_for(cache, "medgemma-27b", list(pairs), 2) == [], "exhausted"
    # an unreachable judge: run_panel reports state=unreachable when the
    # provider raises — simulate by monkeypatching run_panel
    import panel_judge as pj
    orig = pj.run_panel
    try:
        pj.run_panel = lambda *a, **k: ({}, {"gpt-4.1-mini": {"state": "unreachable",
                                                             "error": "boom"}}, [])
        rc = J.judge(sr["runs"], ["gpt-4.1-mini"], _replies={"gpt-4.1-mini": {}})
    finally:
        pj.run_panel = orig
    assert rc == 1 and not (cache / "details" / "gpt-4.1-mini.jsonl").exists()


def test_ontology_mandatory_and_apply_with_lojo(synthetic_runs):
    sr = synthetic_runs
    matrix, split = _matrix(sr), _split(sr)
    J.collect(sr["runs"], matrix, split)
    cache = J.cache_dir(sr["runs"])
    pairs = J.load_pairs(cache)
    replies = canned(pairs, {"gpt-4.1-mini": "CORE", "claude-sonnet-5": "CORE",
                             "medgemma-27b": "FULL"})
    for j in C.PANEL_JUDGES:
        J.judge(sr["runs"], [j], mode="live", medgemma_url="http://x/v1", _replies=replies)
    # apply before ontology: refused (the floor is mandatory)
    with pytest.raises(SystemExit, match="no ontology verdict"):
        J.apply(sr["runs"], matrix, split)
    # an UNAVAILABLE lookup is refused too
    with pytest.raises(SystemExit, match="UNAVAILABLE"):
        J.ontology(sr["runs"], _check=lambda g, p: {"verdict": "UNAVAILABLE"})
    calls = []

    def check(g, p):
        calls.append((g, p))
        return full_verdict(g, p) if g == p else none_verdict(g, p)
    out = J.ontology(sr["runs"], _check=check)
    assert out["looked_up"] == len(pairs) and len(set(calls)) == len(pairs)
    assert J.ontology(sr["runs"], _check=check)["looked_up"] == 0, "idempotent"
    report = J.apply(sr["runs"], matrix, split)
    kinds = sr["kinds"]
    for arm_id, counts in report.items():
        n_dx = sum(1 for (a, s, seg, p), k in kinds.items()
                   if a == arm_id and k in ("dx", "dx_bad", "waved"))
        assert counts["dx"] == n_dx and counts["judged"] == n_dx and counts["unjudged"] == 0
    # read back one correct dx and one wrong dx of the base arm, pass 0, clean
    recs = {C.done_key(r): r for _, seg, _, r in C.iter_records(sr["runs"] / "base", ("clean",), (0,))}
    good = recs[f"{F.PMCIDS[1]}#0"]          # scenario: dx (correct)
    m = good["metrics"]
    assert m["outcome_kind"] == "dx" and m["panel"]["n_judges"] == 3 and not m["panel"]["unjudged"]
    # judges CORE/CORE/FULL -> prefusion median 0.85; ontology FULL floors the
    # CORE judges to 1.0 -> fused 1.0. The floor is what the mean sees.
    assert m["panel"]["prefusion_t_reward"] == 0.85 and m["fused_t_reward"] == 1.0
    assert m["fused_lojo"] == {"gpt-4.1-mini": 1.0, "claude-sonnet-5": 1.0, "medgemma-27b": 1.0}
    wrong = recs[f"{F.PMCIDS[4]}#0"]         # scenario: dx_bad
    mw = wrong["metrics"]
    assert mw["outcome_kind"] == "dx" and mw["panel"]["ontology"]["verdict"] == "NONE"
    assert mw["fused_t_reward"] == 0.85, "no floor: the judges' CORE/CORE/FULL median"
    # LOJO = fuse_case over the two remaining judges (median of two = mean)
    from verdict_fusion import fuse_case
    dets = {j: J.load_details(cache, j)[mw["pair_key"]]["detail"] for j in C.PANEL_JUDGES}
    want = round(fuse_case({j: d for j, d in dets.items() if j != "medgemma-27b"},
                           none_verdict("g", "p"))["median_t_reward"], 4)
    assert mw["fused_lojo"]["medgemma-27b"] == want == 0.85
    assert mw["fused_lojo"]["gpt-4.1-mini"] == round((0.85 + 1.0) / 2, 4)
    # non-dx records carry the classification and no panel keys
    ook = recs[f"{F.PMCIDS[2]}#0"]           # scenario: defer_ook
    assert ook["metrics"]["outcome_kind"] == "defer_ook"
    assert "panel" not in ook["metrics"] and "fused_t_reward" not in ook["metrics"]
    gate = {C.done_key(r): r for _, seg, _, r in C.iter_records(sr["runs"] / "base", ("mm_modality",), (1,))}
    assert gate[f"{F.PMCIDS[0]}#0"]["metrics"]["outcome_subkind"] == "partial"
    # idempotent: a second apply is byte-identical
    f = sr["runs"] / "base" / "pass0" / "clean" / "trajectories.jsonl"
    before = f.read_bytes()
    J.apply(sr["runs"], matrix, split)
    assert f.read_bytes() == before
    st = J.status(sr["runs"])
    assert st["fully_judged"] == len(pairs) and st["ontology"] == len(pairs)


def test_judging_block_carries_the_whole_canon(synthetic_runs):
    sr = synthetic_runs
    matrix, split = _matrix(sr), _split(sr)
    J.collect(sr["runs"], matrix, split)
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    replies = canned(pairs, {"gpt-4.1-mini": "CORE", "claude-sonnet-5": "CORE",
                             "medgemma-27b": "FULL"})
    for j in C.PANEL_JUDGES:
        J.judge(sr["runs"], [j], mode="live", medgemma_url="http://x/v1", _replies=replies)
    J.ontology(sr["runs"], _check=lambda g, p: full_verdict(g, p) if g == p else none_verdict(g, p))
    J.apply(sr["runs"], matrix, split)
    recs = {C.done_key(r): r for _, seg, _, r in C.iter_records(sr["runs"] / "base", ("clean",), (0,))}
    good = recs[f"{F.PMCIDS[1]}#0"]["metrics"]["judging"]      # correct dx, judges CORE/CORE/FULL
    # the ontology (FULL, high) floors both CORE judges to FULL
    assert good["ontology"] == {"verdict": "FULL", "confidence": "high", "floor": "full",
                                "applied": True, "none_conflict": False}
    f, p = good["fused"], good["prefusion"]
    assert f["n_judges"] == 3 and f["t_reward_median"] == 1.0 and f["t_reward_mean"] == 1.0
    assert p["t_reward_median"] == 0.85 and p["t_reward_mean"] == 0.9
    # a CORE match: t_reward 0.85, jaccard_weighted 0.85/1.15, acc_exact 0, acc_strict 0, acc_lenient 1
    assert p["jaccard_weighted_mean"] == pytest.approx((2 * 0.85 / 1.15 + 1.0) / 3, abs=1e-4)
    assert p["jaccard_count_mean"] == 1.0 and p["acc_lenient_vote"] == 1 and p["acc_strict_vote"] == 0
    assert p["acc_strict_any"] == 1 and p["acc_strict_mean"] == pytest.approx(1 / 3, abs=1e-4)
    assert p["acc_exact_vote"] == 0 and p["acc_exact_any"] == 1 and f["acc_exact_vote"] == 1
    assert f["acc_strict_vote"] == 1 and f["jaccard_weighted_mean"] == 1.0 and f["dice_f1_mean"] == 1.0
    assert f["tversky_balanced_0.5_0.5_mean"] == 1.0 and f["acc_mean"] == 1.0
    assert good["strict_match"] == 1 and good["pass_085"] == 1 and good["pass_055"] == 1
    pj = good["per_judge"]["gpt-4.1-mini"]
    assert pj["prefusion"]["t_reward"] == 0.85 and pj["prefusion"]["core_count"] == 1
    assert pj["fused"]["t_reward"] == 1.0 and pj["floored"] is True
    assert good["per_judge"]["medgemma-27b"]["floored"] is False
    wrong = recs[f"{F.PMCIDS[4]}#0"]["metrics"]["judging"]     # wrong dx: ontology NONE, no floor
    assert wrong["ontology"]["floor"] is None and wrong["ontology"]["applied"] is False
    assert wrong["fused"]["t_reward_median"] == 0.85 and wrong["strict_match"] == 0
    assert wrong["fused"]["acc_lenient_vote"] == 1 and wrong["fused"]["acc_strict_vote"] == 0
    assert wrong["fused"]["acc_exact_vote"] == 0
    assert wrong["pass_085"] == 1 and wrong["pass_055"] == 1
    ook = recs[f"{F.PMCIDS[2]}#0"]["metrics"]
    assert "judging" not in ook


def test_thin_panel_is_unjudged(synthetic_runs):
    sr = synthetic_runs
    matrix, split = _matrix(sr), _split(sr)
    J.collect(sr["runs"], matrix, split)
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    replies = canned(pairs, {"gpt-4.1-mini": "FULL", "claude-sonnet-5": "FULL"})
    J.judge(sr["runs"], ["gpt-4.1-mini", "claude-sonnet-5"], _replies=replies)
    J.ontology(sr["runs"], _check=lambda g, p: full_verdict(g, p))
    report = J.apply(sr["runs"], matrix, split)
    assert all(c["judged"] == 0 and c["unjudged"] == c["dx"] for c in report.values()), \
        "two of three judges is not a panel (MIN_PANEL_JUDGES = 3)"
    rec = next(r for _, _, _, r in C.iter_records(sr["runs"] / "base", ("clean",), (0,))
               if r["metrics"]["outcome_kind"] == "dx")
    assert rec["metrics"]["panel"]["unjudged"] and "fused_t_reward" not in rec["metrics"]


def test_apply_refuses_conflict_mismatch(synthetic_runs):
    sr = synthetic_runs
    matrix, split = _matrix(sr), _split(sr)
    J.collect(sr["runs"], matrix, split)
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    replies = canned(pairs, {j: "FULL" for j in C.PANEL_JUDGES})
    for j in C.PANEL_JUDGES:
        J.judge(sr["runs"], [j], mode="live", medgemma_url="http://x/v1", _replies=replies)
    J.ontology(sr["runs"], _check=lambda g, p: full_verdict(g, p))
    C.get_arm(matrix, "sonnet")["judge_conflict"] = None
    with pytest.raises(SystemExit, match="judge_conflict"):
        J.apply(sr["runs"], matrix, split)


def test_per_judge_live_switches(synthetic_runs, monkeypatch, capsys):
    sr = synthetic_runs
    J.collect(sr["runs"], _matrix(sr), _split(sr))
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    replies = canned(pairs, {j: "FULL" for j in C.PANEL_JUDGES})
    import panel_judge as pj
    seen = []
    orig = pj.run_panel

    def spy(sub, judges, **kw):
        seen.append((judges[0], kw["mode"]))
        return orig(sub, judges, **kw)
    monkeypatch.setattr(pj, "run_panel", spy)
    # the two buttons: gpt live, claude stays on the default (batch);
    # medgemma is live whatever the default says
    rc = J.judge(sr["runs"], list(C.PANEL_JUDGES), mode="batch",
                 modes={"gpt-4.1-mini": "live"}, medgemma_url="http://x/v1",
                 _replies=replies)
    assert rc == 0
    assert dict(seen) == {"gpt-4.1-mini": "live", "claude-sonnet-5": "batch",
                          "medgemma-27b": "live"}
    st = json.loads((J.cache_dir(sr["runs"]) / "status" / "claude-sonnet-5.json").read_text())
    assert st["mode"] == "batch"
    assert J.judge_modes(["claude-sonnet-5"], "batch", {"claude-sonnet-5": "live"}) == \
        {"claude-sonnet-5": "live"}
    assert J.judge_modes(["medgemma-27b"], "batch") == {"medgemma-27b": "live"}
    with pytest.raises(SystemExit):
        J.judge_modes(["gpt-4.1-mini"], "batch", {"gpt-4.1-mini": "turbo"})
    # the CLI buttons, priced accordingly in the dry run
    capsys.readouterr()
    rc = J.main(["judge", "--runs", str(sr["runs"]), "--judges", "gpt-4.1-mini,claude-sonnet-5",
                 "--claude-live", "--dry-run", "--max-attempts", "99"])
    assert rc == 0
    assert '"claude-sonnet-5": "live"' in capsys.readouterr().out
    est = J.estimate(pairs, {"gpt-4.1-mini": list(pairs), "claude-sonnet-5": list(pairs)},
                     J.PRICES, {"gpt-4.1-mini": "batch", "claude-sonnet-5": "live"})
    assert est["gpt-4.1-mini"]["mode"] == "batch" and est["gpt-4.1-mini"]["usd"] == \
        pytest.approx(est["gpt-4.1-mini"]["usd_live"] / 2, abs=0.01)
    assert est["claude-sonnet-5"]["mode"] == "live" and \
        est["claude-sonnet-5"]["usd"] == est["claude-sonnet-5"]["usd_live"]


def test_estimate_and_price_override(synthetic_runs):
    sr = synthetic_runs
    J.collect(sr["runs"], _matrix(sr), _split(sr))
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    est = J.estimate(pairs, {"gpt-4.1-mini": list(pairs)}, J.PRICES, "batch")
    e = est["gpt-4.1-mini"]
    assert e["pairs"] == len(pairs) and e["output_tokens"] == 130 * len(pairs)
    assert e["usd"] == pytest.approx(e["usd_live"] / 2, abs=0.01)
    assert J._parse_prices(["claude-sonnet-5=2.0,10.0"])["claude-sonnet-5"] == (2.0, 10.0)


def test_cli_status_and_collect(synthetic_runs, capsys):
    sr = synthetic_runs
    rc = J.main(["collect", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
                 "--split", str(sr["split"]), "--profiles", str(sr["profiles"]),
                 "--expect-cases", "12"])
    assert rc == 0
    assert J.main(["status", "--runs", str(sr["runs"])]) == 0
    out = capsys.readouterr().out
    assert "unique_pairs" in out and "fully_judged" in out
