"""Composed protocol v2-41m-gate-5m-level (2026-09-22): the gate is each record's own v2-41mini
verdict, core/partial cells are re-judged by gpt-5-mini-v2 and that verdict replaces the gate's in
full; every other record keeps the gate fields byte for byte under the new suffix. Offline, canned
replies, no keys. Plan: Eval/docs/plans/2026-09-22-relevel-core-partial-gpt5mini.plan.md"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines", HERE.parent / "ood"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C            # noqa: E402
import judge_pairs as J       # noqa: E402
import score_arm as SA        # noqa: E402
from test_baselines_judge_pairs import reply  # noqa: E402
from test_baselines_protocol_v2 import V2_TEMPLATE_SHA, _dx_records, _onto, _replies_for, _setup  # noqa: E402

COMPOSED = "v2-41m-gate-5m-level"
NONE_REPLY = json.dumps({"gt_count": 1, "pred_count": 1, "matches": []})
W = {"full": 1.0, "core": 0.85, "partial": 0.5, "none": 0.0}


def _composed_setup(sr):
    """Gate (gpt-4.1-mini-v2) applied under v2-41mini with a deterministic mix of levels; the
    level judge's canned replies are returned, not yet judged. plan[key] = (gate, level)."""
    matrix, split, pairs = _setup(sr)
    plan, gate, level = {}, {}, {}
    for i, k in enumerate(sorted(pairs)):
        r = pairs[k]
        if r["gold"] == r["pred"]:                       # the ontology floors these to full anyway
            g, lv = ["full", "core", "partial"][i % 3], "full"
        else:                                            # ontology NONE: the judge alone decides
            g, lv = ["none", "core", "partial", "core"][i % 4], ["full", "none", "core", "partial"][i % 4]
        plan[k] = (g, lv)
        gate[k] = NONE_REPLY if g == "none" else reply(g, r["gold"], r["pred"])
        level[k] = NONE_REPLY if lv == "none" else reply(lv, r["gold"], r["pred"])
    assert J.judge(sr["runs"], ["gpt-4.1-mini-v2"], _replies={"gpt-4.1-mini-v2": gate}) == 0
    J.ontology(sr["runs"], _check=_onto)
    J.apply(sr["runs"], matrix, split, protocol="v2-41mini")
    return matrix, split, pairs, plan, level


def _v2m_snapshot(sr):
    return {(rec["meta"]["pmcid"], rec["meta"].get("rollout_idx", 0), rec.get("segment", "")):
            json.dumps({k: v for k, v in rec["metrics"].items() if k.endswith("_v2m")}, sort_keys=True)
            for rec in _dx_records(sr)}


def _files(sr, arm="base"):
    return sorted(Path(C.arm_dir(sr["runs"], arm)).rglob("trajectories.jsonl"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_composed_protocol_is_registered_with_real_judges():
    p = C.protocol(COMPOSED)
    assert p["judges"] == ("gpt-4.1-mini-v2", "gpt-5-mini-v2") and p["suffix"] == "_v2h"
    assert p["compose"]["gate_protocol"] == "v2-41mini" and p["compose"]["relevel_when"] == ("core", "partial")
    assert J.gate_level({"full": 1, "core": 0, "partial": 0}) == "full"
    assert J.gate_level({"full": 0, "core": 1, "partial": 1}) == "mixed"
    assert J.gate_level({"full": 0, "core": 0, "partial": 0}) == "none" and J.gate_level(None) == "none"


def test_composed_apply_refuses_without_level_verdicts(synthetic_runs):
    sr = synthetic_runs
    matrix, split, pairs, plan, level = _composed_setup(sr)
    before = {f: _sha(f) for f in _files(sr)}
    with pytest.raises(SystemExit, match="no parsed gpt-5-mini-v2 verdict"):
        J.apply(sr["runs"], matrix, split, protocol=COMPOSED, check_only=True)
    with pytest.raises(SystemExit, match="nothing was written"):
        J.apply(sr["runs"], matrix, split, protocol=COMPOSED)
    assert {f: _sha(f) for f in _files(sr)} == before
    assert not any(k.endswith("_v2h") for rec in _dx_records(sr) for k in rec["metrics"])
    # a level cache one pair short is refused the same way
    short = dict(level)
    short.pop(next(k for k, (g, _) in plan.items() if g in ("core", "partial")))
    J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies={"gpt-5-mini-v2": short})
    with pytest.raises(SystemExit, match="relevel record"):
        J.apply(sr["runs"], matrix, split, protocol=COMPOSED, check_only=True, arms=["base"])


def test_composed_apply_relevels_core_partial_only(synthetic_runs, tmp_path):
    sr = synthetic_runs
    matrix, split, pairs, plan, level = _composed_setup(sr)
    snap = _v2m_snapshot(sr)
    assert J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies={"gpt-5-mini-v2": level}) == 0
    check = J.apply(sr["runs"], matrix, split, protocol=COMPOSED, check_only=True)
    assert not any(k.endswith("_v2h") for rec in _dx_records(sr) for k in rec["metrics"])   # wrote nothing
    backup = tmp_path / "bk"
    report = J.apply(sr["runs"], matrix, split, protocol=COMPOSED, backup_dir=backup)
    assert report == check
    n_relevel = n_gate = 0
    for rec in _dx_records(sr):
        m = rec["metrics"]
        g, lv = plan[m["pair_key"]]
        jb = m["judging_v2h"]
        assert jb["protocol"] == COMPOSED and jb["judges"] == ["gpt-4.1-mini-v2", "gpt-5-mini-v2"]
        assert jb["compose"]["gate_protocol"] == "v2-41mini" and jb["rubric_sha"] == V2_TEMPLATE_SHA
        assert m["panel_v2h"]["unjudged"] is False and m["panel_v2h"]["pair_key"] == m["pair_key"]
        if g in ("none", "full"):
            n_gate += 1
            assert jb["level_source"] == "gate"
            assert m["panel_v2h"] == m["panel_v2m"] and m["fused_t_reward_v2h"] == m["fused_t_reward_v2m"]
            assert m["fused_lojo_v2h"] == m["fused_lojo_v2m"]
            assert list(m["panel_v2h"]["judges"]) == ["gpt-4.1-mini-v2"]
        else:
            n_relevel += 1
            assert jb["level_source"] == "level"
            assert list(m["panel_v2h"]["judges"]) == ["gpt-5-mini-v2"]
            correct = pairs[m["pair_key"]]["gold"] == pairs[m["pair_key"]]["pred"]
            expect = 1.0 if correct else W[lv]              # floor on a correct pair, judge alone otherwise
            assert m["fused_t_reward_v2h"] == pytest.approx(expect)
            assert m["fused_lojo_v2h"] == {"gpt-5-mini-v2": None}
            if not correct and lv == "none":                 # a demotion is kept, never clipped to the gate
                assert m["fused_t_reward_v2h"] == 0.0 and m["fused_t_reward_v2m"] == pytest.approx(W[g])
    assert n_relevel > 0 and n_gate > 0
    assert report["base"]["relevel"] + report["base"]["gate_copied"] == report["base"]["dx"]
    assert report["base"]["missing_level"] == 0 and report["base"]["unjudged"] == 0
    assert _v2m_snapshot(sr) == snap                          # the gate protocol's fields never move
    # backup: every file copied byte-identically before the write, manifest beside them
    man = C.read_json(backup / "pre_apply_sha256.json")
    changed = 0
    for f in _files(sr):
        rel = "base/" + f.relative_to(C.arm_dir(sr["runs"], "base")).as_posix()
        assert man[rel] == _sha(backup / rel)
        changed += man[rel] != _sha(f)                         # a file with no diagnosis is left as it was
    assert changed > 0
    # strip: the composed fields go, the bytes come back
    J.apply(sr["runs"], matrix, split, protocol=COMPOSED, strip=True, backup_dir=backup)
    assert not any(k.endswith("_v2h") for rec in _dx_records(sr) for k in rec["metrics"])
    for f in _files(sr):
        rel = "base/" + f.relative_to(C.arm_dir(sr["runs"], "base")).as_posix()
        assert man[rel] == _sha(f)


def test_composed_score_arm_one_judge_per_row(synthetic_runs):
    sr = synthetic_runs
    matrix, split, pairs, plan, level = _composed_setup(sr)
    J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies={"gpt-5-mini-v2": level})
    args = ["--all", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
            "--split", str(sr["split"]), "--profiles", str(sr["profiles"]),
            "--expect-cases", "12", "--n-boot", "200"]
    assert SA.main(args + ["--protocol", "v2-41mini"]) == 0
    adir = C.arm_dir(sr["runs"], "base")
    v2m_sha = _sha(adir / "per_case_v2m.parquet")
    J.apply(sr["runs"], matrix, split, protocol=COMPOSED)
    assert SA.main(args + ["--protocol", COMPOSED]) == 0
    import pandas as pd
    df = pd.read_parquet(adir / "per_case_v2h.parquet")
    dx = df[df.is_dx == 1]
    a, b = dx["j_gpt41mini_v2_t_reward"], dx["j_gpt5mini_v2_t_reward"]
    assert len(dx) > 0 and bool((a.notna() ^ b.notna()).all())        # exactly one judge per diagnosis
    assert (dx["unjudged"] == 0).all()
    sc = C.read_json(adir / "scores_v2h.json")
    assert sc["protocol"]["name"] == COMPOSED and sc["protocol"]["fields_suffix"] == "_v2h"
    assert sc["solvable"]["judges"]["pairwise_acc_lenient_agreement"] == {"gpt41mini_v2~gpt5mini_v2": None}
    assert _sha(adir / "per_case_v2m.parquet") == v2m_sha
    m = pd.read_parquet(adir / "per_case_v2m.parquet")
    moved = int((df.dx_t_reward_median.fillna(-1) != m.dx_t_reward_median.fillna(-1)).sum())
    assert moved > 0                                          # a relevel moved at least one reward


def test_keys_file_restricts_and_refuses_unknown_keys(synthetic_runs, tmp_path):
    sr = synthetic_runs
    _, _, pairs = _setup(sr)
    keys = sorted(pairs)[:2]
    kf = tmp_path / "keys.txt"
    kf.write_text("\n".join(keys) + "\n", encoding="utf-8")
    assert J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies=_replies_for(pairs, ["gpt-5-mini-v2"]),
                   keys_file=kf) == 0
    assert set(J.load_details(J.cache_dir(sr["runs"]), "gpt-5-mini-v2")) == set(keys)
    kf.write_text("\n".join(keys + ["deadbeef"]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="not in pairs.jsonl"):
        J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies=_replies_for(pairs, ["gpt-5-mini-v2"]), keys_file=kf)


def test_arm_dir_alias_file(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    assert C.arm_dir(runs, "x") == runs / "x"
    C.write_json(runs / C.ARM_DIRS_NAME, {"x": "x-folder"})
    assert C.arm_dir(runs, "x") == runs / "x-folder" and C.arm_dir(runs, "y") == runs / "y"
    C.write_json(runs / C.ARM_DIRS_NAME, ["not", "a", "map"])
    with pytest.raises(SystemExit, match="arm_id: folder"):
        C.arm_dir(runs, "x")


def test_ood_scorers_refuse_the_composed_protocol(tmp_path):
    import compare_ood as CO
    import score_ood as SO
    with pytest.raises(SystemExit, match="no OOD path"):
        SO.main(["--runs", str(tmp_path), "--protocol", COMPOSED])
    with pytest.raises(SystemExit, match="test-set only"):
        CO.main(["--protocol", COMPOSED])
