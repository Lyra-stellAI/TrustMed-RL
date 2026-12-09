"""Rubric-v2 judging (2026-09-07): the separate v2 judge registry, the
protocol switch (judges / acceptance bar / metrics-field suffix), the
validated reply normaliser, the gpt-5* transport body, and the v2 outputs of
score_arm / make_tables — all offline, canned replies, no keys.

The frozen v1 path is asserted UNCHANGED throughout: PANEL, the v1 prompt
bytes, the v1 metric fields, scores.json / per_case.parquet / tables/."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C            # noqa: E402
import conftest as F          # noqa: E402
import judge_adapter as JA    # noqa: E402
import judge_pairs as J       # noqa: E402
import make_tables as T       # noqa: E402
import panel_judge as pj      # noqa: E402
import score_arm as SA        # noqa: E402
from test_baselines_judge_pairs import canned, full_verdict, none_verdict, reply  # noqa: E402

CORE_ADAPTER = HERE.parents[2] / "GRPO" / "core" / "judge_adapter.py"   # ICLR_Submission/GRPO/core
V1_TEMPLATE_SHA = "d5a7cdb4cd423222"    # sha256[:16] of Reward._JUDGE_INSTRUCTIONS, 2026-09-07
V2_TEMPLATE_SHA = "849cbec5b4f7268e"    # = the RL reward's rubric_sha (GRPO/docs/judge_rubric_v2_prompt.md)


# --------------------------------------------------------------------------- #
# rubric + registry
# --------------------------------------------------------------------------- #

def test_v1_bytes_frozen_and_v2_is_v1_plus_addendum():
    assert JA.rubric_sha("v1") == V1_TEMPLATE_SHA
    assert JA.rubric_sha("v2") == V2_TEMPLATE_SHA
    assert JA.rubric_template("v2") == JA.rubric_template("v1") + JA.RUBRIC_V2_ADDENDUM
    assert JA.judge_prompt("g", "p") == JA.judge_prompt("g", "p", rubric="v1")
    v2 = JA.judge_prompt("Type {A} disease", "B", rubric="v2")
    assert "Type {A} disease" in v2 and "Strict entity rule" in v2
    assert "Strict entity rule" not in JA.judge_prompt("g", "p")
    with pytest.raises(ValueError):
        JA.rubric_template("v3")


def test_addendum_is_byte_identical_to_the_rl_reward_copy():
    if not CORE_ADAPTER.is_file():
        pytest.skip("GRPO/core not beside this package (self-contained install)")
    src = CORE_ADAPTER.read_text(encoding="utf-8")
    i = src.index('RL_RUBRIC_ADDENDUM = """') + len('RL_RUBRIC_ADDENDUM = """')
    j = src.index('"""\n', i)
    assert src[i:j] == JA.RUBRIC_V2_ADDENDUM


def test_registry_is_separate_and_protocols_resolve():
    assert tuple(pj.PANEL) == C.PANEL_JUDGES                       # the frozen v1 invariant
    assert not (set(pj.PANEL_V2) & set(pj.PANEL))
    assert set(pj.ALL_JUDGES) == set(pj.PANEL) | set(pj.PANEL_V2)
    for name, p in C.PROTOCOLS.items():
        assert set(p["judges"]) <= set(pj.ALL_JUDGES), name
        assert all(j in C.JUDGE_SLUGS for j in p["judges"]), name
        assert C.protocol(name)["name"] == name
    assert C.protocol("v1")["suffix"] == "" and C.protocol("v1")["min_judges"] == 3
    assert C.protocol("v2-primary") == {"judges": ("gpt-5-mini-v2",), "min_judges": 1,
                                        "suffix": "_v2", "rubric": "v2", "name": "v2-primary"}
    # 2026-09-12: the gpt-4.1-mini rubric-v2 protocol (the paper's baseline-table metric)
    assert C.protocol("v2-41mini") == {"judges": ("gpt-4.1-mini-v2",), "min_judges": 1,
                                       "suffix": "_v2m", "rubric": "v2", "name": "v2-41mini"}
    assert pj.judge_spec("gpt-4.1-mini-v2") == {"provider": "openai", "model": "gpt-4.1-mini",
                                                "rubric": "v2", "parse": "normalized"}
    assert "gpt-4.1-mini-v2" in C.JUDGE_SLUGS and C.JUDGE_SLUGS["gpt-4.1-mini-v2"] != C.JUDGE_SLUGS["gpt-4.1-mini"]
    with pytest.raises(SystemExit):
        C.protocol("v9")
    with pytest.raises(KeyError):
        pj.judge_spec("nobody")
    for j in pj.PANEL_V2:
        assert pj.judge_spec(j)["rubric"] == "v2" and pj.judge_spec(j)["parse"] == "normalized"
    assert pj.judge_spec("gemma-4-26b-a4b-v2")["served_name"] == "gemma-4-26b-a4b"


# --------------------------------------------------------------------------- #
# transports + parsing
# --------------------------------------------------------------------------- #

def test_reasoning_body_has_no_temperature_and_v1_body_is_unchanged():
    body = pj._openai_reasoning_body("gpt-5-mini", "P")
    assert body == {"model": "gpt-5-mini", "max_completion_tokens": pj.REASONING_MAX_COMPLETION_TOKENS,
                    "messages": [{"role": "user", "content": "P"}]}
    v1 = pj._openai_body("gpt-4.1-mini", "P")
    assert v1["max_tokens"] == pj.JUDGE_MAX_TOKENS and v1["temperature"] == pj.OPENAI_TEMPERATURE
    assert "max_completion_tokens" not in v1


def test_reasoning_live_sends_the_reasoning_body(monkeypatch):
    seen = []

    class _Msg:
        content = '{"gt_count": 1, "pred_count": 1, "matches": []}'

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kw):
            seen.append(kw)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr(pj, "_openai_client", lambda: _Client())
    out = pj.openai_reasoning_live("gpt-5-mini", [("a", "P1"), ("b", "P2")])
    assert set(out) == {"a", "b"} and all(out.values())
    assert len(seen) == 2 and all("temperature" not in kw for kw in seen)
    assert all(kw["max_completion_tokens"] == pj.REASONING_MAX_COMPLETION_TOKENS for kw in seen)


def test_normalised_parse_applies_to_v2_judges_only():
    # a fenced object followed by a note that itself carries a brace: the
    # production (v1) parser spans first "{" to last "}" and fails; the validated
    # normaliser takes the fence (and drops an explicit no-match row)
    raw = ('<think>weighing it</think>```json {"gt_count": 1, "pred_count": 1, '
           '"matches": [{"level": "none", "ground_truth": "g", "predicted": "p"}]}``` '
           '(see {note})')
    assert pj.detail_from_reply(raw) is None
    d = pj.detail_from_reply(raw, normalize=True)
    assert d is not None and d["matched_count"] == 0 and d["t_reward"] == 0.0 and d["matches"] == []
    pairs = {"k1": ("g", "p")}
    details, status, raw_rows = pj.run_panel(pairs, ["gpt-4.1-mini", "gpt-5-mini-v2"], _replies={
        "gpt-4.1-mini": {"k1": raw}, "gpt-5-mini-v2": {"k1": raw}})
    assert "gpt-4.1-mini" not in details["k1"] and "gpt-5-mini-v2" in details["k1"]
    assert status["gpt-4.1-mini"]["parse_failed"] == 1 and status["gpt-5-mini-v2"]["parsed"] == 1
    assert {r["rubric"] for r in raw_rows if r["judge"] == "gpt-5-mini-v2"} == {"v2"}
    assert {r["rubric"] for r in raw_rows if r["judge"] == "gpt-4.1-mini"} == {"v1"}


def test_run_panel_builds_the_prompt_per_judge(monkeypatch):
    prompts = {}

    def spy(model, items):
        prompts[model] = items[0][1]
        return {cid: reply("FULL") for cid, _ in items}
    monkeypatch.setattr(pj, "openai_live", spy)
    monkeypatch.setattr(pj, "openai_reasoning_live", spy)
    pj.run_panel({"k": ("g", "p")}, ["gpt-4.1-mini", "gpt-5-mini-v2"], mode="live")
    assert prompts["gpt-4.1-mini"] == JA.judge_prompt("g", "p")
    assert prompts["gpt-5-mini"] == JA.judge_prompt("g", "p", rubric="v2")
    assert prompts["gpt-4.1-mini"] != prompts["gpt-5-mini"]


# --------------------------------------------------------------------------- #
# the cache, apply and the two protocols side by side
# --------------------------------------------------------------------------- #

def _setup(sr):
    matrix, split = C.load_matrix(sr["matrix"]), C.load_split(sr["split"], sr["profiles"], expect_n=12)
    J.collect(sr["runs"], matrix, split)
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    return matrix, split, pairs


def _replies_for(pairs, judges):
    def rep(r):
        if r["gold"] == r["pred"]:
            return json.dumps({"gt_count": 1, "pred_count": 1,
                               "matches": [{"level": "FULL", "ground_truth": r["gold"],
                                            "predicted": r["pred"]}]})
        return json.dumps({"gt_count": 1, "pred_count": 1, "matches": []})
    return {j: {k: rep(r) for k, r in pairs.items()} for j in judges}


def _onto(g, p):
    return full_verdict(g, p) if g == p else none_verdict(g, p)


def _dx_records(sr, arm="base"):
    for f in sorted(Path(C.arm_dir(sr["runs"], arm)).rglob("trajectories.jsonl")):
        for rec in C.iter_jsonl(f):
            if (rec.get("metrics") or {}).get("outcome_kind") == "dx":
                yield rec


def test_v2_judge_writes_only_its_own_cache(synthetic_runs):
    sr = synthetic_runs
    _, _, pairs = _setup(sr)
    replies = _replies_for(pairs, ["gpt-5-mini-v2"])
    assert J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies=replies) == 0
    cache = J.cache_dir(sr["runs"])
    assert (cache / "details" / "gpt-5-mini-v2.jsonl").is_file()
    assert not (cache / "details" / "gpt-4.1-mini.jsonl").exists()
    st = json.loads((cache / "status" / "gpt-5-mini-v2.json").read_text(encoding="utf-8"))
    assert st["rubric"] == "v2" and st["rubric_sha"] == V2_TEMPLATE_SHA and st["parse"] == "normalized"
    assert st["provider"] == "openai_reasoning" and st["model"] == "gpt-5-mini"
    # a v2 judge estimates on the v2 prompt (longer) and the reasoning output budget
    est = J.estimate(pairs, {"gpt-5-mini-v2": list(pairs), "gpt-4.1-mini": list(pairs)},
                     J.PRICES, "live")
    assert est["gpt-5-mini-v2"]["input_tokens"] > est["gpt-4.1-mini"]["input_tokens"]
    assert est["gpt-5-mini-v2"]["output_tokens"] == J.JUDGE_OUT_TOKENS_REASONING * len(pairs)
    assert est["gpt-4.1-mini"]["output_tokens"] == J.JUDGE_OUT_TOKENS * len(pairs)
    with pytest.raises(SystemExit, match="unknown judge"):
        J.judge(sr["runs"], ["gpt-5-mini"], _replies=replies)


def test_apply_v2_primary_is_one_judge_and_never_touches_v1_fields(synthetic_runs):
    sr = synthetic_runs
    matrix, split, pairs = _setup(sr)
    J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies=_replies_for(pairs, ["gpt-5-mini-v2"]))
    J.ontology(sr["runs"], _check=_onto)
    report = J.apply(sr["runs"], matrix, split, protocol="v2-primary")
    assert report["base"]["dx"] > 0 and report["base"]["unjudged"] == 0
    for rec in _dx_records(sr):
        m = rec["metrics"]
        assert "panel" not in m and "fused_t_reward" not in m and "judging" not in m
        assert m["panel_v2"]["n_judges"] == 1 and m["panel_v2"]["unjudged"] is False
        assert m["judging_v2"]["protocol"] == "v2-primary" and m["judging_v2"]["rubric"] == "v2"
        assert m["judging_v2"]["rubric_sha"] == V2_TEMPLATE_SHA and m["judging_v2"]["min_judges"] == 1
        assert m["fused_lojo_v2"] == {"gpt-5-mini-v2": None}       # nothing to leave out
        correct = m["pair_key"] == C.pair_key(str(split.loc[rec["meta"]["pmcid"], "orpha_name"]),
                                              str(split.loc[rec["meta"]["pmcid"], "orpha_name"]))
        assert m["fused_t_reward_v2"] == (1.0 if correct else 0.0)
    snapshot = {rec["meta"]["pmcid"] + str(rec["meta"].get("rollout_idx", 0)) + rec.get("segment", ""):
                json.dumps({k: v for k, v in rec["metrics"].items() if k.endswith("_v2")}, sort_keys=True)
                for rec in _dx_records(sr)}
    # now the frozen v1 panel on the same records: v1 fields appear, _v2 fields stay byte-identical
    v1 = _replies_for(pairs, list(C.PANEL_JUDGES))
    for j in C.PANEL_JUDGES:
        J.judge(sr["runs"], [j], mode="live", medgemma_url="http://x/v1", _replies=v1)
    J.apply(sr["runs"], matrix, split)
    after = {}
    for rec in _dx_records(sr):
        m = rec["metrics"]
        assert m["panel"]["n_judges"] == 3 and "judging" in m and "fused_t_reward" in m
        assert "protocol" not in m["judging"]                       # v1 block unchanged in shape
        after[rec["meta"]["pmcid"] + str(rec["meta"].get("rollout_idx", 0)) + rec.get("segment", "")] = \
            json.dumps({k: v for k, v in m.items() if k.endswith("_v2")}, sort_keys=True)
    assert after == snapshot
    st = J.status(sr["runs"], protocol="v2-primary")
    assert st["protocol"] == "v2-primary" and list(st["judges"]) == ["gpt-5-mini-v2"]
    assert st["fully_judged"] == len(pairs)


def test_thin_v2_panel_is_unjudged_under_its_own_suffix(synthetic_runs):
    sr = synthetic_runs
    matrix, split, pairs = _setup(sr)
    two = ["gpt-5-mini-v2", "claude-sonnet-5-v2"]
    J.judge(sr["runs"], two, _replies=_replies_for(pairs, two))
    J.ontology(sr["runs"], _check=_onto)
    report = J.apply(sr["runs"], matrix, split, protocol="v2-panel")
    assert report["base"]["judged"] == 0 and report["base"]["unjudged"] == report["base"]["dx"]
    for rec in _dx_records(sr):
        m = rec["metrics"]
        assert m["panel_v2p"]["unjudged"] is True and m["panel_v2p"]["n_judges"] == 2
        assert "fused_t_reward_v2p" not in m and "panel_v2" not in m and "panel" not in m
    # the third v2 judge lands (a local one: served under its own name) -> judged
    J.judge(sr["runs"], ["gemma-4-26b-a4b-v2"], medgemma_url="http://x/v1",
            _replies=_replies_for(pairs, ["gemma-4-26b-a4b-v2"]))
    report = J.apply(sr["runs"], matrix, split, protocol="v2-panel")
    assert report["base"]["unjudged"] == 0
    for rec in _dx_records(sr):
        assert rec["metrics"]["panel_v2p"]["n_judges"] == 3
        assert set(rec["metrics"]["fused_lojo_v2p"]) == set(C.PANEL_V2)


def test_local_v2_judge_is_addressed_by_its_served_name(synthetic_runs, monkeypatch):
    sr = synthetic_runs
    _, _, pairs = _setup(sr)
    seen = {}

    def spy(sub, judges, **kw):
        seen[judges[0]] = kw.get("medgemma_model")
        return ({k: {judges[0]: {"t_reward": 1.0, "gt_count": 1, "pred_count": 1,
                                 "full_count": 1, "core_count": 0, "partial_count": 0,
                                 "matched_count": 1, "matches": []}} for k in sub},
                {judges[0]: {"state": "ok", "requested": len(sub), "parsed": len(sub),
                             "parse_failed": 0, "missing": 0}}, [])
    monkeypatch.setattr(pj, "run_panel", spy)
    J.judge(sr["runs"], ["gemma-4-26b-a4b-v2", "medgemma-27b"], medgemma_url="http://x/v1",
            _replies={"gemma-4-26b-a4b-v2": {}, "medgemma-27b": {}})
    assert seen == {"gemma-4-26b-a4b-v2": "gemma-4-26b-a4b", "medgemma-27b": J.MEDGEMMA_SERVED_NAME}


# --------------------------------------------------------------------------- #
# score_arm + make_tables under v2-primary
# --------------------------------------------------------------------------- #

def _score_v2(sr):
    matrix, split, pairs = _setup(sr)
    J.judge(sr["runs"], ["gpt-5-mini-v2"], _replies=_replies_for(pairs, ["gpt-5-mini-v2"]))
    J.ontology(sr["runs"], _check=_onto)
    J.apply(sr["runs"], matrix, split, protocol="v2-primary")
    args = ["--all", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
            "--split", str(sr["split"]), "--profiles", str(sr["profiles"]),
            "--expect-cases", "12", "--n-boot", "200"]
    assert SA.main(args + ["--protocol", "v2-primary"]) == 0
    return matrix, split


def test_score_arm_v2_primary_writes_suffixed_outputs_only(synthetic_runs):
    sr = synthetic_runs
    _score_v2(sr)
    adir = C.arm_dir(sr["runs"], "base")
    assert (adir / "scores_v2.json").is_file() and (adir / "per_case_v2.parquet").is_file()
    assert not (adir / "scores.json").exists() and not (adir / "per_case.parquet").exists()
    sc = C.read_json(adir / "scores_v2.json")
    assert sc["protocol"] == {"name": "v2-primary", "judges": ["gpt-5-mini-v2"], "min_judges": 1,
                              "rubric": "v2", "rubric_sha": V2_TEMPLATE_SHA, "fields_suffix": "_v2"}
    assert sc["inputs"]["min_panel_judges"] == 1 and sc["unjudged"]["n"] == 0
    assert list(sc["solvable"]["lojo_all"]) == ["gpt-5-mini-v2"] and sc["solvable"]["lojo_all"]["gpt-5-mini-v2"] is None
    jb = sc["solvable"]["judges"]
    assert set(jb) == {"gpt-5-mini-v2", "pairwise_acc_lenient_agreement", "n_judged_dx"}
    assert jb["pairwise_acc_lenient_agreement"] == {}
    # the primary equals the hand computation: per case, mean over passes of (1.0 correct dx, else 0)
    expect = {}
    for p in F.SOLVABLE:
        vals = [1.0 if sr["kinds"][("base", s, "clean", p)] == "dx" else 0.0 for s in (0, 1)]
        expect[p] = sum(vals) / 2
    assert sc["solvable"]["fused_primary"]["mean"] == pytest.approx(sum(expect.values()) / len(expect), abs=1e-4)
    import pandas as pd
    df = pd.read_parquet(adir / "per_case_v2.parquet")
    assert "j_gpt5mini_v2_t_reward" in df.columns and "fused_lojo_gpt5mini_v2" in df.columns
    assert "j_gpt41mini_t_reward" not in df.columns
    # the v1 scorer sees NO v1 verdict on these records (applied under v2 only):
    # every diagnosis is unjudged (NaN, counted), never silently scored from _v2
    v1 = SA.score_arm(C.get_arm(C.load_matrix(sr["matrix"]), "base"), sr["runs"],
                      C.load_split(sr["split"], sr["profiles"], expect_n=12),
                      C.load_manifest(sr["manifest"]), allow_partial=False, pricing=None,
                      n_boot=50, seed=1, judge_cache_sha1=None)["scores"]
    assert v1["unjudged"]["n"] == v1["unjudged"]["n_dx"] == sc["unjudged"]["n_dx"] > 0
    assert v1["solvable"]["fused_primary"]["n_episodes"] < sc["solvable"]["fused_primary"]["n_episodes"]
    assert "protocol" not in v1


def test_make_tables_v2_primary(synthetic_runs, tmp_path):
    sr = synthetic_runs
    _score_v2(sr)
    out = tmp_path / "t"
    rc = T.main(["--reference", "base", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
                 "--out", str(out), "--min-n", "2", "--n-boot", "200", "--protocol", "v2-primary"])
    assert rc == 0
    assert not (out / "table_lojo.md").exists()                     # one judge: nothing to leave out
    judges_md = (out / "table_judges.md").read_text(encoding="utf-8")
    assert "gpt-5-mini-v2 t_reward" in judges_md and "Agreement" not in judges_md
    caps = C.read_json(out / "captions.json")
    assert "table_lojo" not in caps or "table_lojo" in caps       # caption may exist; table must not
    assert "v2-primary" in caps["table1_main"] and "gpt-5-mini-v2" in caps["table1_main"]
    assert "LOJO = leave-own-judge-out" not in caps["table1_main"]
    assert "the single judge" in caps["table_diagnosis_metrics"]
    prov = C.read_json(out / "provenance.json")
    assert prov["protocol"]["name"] == "v2-primary" and prov["protocol"]["fields_suffix"] == "_v2"
    assert prov["scores"]["base"]["path"].endswith("scores_v2.json")
    # default output dir carries the suffix
    rc = T.main(["--reference", "base", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
                 "--min-n", "2", "--n-boot", "200", "--protocol", "v2-primary"])
    assert rc == 0 and (Path(sr["runs"]) / "tables_v2" / "table1_main.md").is_file()
    assert not (Path(sr["runs"]) / "tables").exists()
