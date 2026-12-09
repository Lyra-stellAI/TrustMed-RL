"""The `gpt-5-mini-v2` judge: registered, selectable, correct -- and NOT the default.

2026-09-11, two decisions in one day. First "swapping the RL judge from gpt-4.1-mini to gpt-5-mini": the eval's
2026-09-03 validated judge is `gpt-5-mini-v2` = gpt-5-mini + the strict-entity rubric + the normalising parser
(`Eval/code/panel_judge.py` PANEL_V2 / PROTOCOLS["v2-primary"]), and the RL prompt already carried that rubric
(`judge_adapter.RL_RUBRIC_ADDENDUM` is byte-identical to the eval's `RUBRIC_V2_ADDENDUM`, J12), so the swap was
three things and no rubric change: the model, the request body a reasoning model needs (`max_completion_tokens`,
NO temperature), and the normalising parse.

Then "把 reward 退回 4.1-mini" (Amber, 23:41): the TEST-SET eval runs gpt-4.1-mini, and the reward must be the
same scorer as the number the paper reports -- a policy optimises what it is paid. So the default went back
(J2) and everything else here stays: the v2 judge is the better one under the same rubric (100-pair ontology
set: 89 vs 81 correct, 1 vs 0 false hits, 10 vs 19 false misses of 60 expected hits), and moving to it is a
BOTH-SIDES change, which is what this file keeps ready and tested.

The frozen v1 panel stays exactly as it was: `PANEL` keeps its three ids and `test_live_panel.py` (which iterates it)
must not see a new member.

Path-agnostic: `python tests/test_judge_gpt5_mini.py`.
"""
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import live_panel as lp                                      # noqa: E402
import panel_judge as pj                                     # noqa: E402

TMP = Path(tempfile.mkdtemp())
FAILED: list[str] = []
V2 = "gpt-5-mini-v2"
V1 = "gpt-4.1-mini"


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


def canned_check(verdict="FULL", confidence="high"):
    def check(a, b):
        return {"verdict": verdict, "confidence": confidence, "direction": None, "depth": None,
                "per_source": {"mondo": {"a": {"match": "label"}, "b": {"match": "label"}}}}
    return check


def one_call(text, usage=None):
    """A canned (judge, prompt) -> (text, usage) provider."""
    def call(judge, prompt):
        return text, (usage or {"input_tokens": 550, "output_tokens": 600})
    return call


def panel(judges, call, check=None, **kw):
    kw.setdefault("cache_path", TMP / f"c_{len(FAILED)}_{time.time_ns()}.jsonl")
    kw.setdefault("raw_out", TMP / "raw.jsonl")
    kw.setdefault("retry_backoff", 0.0)
    return lp.LivePanel(judges=list(judges), _call=call, _check=check or canned_check(), **kw)


# the reply shape a reasoning judge actually returns: a <think> block, the JSON in a fence, an explicit
# no-match row the rubric does not use, and a trailing note whose braces break the v1 "outermost braces" read
FENCED = """<think>Fabry and Fabry are the same entity, so this is a full match.</think>
```json
{"gt_count": 1, "pred_count": 1, "matches": [
  {"level": "full", "ground_truth": "Fabry disease", "predicted": "Fabry disease"},
  {"level": "none", "ground_truth": "cardiomyopathy", "predicted": "-"}]}
```
Note: scored under the strict-entity rule {see rubric section 4}."""

PLAIN = json.dumps({"gt_count": 1, "pred_count": 1,
                    "matches": [{"level": "full", "ground_truth": "Fabry disease",
                                 "predicted": "Fabry disease"}]})


@section("J1 registry: gpt-5-mini-v2 registered, frozen PANEL untouched")
def _j1():
    assert list(pj.PANEL) == [V1, "claude-sonnet-5", "medgemma-27b"], list(pj.PANEL)
    spec = pj.PANEL_V2[V2]
    assert spec["provider"] == "openai_reasoning", spec
    assert spec["model"] == "gpt-5-mini", spec
    assert spec["parse"] == "normalized", spec
    assert set(pj.ALL_JUDGES) == set(pj.PANEL) | set(pj.PANEL_V2)
    assert pj.judge_spec(V2) == spec
    assert pj.judge_spec(V1)["provider"] == "openai"
    try:
        pj.judge_spec("gpt-9")
        raise AssertionError("unknown judge must be refused")
    except (ValueError, KeyError):
        pass


@section("J2 the online default is the model the test-set eval runs")
def _j2():
    # 2026-09-11 (Amber): reward judge == test-set eval judge. gpt-5-mini-v2 stays registered and
    # selectable (it is the better judge under the same rubric); switching is a BOTH-SIDES change.
    assert lp.DEFAULT_JUDGES == (V1,), lp.DEFAULT_JUDGES
    assert V2 in pj.ALL_JUDGES, "the v2 judge must stay selectable"


@section("J3 credentials: openai_reasoning needs OPENAI_API_KEY")
def _j3():
    assert lp.required_env([V2]) == {"OPENAI_API_KEY"}, lp.required_env([V2])
    had = os.environ.pop("OPENAI_API_KEY", None)
    try:
        try:
            lp.check_reachable([V2], None)
            raise AssertionError("missing key must be refused")
        except RuntimeError as e:
            assert "OPENAI_API_KEY" in str(e), e
        os.environ["OPENAI_API_KEY"] = "sk-test"
        lp.check_reachable([V2], None)                 # reachable with the key, no endpoint needed
        try:
            lp.check_reachable(["gpt-9"], None)
            raise AssertionError("unknown judge must be refused")
        except ValueError:
            pass
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
        if had is not None:
            os.environ["OPENAI_API_KEY"] = had


class FakeOpenAI:
    """Records the request body; returns one reply with usage."""

    def __init__(self, text=PLAIN, reasoning_tokens=0):
        self.kwargs = None
        self.text, self.reasoning_tokens = text, reasoning_tokens

        outer = self

        class _Completions:
            def create(self, **kwargs):
                outer.kwargs = kwargs
                msg = type("M", (), {"content": outer.text})()
                choice = type("C", (), {"message": msg})()
                usage = type("U", (), {"prompt_tokens": 550, "completion_tokens": 600})()
                return type("R", (), {"choices": [choice], "usage": usage})()
        self.chat = type("Chat", (), {"completions": _Completions()})()


@section("J4 reasoning body: max_completion_tokens, no temperature, no max_tokens")
def _j4():
    p = panel([V2], one_call(PLAIN))
    fake = FakeOpenAI()
    p._clients["openai_reasoning"] = fake
    text, usage = p._provider_call(V2, "prompt")
    k = fake.kwargs
    assert k["model"] == "gpt-5-mini", k
    assert k["max_completion_tokens"] == pj.REASONING_MAX_COMPLETION_TOKENS, k
    assert "temperature" not in k, k                   # a reasoning model 400s on a non-default value
    assert "max_tokens" not in k, k
    assert text == PLAIN and usage == {"input_tokens": 550, "output_tokens": 600}, (text, usage)


@section("J5 the v1 judge's body is unchanged")
def _j5():
    p = panel([V1], one_call(PLAIN))
    fake = FakeOpenAI()
    p._clients["openai"] = fake
    p._provider_call(V1, "prompt")
    k = fake.kwargs
    assert k["model"] == V1 and k["max_tokens"] == lp.JUDGE_MAX_TOKENS, k
    assert k["temperature"] == 0.0, k
    assert "max_completion_tokens" not in k, k


@section("J6 pricing: gpt-5-mini priced, reasoning output estimated")
def _j6():
    assert lp.PRICES_PER_M["gpt-5-mini"] == (0.25, 2.00), lp.PRICES_PER_M.get("gpt-5-mini")
    c = lp.usage_cost("gpt-5-mini", {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert abs(c - 2.25) < 1e-9, c
    v2 = lp.estimate_pair_cost([V2])
    v1 = lp.estimate_pair_cost([V1])
    # reasoning tokens are billed as output: the estimate must use the larger count, not the 120 a v1 reply costs
    want = (lp.EST_INPUT_TOKENS * 0.25 + lp.EST_OUTPUT_TOKENS_REASONING * 2.00) / 1e6
    assert abs(v2 - want) < 1e-12, (v2, want)
    assert v2 > v1, (v2, v1)


@section("J7 normalising parse: <think>, fence and no-match rows; v1 parse untouched")
def _j7():
    assert pj.detail_from_reply(FENCED) is None                  # v1 read: outermost braces -> invalid JSON
    d = pj.detail_from_reply(FENCED, normalize=True)
    assert d is not None and d["t_reward"] == 1.0, d
    assert [m["level"] for m in d["matches"]] == ["full"], d["matches"]   # the "none" row was dropped
    txt, info = pj.normalize_reply(FENCED)
    assert info["fenced"] and info["dropped_no_match_rows"] == 1 and info["changed"], info
    assert pj.strip_reasoning("<think>x</think>ok") == "ok"
    # a clean reply is parsed identically with and without the normaliser
    assert pj.detail_from_reply(PLAIN) == pj.detail_from_reply(PLAIN, normalize=True)


@section("J8 end to end: the 5-mini judge scores a reply only its parse can read")
def _j8():
    p = panel([V2], one_call(FENCED))
    b = p.score("Fabry disease", "Fabry disease")
    assert b["dx_score"] == 1.0, b
    assert b["dx_scorer"] == lp.DX_SCORER_PANEL, b
    assert b["n_judges"] == 1, b
    # the same reply under the v1 judge never parses -> the ontology fallback prices it
    q = panel([V1], one_call(FENCED))
    b1 = q.score("Fabry disease", "Fabry disease")
    assert b1["dx_scorer"] == lp.DX_SCORER_FALLBACK, b1


@section("J9 the cache key changes with the judge")
def _j9():
    a = panel([V2], one_call(PLAIN)).key("Fabry disease", "Fabry disease")
    b = panel([V1], one_call(PLAIN)).key("Fabry disease", "Fabry disease")
    assert a != b, "a v1 score must never be replayed for the v2 judge"


@section("J10 probe honours the judge's own parse mode")
def _j10():
    panel([V2], one_call(FENCED)).probe()                 # normalised: parses
    try:
        panel([V1], one_call(FENCED)).probe()
        raise AssertionError("the v1 judge must fail its probe on an unparseable reply")
    except RuntimeError:
        pass


@section("J11 offline path: the reasoning body is what run_panel would send")
def _j11():
    body = pj._openai_reasoning_body("gpt-5-mini", "p")
    assert body["max_completion_tokens"] == pj.REASONING_MAX_COMPLETION_TOKENS, body
    assert "temperature" not in body and "max_tokens" not in body, body
    assert body["messages"] == [{"role": "user", "content": "p"}], body
    v1body = pj._openai_body(V1, "p")
    assert v1body["temperature"] == pj.OPENAI_TEMPERATURE and v1body["max_tokens"] == pj.JUDGE_MAX_TOKENS, v1body


@section("J12 the RL rubric IS the eval's v2 rubric, so the -v2 id is honest")
def _j12():
    import judge_adapter as ja
    ev = (Path(__file__).resolve().parents[3] / "Eval" / "code" / "judge_adapter.py").read_text(
        encoding="utf-8", errors="replace")
    head = 'RUBRIC_V2_ADDENDUM = """'
    body = ev[ev.index(head) + len(head):]
    eval_addendum = body[:body.index('"""')]
    assert eval_addendum.replace("\r\n", "\n") == ja.RL_RUBRIC_ADDENDUM.replace("\r\n", "\n"), (
        "the RL addendum and the eval's v2 addendum have diverged: the online judge would no longer be "
        "reading the rubric its validation was measured under, and the -v2 id would be a lie")


@section("J13 launcher: the judge is stamped and guarded like any other contract knob")
def _j13():
    sh = (LH.parent / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    assert 'JUDGES="${JUDGES:-gpt-4.1-mini}"' in sh, "launcher default"
    assert '"JUDGE","JUDGES","PATIENT_MODEL"' in sh, "stamped in launch_knobs.json"
    assert '"$CONCLUDE_MODE" "$ZERO_WORKUP_WRONG" "$JUDGES"' in sh, "guard argv"
    assert '("JUDGES", k.get("JUDGES") or "gpt-4.1-mini", sys.argv[12]' in sh, \
        "a resume must refuse a silent judge swap (absent = the pre-09-11 judge)"
    # the judge is a self-service config knob: the menu of registered ids lives with the default
    cfg = (LH.parent / "launch" / "train_config.env").read_text(encoding="utf-8")
    assert 'JUDGES="${JUDGES:-gpt-4.1-mini}"' in cfg, "config default"
    for jid in ("gpt-4.1-mini", "gpt-5-mini-v2", "claude-sonnet-5", "medgemma-27b"):
        assert jid in cfg, f"{jid} missing from the config menu"
    assert "PATIENT_MODEL" in cfg, "the simulated patient belongs beside the judge, marked as not-the-judge"
    full = (LH.parent / "launch" / "configs" / "full256.env").read_text(encoding="utf-8")
    assert 'JUDGES="${JUDGES:-gpt-4.1-mini}"' in full, "a run pins its judge with its other contract knobs"
    # ONE default in the shell layer (2026-09-12 cleanup): wrappers pass the knob through instead of
    # restating it, which is how one of them silently ends up judging with another model.
    L = LH.parent / "launch"
    declared = [f.name for f in sorted(L.glob("*.sh"))
                if 'JUDGES="${JUDGES:-' in f.read_text(encoding="utf-8")]
    assert declared == ["run_rl.sh"], f"the shell default belongs to run_rl.sh alone, found {declared}"
    for wrapper in ("run_full256.sh", "eval_candidate.sh"):
        t = (L / wrapper).read_text(encoding="utf-8")
        assert "export JUDGE" in t, f"{wrapper} must still export the knob for the trainer"
        # every entry point reads the same central config, so a TRAIN_CONFIG that moves
        # the judge cannot move it for training only
        assert '[[ -n "${TRAIN_CONFIG:-}" ]] && source "$TRAIN_CONFIG"' in t, f"{wrapper} ignores TRAIN_CONFIG"
    # the other JUDGE_MODEL is a different scorer and must say so where it is defined
    ja = (LH / "judge_adapter.py").read_text(encoding="utf-8")
    assert "NOT the online reward judge" in ja, "judge_adapter.JUDGE_MODEL needs its disclaimer"


@section("J14 a reasoning judge gets the long client timeout, the v1 judge keeps the short one")
def _j14():
    had = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "sk-test"
    try:
        p = panel([V2], one_call(PLAIN))
        # 120 s is tuned for a ~3 s judge; a timeout costs RETRY_ATTEMPTS paid calls before the fallback
        assert p._client("openai_reasoning").timeout == 600.0, p._client("openai_reasoning").timeout
        assert p._client("openai").timeout == 120.0, p._client("openai").timeout
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
        if had is not None:
            os.environ["OPENAI_API_KEY"] = had


@section("J15 a continuation is guarded against the PARENT run's contract")
def _j15():
    sh = (LH.parent / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    # a continuation runs in a fresh RUN_DIR, so the knobs to compare against are the resumed run's
    assert 'KNOBS_GUARD="$RUN_DIR/launch_knobs.json"' in sh, "guard source"
    assert 'PARENT_KNOBS="$(dirname "$(dirname "$RESUME_FROM")")/launch_knobs.json"' in sh, \
        "the parent run dir is two levels up from <parent>/ckpt/global_step_N"
    assert 'if [[ -f "$KNOBS_GUARD" ]]; then' in sh, "the guard reads whichever file was resolved"
    assert 'python3 - "$KNOBS_GUARD" "$BLIND_CAP_MODE"' in sh, "the guard is fed the resolved file"


@section("J16 the reasoning transports resolve every name they use (no network)")
def _j16():
    # the port's one real bug was a constant left behind in the eval copy: openai_reasoning_live
    # referenced REASONING_LIVE_WORKERS, which only failed on the first live judge call. An empty
    # item list builds the client and the thread pool and calls no API.
    had = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "sk-test"
    try:
        assert pj.openai_reasoning_live("gpt-5-mini", []) == {}
        assert pj.openai_live("gpt-4.1-mini", []) == {}
        assert isinstance(pj.REASONING_LIVE_WORKERS, int) and pj.REASONING_LIVE_WORKERS > 0
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
        if had is not None:
            os.environ["OPENAI_API_KEY"] = had
    import inspect
    src = inspect.getsource(pj.openai_reasoning_batch)
    assert "body_of=_openai_reasoning_body" in src, src


print("\nFAILED:", FAILED if FAILED else "none")
sys.exit(1 if FAILED else 0)
