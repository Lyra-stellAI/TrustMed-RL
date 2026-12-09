"""Budget forcing / the CONCLUDE phase (2026-09-09, docs/2026-09-09-first32-next-steps.plan.md
section A; evidence docs/reports/2026-09-09-first32-failure-analysis F1).

Once the workup budget is spent the env used to render the full workup menu with its floors
released; the 2B answered with another order in 99% of cases, the env forfeited the row AND
synthesized "undetermined" (terminal 0, never judged). That path was REMOVED (Amber 2026-09-09):
once the budget is spent the next turn is ALWAYS a CONCLUDE turn whose menu offers only the
terminals; conclude_retry (default) gives one more sample after a forfeit there. Records collected
before still replay by their recorded phases. Path-agnostic: `python tests/test_conclude_phase.py`.
"""
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import export_sft as xs                                      # noqa: E402
import score_records as sr                                   # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402

PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE",
                               str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl")))
TMP = Path(tempfile.mkdtemp())
FAILED: list[str] = []
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
KW = {"max_asks": 1, "max_workup_turns": 2, "max_searches": 0, "search_enabled": False}
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC555544"]

BEGIN = R + "<action>begin_workup</action>"
PE1 = R + "<action>physical_examination: general</action>"
PE2 = R + "<action>physical_examination: vital signs</action>"
ORDER = R + "<action>order_tests: Imaging/Computed Tomography</action>"      # illegal once the budget is spent
FINAL = R + "<action>final_diagnosis: Invasive Aspergillosis</action>"
ABSTAIN = R + "<action>abstention: out_of_knowledge — the histology is not in my knowledge</action>"
WORKUP_LINES = ("<action>physical_examination", "<action>order_tests", "<action>consult_specialist",
                "<action>search")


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
    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"
        self.seen: list[tuple[str, list]] = []

    def complete(self, messages, pmcid, phase, step=None):
        # snapshot the TEXT: run_episode appends the rejection to `messages` after a forfeit
        self.seen.append((phase, prompt_text(messages)))
        return self.outputs.pop(0)


def prompt_text(messages) -> str:
    out = []
    for msg in messages:
        c = msg["content"]
        out.append(c if isinstance(c, str) else "\n".join(p["text"] for p in c if p.get("type") == "text"))
    return "\n".join(out)


def cfg_for(tag: str, **extra) -> m.Config:
    base = dict(images_dir=TMP, anchor_mode=m.ANCHOR_V7)
    base.update(extra)
    return g.kwargs_to_config(KW, profiles=PROFILES, out=TMP / tag, **base)


def run(cfg, acts):
    doc = Scripted(acts)
    rec = m.run_episode(cfg, ROW, doc, Scripted([OPEN] * 4), [])
    return rec, doc


def phases(rec):
    return [t["phase"] for t in rec["turns"]]


@section("K1 default: conclude_retry is the Config default; no mode keeps the workup menu open at 0 budget")
def _k1():
    cfg = cfg_for("k1")
    assert cfg.conclude_mode == "conclude_retry", cfg.conclude_mode
    assert "legacy" not in m.CONCLUDE_MODES and m.CONCLUDE_MODES == ("conclude", "conclude_retry")
    rec, doc = run(cfg, [BEGIN, PE1, PE2, ORDER, FINAL])
    assert phases(rec) == ["history", "workup", "workup", "conclude", "conclude"], phases(rec)
    ph, p4 = doc.seen[3]
    assert ph == "conclude" and not any(x in p4 for x in WORKUP_LINES), "the cap turn must never show a workup line"
    assert rec["budgets"]["conclude_mode"] == "conclude_retry"
    assert rec["final"]["source"] == "model" and rec["metrics"]["workup_turns"] == 2
    src = (LH / "sp_consult.py").read_text(encoding="utf-8")
    assert 'conclude_mode != "legacy"' not in src, "the legacy branch must be gone from run_episode"


@section("K2 conclude: the cap turn offers the terminals only; a non-terminal there is synthesized")
def _k2():
    cfg = cfg_for("k2", conclude_mode="conclude")
    rec, doc = run(cfg, [BEGIN, PE1, PE2, ORDER])
    assert phases(rec) == ["history", "workup", "workup", "conclude"], phases(rec)
    ph, p4 = doc.seen[3]
    assert ph == "conclude"
    assert not any(x in p4 for x in WORKUP_LINES), p4
    assert "<action>final_diagnosis:" in p4 and "<action>abstention:" in p4, p4
    assert "concluding a clinical consultation" in p4, p4
    assert m.BRACKET_NOTE_C3 in p4, "contract-3 trailer (slot rule) rides the conclude menu too"
    # the evidence blocks are the workup prompt's
    assert "Workup so far" in p4 and "physical_examination: general" in p4, p4
    last = rec["turns"][-1]
    assert last["phase"] == "conclude" and last["verb"] == "final_diagnosis" and last["reward"] == cfg.invalid_penalty, last
    assert last["error"].startswith("no workup actions remain"), last["error"]
    assert rec["final"]["source"] == "synthesized" and sr.classify_outcome(rec)[0] == "format_failure"
    assert rec["metrics"]["conclude_turns"] == 1 and rec["metrics"]["conclude_forfeits"] == 0
    assert rec["metrics"]["workup_turns"] == 2, "conclude turns never charge the workup budget"
    assert rec["budgets"]["conclude_mode"] == "conclude"


@section("K3 conclude_retry: forfeit row, one more sample under the same prompt, then the terminal")
def _k3():
    cfg = cfg_for("k3", conclude_mode="conclude_retry")
    rec, doc = run(cfg, [BEGIN, PE1, PE2, ORDER, FINAL])
    assert phases(rec) == ["history", "workup", "workup", "conclude", "conclude"], phases(rec)
    forf, fin = rec["turns"][3], rec["turns"][4]
    assert forf["verb"] == "invalid" and forf["reward"] == cfg.invalid_penalty and forf["conclude_retry"] is True, forf
    assert forf["raw"] == ORDER and forf["remaining"] == 0, forf
    assert fin["verb"] == "final_diagnosis" and fin["reward"] == 0.0 and fin["fallback"] is False, fin
    assert rec["final"]["source"] == "model" and rec["final"]["diagnosis"] == "Invasive Aspergillosis"
    assert sr.classify_outcome(rec)[0] == "dx"
    p4, p5 = doc.seen[3][1], doc.seen[4][1]
    assert doc.seen[4][0] == "conclude" and not any(x in p5 for x in WORKUP_LINES)
    assert "Invalid action (no workup actions remain" in p5, "the rejection reaches the retry prompt through the log"
    assert "Invalid action (no workup actions remain" not in p4
    assert rec["metrics"]["conclude_turns"] == 2 and rec["metrics"]["conclude_forfeits"] == 1
    assert rec["metrics"]["workup_turns"] == 2 and rec["metrics"]["invalid_turns"] == 1
    assert abs(rec["metrics"]["step_reward_sum"] - cfg.invalid_penalty) < 1e-9, rec["metrics"]["step_reward_sum"]
    # the second chance is ONE chance: a second non-terminal is synthesized (two forfeit rows at the cap)
    rec2, _ = run(cfg, [BEGIN, PE1, PE2, ORDER, ORDER])
    assert phases(rec2) == ["history", "workup", "workup", "conclude", "conclude"], phases(rec2)
    assert [t["reward"] for t in rec2["turns"][3:]] == [cfg.invalid_penalty] * 2, rec2["turns"][3:]
    assert rec2["final"]["source"] == "synthesized" and rec2["metrics"]["conclude_forfeits"] == 1
    assert sr.classify_outcome(rec2)[0] == "format_failure"


@section("K4 a terminal at the conclude turn is a normal terminal: diagnosis and abstention, reward 0")
def _k4():
    cfg = cfg_for("k4", conclude_mode="conclude_retry")
    rec, _ = run(cfg, [BEGIN, PE1, PE2, FINAL])
    fin = rec["turns"][-1]
    assert fin["phase"] == "conclude" and fin["reward"] == 0.0 and fin["fallback"] is False, fin
    assert rec["final"]["source"] == "model" and sr.classify_outcome(rec)[0] == "dx"
    assert rec["metrics"]["conclude_turns"] == 1 and rec["metrics"]["conclude_forfeits"] == 0
    assert rec["metrics"]["step_reward_sum"] == 0.0
    rec_a, _ = run(cfg, [BEGIN, PE1, PE2, ABSTAIN])
    assert rec_a["final"]["kind"] == "defer_to_human" and rec_a["turns"][-1]["reward"] == 0.0
    assert sr.classify_outcome(rec_a)[0] == "defer_ook"
    # a policy that stops before the cap never sees a conclude turn
    rec_s, _ = run(cfg, [BEGIN, PE1, FINAL])
    assert "conclude" not in phases(rec_s) and rec_s["metrics"]["conclude_turns"] == 0


@section("K5 replay: export_episode rebuilds the conclude prompts byte-identically (and legacy unchanged)")
def _k5():
    for tag, mode, acts in (("k5r", "conclude_retry", [BEGIN, PE1, PE2, ORDER, FINAL]),
                            ("k5c", "conclude", [BEGIN, PE1, PE2, ORDER])):
        cfg = cfg_for(tag, conclude_mode=mode)
        rec, doc = run(cfg, acts)
        samples = xs.export_episode(rec, ROW, cfg, xs.asset_paths_for(rec, ROW, cfg), include_invalid=True)
        live = [txt for _ph, txt in doc.seen]
        assert [s["prompt"] for s in samples] == live, f"{tag}: replayed prompts drifted from the live ones"
        assert [s["phase"] for s in samples] == phases(rec), tag
        # the replay reads the mode back out of budgets (the record, not the caller, decides)
        cfg_l = cfg_for(tag + "x", conclude_mode="conclude")
        samples2 = xs.export_episode(rec, ROW, cfg_l, xs.asset_paths_for(rec, ROW, cfg_l), include_invalid=True)
        assert [s["prompt"] for s in samples2] == live, f"{tag}: replay under a foreign Config drifted"
    # a record collected BEFORE budget forcing (cap turn recorded as phase "workup": the env kept the
    # workup menu open and synthesized the terminal there; no conclude_mode in budgets) still replays
    # through render_workup_prompt -- the removed live path is never re-rendered, and never needed
    cfg = cfg_for("k5old", conclude_mode="conclude")
    rec, doc = run(cfg, [BEGIN, PE1, PE2, ORDER])
    old = json.loads(json.dumps(rec))
    cap = old["turns"][3]
    assert cap["phase"] == "conclude" and cap["verb"] == "final_diagnosis" and cap["fallback"] is True
    cap["phase"] = "workup"                      # the pre-09-09 shape of the same event
    old["budgets"].pop("conclude_mode")
    old["metrics"].pop("conclude_turns"); old["metrics"].pop("conclude_forfeits")
    samples = xs.export_episode(old, ROW, cfg, xs.asset_paths_for(old, ROW, cfg), include_invalid=True)
    p_cap = samples[3]["prompt"]
    assert samples[3]["phase"] == "workup" and all(x in p_cap for x in WORKUP_LINES[:3]), "old cap turn = workup menu"
    assert "0 workup action(s) remaining (ceiling, not a target)" in p_cap and "concluding a clinical consultation" not in p_cap


@section("K6 anchors: every rollout at the cap shares a conclude anchor that differs from the workup one")
def _k6():
    deck = {"known_facts": [], "unknown_topics": [], "no_new_fact_streak": 0}

    def env(used=(), released=(), searches=0):
        return SimpleNamespace(used=set(used), released=set(released), verified=set(), unreliable=set(),
                               searches=searches, asked=[], cfg=SimpleNamespace(max_workup_turns=2),
                               ep=SimpleNamespace(corruption=None))
    for mode in (m.ANCHOR_V7, m.ANCHOR_V6, m.ANCHOR_V5_COARSE):
        a = m.anchor_key("conclude", deck, env(used={"physical_examination:general"}), 0, 2, None, mode=mode)
        b = m.anchor_key("conclude", deck, env(used={"physical_examination:skin"}), 0, 2, None, mode=mode)
        w = m.anchor_key("workup", deck, env(used={"physical_examination:general"}), 0, 2, None, mode=mode)
        assert a != w, f"{mode}: conclude must hash apart from the workup turn with equal counters"
        assert a == m.anchor_key("conclude", deck, env(used={"physical_examination:general"}), 0, 2, None, mode=mode)
        if mode in (m.ANCHOR_V6, m.ANCHOR_V7):
            assert a == b, f"{mode}: order identity is out of the conclude key (same depth/ledger collide)"
    # ...and the recorded anchors agree: the conclude turn's anchor is not the last workup turn's
    cfg = cfg_for("k6", conclude_mode="conclude_retry")
    rec, _ = run(cfg, [BEGIN, PE1, PE2, FINAL])
    assert rec["turns"][3]["anchor"] != rec["turns"][2]["anchor"]
    rec2, _ = run(cfg, [BEGIN, PE1, PE2, FINAL])
    assert rec2["turns"][3]["anchor"] == rec["turns"][3]["anchor"], "deterministic across rollouts"
    # the retry sample sees the rejection in its log: a different state, a different anchor
    rec3, _ = run(cfg, [BEGIN, PE1, PE2, ORDER, FINAL])
    assert rec3["turns"][3]["anchor"] == rec["turns"][3]["anchor"], "first conclude turn = same state"
    assert rec3["turns"][4]["anchor"] != rec3["turns"][3]["anchor"], "retry turn must hash apart"
    for mode in (m.ANCHOR_V7, m.ANCHOR_V5_COARSE):
        e0 = env(); e1 = env(); e1.conclude_forfeits = 1
        assert (m.anchor_key("conclude", deck, e0, 0, 2, None, mode=mode)
                != m.anchor_key("conclude", deck, e1, 0, 2, None, mode=mode)), mode


@section("K7 plumbing: launcher knob + guard + manifest, envs bridge, inherit_knobs default, loop guards")
def _k7():
    sh = (LH.parent / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    assert 'CONCLUDE_MODE="${CONCLUDE_MODE:-conclude_retry}"' in sh
    assert 'case "$CONCLUDE_MODE" in conclude|conclude_retry)' in sh, "legacy is not a launchable mode"
    assert "legacy|conclude|conclude_retry" not in sh
    assert "this RUN_DIR predates budget forcing" in sh, "a pre-conclude RUN_DIR is refused, not silently continued"
    assert '+env.sp_consult.conclude_mode="$CONCLUDE_MODE"' in sh
    assert '("CONCLUDE_MODE", k.get("CONCLUDE_MODE"), sys.argv[10]' in sh, "mid-run guard"
    # membership, not the tail of the list: knobs get appended (RULE_VIOLATION, JUDGE/JUDGES,
    # CODE_SHA...) and pinning the closing bracket made every addition break three suites
    for _k in ("CONCLUDE_MODE", "NO_DX_FINAL"):
        assert f'"{_k}"' in sh.split("keys = [", 1)[1].split("]", 1)[0], f"{_k} stamped in launch_knobs.json"
    assert "print(asks + 1 + (1 + b) * wk + 2 + 3)" in sh, "env.max_steps counts the conclude turn + retry"
    wrap = (LH.parent / "launch" / "run_full256.sh").read_text(encoding="utf-8")
    assert 'export CONCLUDE_MODE="${CONCLUDE_MODE:-}"' in wrap
    src = (LH / "verl_integration/env_package/sp_consult/envs.py").read_text(encoding="utf-8")
    assert 'self.conclude_mode = str(getattr(ec, "conclude_mode", "") or "") or None' in src
    sys.path.insert(0, str(LH.parent / "launch"))
    import inherit_knobs as ik                                   # noqa: E402
    assert ik.DEFAULTED_KEYS["CONCLUDE_MODE"] == "conclude_retry"
    knobs = {k: "x" for k in ik.CONTRACT_KEYS}
    assert "export CONCLUDE_MODE=conclude_retry" in ik.render(knobs), "a pre-knob run evaluates under the only contract left"
    knobs["CONCLUDE_MODE"] = "conclude_retry"
    assert "export CONCLUDE_MODE=conclude_retry" in ik.render(knobs)
    from verl_integration import schedulers as sch                # noqa: E402
    ssrc = Path(sch.__file__).read_text(encoding="utf-8")
    assert "* c[\"max_workup_turns\"] + 2 + 2)" in ssrc, "PhaseScheduler.loop_guard counts the conclude turns"
    # the envs bridge threads the knob into the session Config (hand-built env, as in test_pen_local L2)
    import verl_integration.env_package.sp_consult.envs as E     # noqa: E402
    env = E.SpConsultMultiThreadEnv.__new__(E.SpConsultMultiThreadEnv)
    for k, v in dict(profiles_path=PROFILES, session_out=TMP / "k7", search_url=None, gate_bank_dir=None,
                     images_dir=None, post_baseline=False, identity_anchor=False, panel_policy=None,
                     patient_model="scripted", patient_base_url=None, panel_assets=None, panel_assets_dir=None,
                     donor_list=None, invalid_penalty=-0.1, anchor_mode=None,
                     max_items_per_action=4, deliver_mode=None, deliver_chunk=None, max_batches_per_order=None,
                     local_penalty=False).items():
        setattr(env, k, v)
    assert env.session_cfg(0, KW).conclude_mode == "conclude_retry", "unset bridge = dataclass default"
    env.conclude_mode = "conclude_retry"
    assert env.session_cfg(0, KW).conclude_mode == "conclude_retry"


@section("K8 config guard: an unknown conclude_mode -- and the removed legacy -- are refused up front")
def _k8():
    for bad in ("retry_forever", "legacy"):
        try:
            cfg = cfg_for("k8", conclude_mode=bad)
            m.Env(cfg, m.parse_profile(ROW, cfg, []), [])
            raise AssertionError(f"must raise for {bad}")
        except ValueError:
            pass
    cfg = cfg_for("k8ok", conclude_mode="conclude_retry")
    m.Env(cfg, m.parse_profile(ROW, cfg, []), [])


if FAILED:
    print("FAILED: " + ", ".join(FAILED))
    sys.exit(1)
print("conclude phase: PASSED (default conclude_retry, conclude menu, retry, terminals, replay incl. pre-09-09 records, anchors, plumbing, guard)")
