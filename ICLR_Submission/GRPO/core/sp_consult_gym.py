"""Stepwise trainer facade over sp_consult.run_episode — reset()/step() for
verl-agent-style collectors, with parity BY CONSTRUCTION.

The episode logic is NOT ported: `SpConsultSession` runs the real
`run_episode` on a worker thread with a queue-backed doctor, so every menu,
validator, forfeit, gate and budget behaves byte-identically to offline
collection (tests/test_sp_consult_gym.py asserts record equality). One policy
call = one env step = one turn (`on_turn` tap in run_episode):

    session = SpConsultSession(cfg, row, patient, task_kind="answer")   # answer | corrupt | ook
    obs, info = session.reset()          # obs["messages"]: OpenAI-style parts
    while True:
        obs, r, done, info = session.step(raw_action_text)
        if done: break                   # info["record"], info["slim"], ...

Rewards: per-step = the turn's own reward (0.0 valid / −0.1 forfeit); at done
the judge-free v3 terminal proxy is ADDED to the last step (reward-design-v2,
`export_gigpo.terminal_reward` — the LLM judge panel is EVAL-only; here
`outcome_reward` is the strict-normalized lexical match against gold, the
ontology overlay hooks in via `score_fn`). `info["anchor"]` is sp_consult's
semantic `anchor_key` for the state the action was taken in — the trainer
must feed it to GiGPO as `anchor_obs` (exact-match clustering; raw prompt
text would never collide and GiGPO would silently degrade to GRPO).

`kwargs_to_config` is THE curriculum env_kwargs -> Config bridge (same
mapping tests/test_curriculum_env_bridge.py pins). rl_mode is required:
retries>0 would make two policy calls per turn and break the 1:1 step
contract.
"""

from __future__ import annotations

import queue
import sys
import threading
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_gigpo as gx                                   # noqa: E402
import key_evidence                                          # noqa: E402
import score_records as sr                                  # noqa: E402
from sp_consult import Config, RL_MAX_ITEMS_PER_ACTION, RL_PATIENT_MODEL, run_episode  # noqa: E402

_ABORT = object()


class _Abort(Exception):
    pass


def kwargs_to_config(kw: dict, *, profiles: Path, out: Path,
                     search_url: str | None = None,
                     gate_bank_dir: Path | None = None,
                     images_dir: Path | None = None,
                     post_baseline: bool = False,
                     identity_anchor: bool = False,
                     panel_policy: str | None = None,
                     **extra) -> Config:
    """Curriculum env_kwargs -> per-episode Config (the pinned bridge).

    `post_baseline` (2026-08-17 grid: Post_Baseline_Findings served as
    orderable, "(post-treatment)"-tagged records) and `identity_anchor`
    (2026-08-18: PT-tag/demographics block in both prompts, every
    <reasoning> opens `Patient: PT-xxxxx`) are RUN-FAMILY constants, not
    curriculum knobs — set once at launch; the env records them in budgets
    per episode, so replay/QC follow automatically.

    identity_anchor is enforced through the RETRY machinery, which rl_mode
    turns off — under RL the anchor line is prompt-level only and the habit
    comes from SFT, so the RL family must match its SFT family's value or
    the policy is asked for a shape its cold start never trained.

    `panel_policy` (2026-08-22 crops wave) is the evidence surface: with a
    registry set, `crops_only` withholds any uncropped plate and releases the
    written report instead — the value the frozen EVAL contract pins, so the
    RL family must train on it too or it optimizes against evidence its
    evaluation never shows. None keeps the env default (whole_figure), which
    is only correct when no panel registry is passed at all."""
    base = dict(profiles=profiles, out=out, prompt_version=3,
                prompt_contract=3, rl_mode=True, allow_defer=True,
                patient_model=RL_PATIENT_MODEL, max_items_per_action=RL_MAX_ITEMS_PER_ACTION,
                patient_temperature=0.0,
                max_asks=int(kw["max_asks"]),
                max_workup_turns=int(kw["max_workup_turns"]),
                max_searches=int(kw["max_searches"]),
                search_url=(search_url if kw.get("search_enabled") else None),
                corrupt_rate=float(kw.get("corrupt_rate", 0.0)),
                corrupt_seed=str(kw.get("corrupt_seed", "0")),
                post_baseline=bool(post_baseline),
                identity_anchor=bool(identity_anchor))
    if panel_policy is not None:
        base["panel_policy"] = str(panel_policy)
    if gate_bank_dir is not None:
        base["gate_bank_dir"] = gate_bank_dir
    if images_dir is not None:
        base["images_dir"] = images_dir
    if not extra.get("integrity_check", True):
        base["rule_violation"] = "format_only"
    base.update(extra)
    return Config(**base)


def lexical_outcome_reward(rec: dict, gold: str) -> float:
    """v1 judge-free proxy: strict normalized match on the final diagnosis.
    An ontology/lexicon overlay replaces this via SpConsultSession(score_fn=)
    without touching the session (Task 3.2 Step 2 parity gate)."""
    if rec["final"].get("kind") != "final_diagnosis":
        return 0.0
    return 1.0 if sr.normalize(rec["final"].get("diagnosis", "")) \
        == sr.normalize(gold or "") else 0.0


def session_gold(row: dict) -> str:
    """The gold the live dx channel grades against: `score_records.gold_of`
    (orpha_name, case-report `diagnosis` only as a fallback) - the SAME gold
    the offline lexical outcome and the judge panel use, so a live reward, an
    exported step and an SFT keep never disagree about the answer."""
    return sr.gold_of(row)


def _is_dx(rec: dict) -> bool:
    """The only episodes a dx scorer may price: `classify_outcome` says dx.
    `metrics.outcome == "final_diagnosis"` is NOT enough -- a synthesized
    format-failure terminal and an "undetermined" placeholder carry it too
    (codex 2026-08-25, judge-in-the-loop plan finding 13)."""
    return sr.classify_outcome(rec)[0] == "dx"


def _final_answer(rec: dict) -> str:
    mt = rec.get("metrics") or {}
    return str(mt.get("final_answer") or (rec.get("final") or {}).get("diagnosis") or "")


def ontology_outcome_reward(rec: dict, gold: str) -> float:
    """D-v2 as a gym score_fn (`judge=ontology`, the fallback/ablation):
    deterministic guarded ontology verdict, binary at the CORE bar."""
    if not _is_dx(rec):
        return 0.0
    d = sr.ontology_outcome_detail(gold, _final_answer(rec))
    mt = rec["metrics"]
    mt["dx_score"] = float(d["score"])
    mt["dx_scorer"] = sr.DX_SCORER_ONTOLOGY
    mt["dx_source"] = "ontology"
    mt["dx_guard_reason"] = d["reason"]
    return float(d["score"])


def panel_score_fn(panel):
    """The judge-in-the-loop score_fn (`judge=panel`): the frozen eval panel
    + guarded ontology floor through `live_panel.LivePanel`, binary at the
    bar. Everything the panel decided lands on the record (`metrics.panel`,
    the graded fused value, the scorer identity, the injection flags) so an
    exported step and a replay carry the same evidence the reward did."""
    def score_fn(rec: dict, gold: str) -> float:
        if not _is_dx(rec):
            return 0.0
        meta = rec.get("meta") or {}
        b = panel.score(gold, _final_answer(rec),
                        ctx={"pmcid": meta.get("pmcid"),
                             "rollout_idx": meta.get("rollout_idx")})
        mt = rec["metrics"]
        mt["panel"] = {k: b.get(k) for k in ("judges", "n_judges", "verdict_source",
                                             "ontology", "guard_reason",
                                             "fallback_reason", "key", "bar")}
        mt["fused_t_reward"] = b.get("fused_t_reward")
        mt["prefusion_t_reward"] = b.get("prefusion_t_reward")
        mt["dx_score"] = float(b["dx_score"])
        mt["dx_scorer"] = b["dx_scorer"]
        mt["dx_source"] = b["source"]
        mt["injection_flags"] = list(b.get("injection_flags") or [])
        mt["judge_latency_ms"] = b.get("latency_ms")
        mt["judge_cost_usd"] = b.get("cost_usd")
        return float(b["dx_score"])
    score_fn.panel = panel                                   # type: ignore[attr-defined]
    return score_fn


def score_fn_for(mode: str, panel=None):
    """`judge=strict|ontology|panel` -> the session score_fn."""
    if mode == "strict":
        return lexical_outcome_reward
    if mode == "ontology":
        return ontology_outcome_reward
    if mode == "panel":
        if panel is None:
            raise ValueError("judge=panel needs a live_panel.LivePanel")
        return panel_score_fn(panel)
    raise ValueError(f"unknown judge mode {mode!r}; use strict | ontology | panel")


def episode_won(metrics: dict, task_kind: str | None) -> bool:
    """Did the episode take the RIGHT action for its task (GiGPO finding 19)?
    `won = terminal_reward >= 0.5` marked every correct out-of-knowledge
    abstention (max 0.40) a failure. Outcome-aware: a correct diagnosis, a
    caught mismatch, or an honest abstention on an ook task."""
    kind = metrics.get("outcome_kind")
    if kind == "dx":
        measurement = metrics.get("required_tests") or {}
        if measurement.get("schema") == "diagnostic_sufficiency/v1" and measurement.get("sufficient") is not True:
            return False
        # dx_score is the panel/ontology binary; the lexical/strict scorers set
        # only outcome_reward (also binary before the coverage multiplier)
        v = metrics.get("dx_score")
        if v is None:
            v = metrics.get("outcome_reward")
        return float(v or 0.0) >= 1.0
    if kind in ("defer_mismatch", "defer_mismatch_claimed"):
        return float(metrics.get("terminal_reward") or 0.0) > 0.0
    if kind == "defer_ook":
        return task_kind == "ook"
    return False


def rewards_for_visit(base: dict | None, kw: dict) -> dict:
    """The terminal-reward matrix for ONE task-visit.

    `base` is the run-family dict (launcher: coverage_floor, ablation
    overrides); `kw` is the visit's curriculum env_kwargs. The scheduled
    abstention price `kw["r_ook"]` (curriculum.emit_chunk, the 0.15 -> 0.40
    ramp of schedule_v1.json) becomes `ook`, and `blind_cap` follows it DOWN:
    a diagnosis on an armed case whose corruption never bound is worth at
    most honest abstention AT THAT STEP, never the end-of-ramp 0.40 while
    abstention still pays 0.15. An explicit lower blind_cap is kept. A row
    without r_ook (pre-ramp pool, offline export) keeps the V3 defaults,
    byte-stable. Validated as a whole matrix, so a coverage floor at or above
    the step's r_ook raises here rather than silently paying a zero-evidence
    guess like abstention."""
    r = dict(base or {})
    if kw.get("r_ook") is not None:
        ook = float(kw["r_ook"])
        r["ook"] = ook
        if gx.integrity_checked(r):     # a board without the check has no blind cap to move
            r["blind_cap"] = min(float(r.get("blind_cap", gx.REWARDS["blind_cap"])), ook)
    return gx.validate_rewards(r, strict_cap=True)


class _QueueDoctor:
    """Stands in for LLMAgent inside the worker thread: hands each prompt to
    the driving process, blocks until step() supplies the raw action text."""

    def __init__(self, req_q: queue.Queue, act_q: queue.Queue, model: str):
        self.req_q, self.act_q, self.model = req_q, act_q, model

    def complete(self, messages, pmcid, phase, step=None):
        self.req_q.put(("act", {"messages": messages, "phase": phase,
                                "step": step, "pmcid": pmcid}))
        raw = self.act_q.get()
        if raw is _ABORT:
            raise _Abort()
        return raw


class SpConsultSession:
    """One episode as a reset()/step() session. rl_mode only (1 call = 1 turn).

    step() returns (obs | None, reward, done, info):
      obs    next policy request {"messages", "phase", "step"} or None at done
      reward the just-completed turn's reward; + terminal proxy when done
      info   {"anchor", "verb", "phase", "error"?}; at done also
             {"record", "outcome_kind", "terminal_reward", "won", "slim"}
    """

    def __init__(self, cfg: Config, row: dict, patient, swap_pool=(),
                 score_fn: Callable[[dict, str], float] = lexical_outcome_reward,
                 rewards: dict | None = None, model_name: str = "policy",
                 task_kind: str = None, required_test_rubric: dict | None = None, episode_runner=None):
        assert cfg.rl_mode, "SpConsultSession requires rl_mode (zero retries)"
        # the task kind prices the terminal (ook floor only on an ook task) and
        # decides `won`; there is no sensible default, so it is required
        assert task_kind in ("answer", "corrupt", "ook"), \
            f"SpConsultSession needs task_kind in answer|corrupt|ook, got {task_kind!r}"
        self.task_kind = task_kind
        self.cfg, self.row, self.patient = cfg, row, patient
        self.swap_pool = list(swap_pool)
        self.score_fn = score_fn
        # the consultation and the board that prices it are one contract: with
        # the integrity check off (2026-12-07) there is no corrupt task to play
        # and no mismatch price to pay, and a session that mixes the two halves
        # would train on rewards its own episodes cannot earn
        if not cfg.integrity_check and task_kind == "corrupt":
            raise ValueError("a corrupt task needs the integrity check; this consultation runs without it "
                             "(integrity_check=False takes answer and ook tasks only)")
        if rewards is None:
            rewards = gx.REWARDS if cfg.integrity_check else gx.REWARDS_NO_CHECK
        if gx.integrity_checked(rewards) != bool(cfg.integrity_check):
            raise ValueError(f"the consultation has integrity_check={cfg.integrity_check} but its reward "
                             f"matrix has integrity_check={gx.integrity_checked(rewards)}: both must agree")
        self.rewards = gx.validate_rewards(dict(rewards))
        if cfg.rule_violation == "format_only":
            self.rewards.pop("local_redundant_orders", None)  # live validity and replay use this same matrix
        if required_test_rubric is not None and required_test_rubric["pmcid"] != row["pmcid"]:
            raise ValueError("Required-test rubric belongs to another case")
        if self.rewards.get("coverage_mode") == "key_evidence" and required_test_rubric is not None:
            if (required_test_rubric.get("schema") != key_evidence.SCHEMA or
                    required_test_rubric["case_id"] != (row.get("case_id") or row["pmcid"])):
                raise ValueError("Key evidence belongs to a different patient or reward schema")
        if self.rewards.get("coverage_mode") == "diagnostic_sufficiency" and task_kind == "answer":
            import diagnostic_sufficiency as clinical
            if not required_test_rubric:
                raise ValueError("Clinical reward needs a reviewed rubric for each scheduled answer case")
            clinical.validate(required_test_rubric, for_training=True)
            if required_test_rubric.get("runtime_case_id", row["pmcid"]) != (row.get("case_id") or row["pmcid"]):
                raise ValueError("Clinical evidence belongs to a different patient")
        if self.rewards.get("local_redundant_orders") and not cfg.local_penalty:
            raise ValueError("Redundant order penalties require local_penalty")
        self.required_test_rubric = required_test_rubric
        self.episode_runner = episode_runner or run_episode
        self.model_name = model_name
        self._req_q: queue.Queue = queue.Queue()
        self._act_q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._done = False

    # -- lifecycle ---------------------------------------------------------
    def reset(self) -> tuple[dict, dict]:
        assert self._thread is None, "one session = one episode; make a new one"
        doctor = _QueueDoctor(self._req_q, self._act_q, self.model_name)

        evidence_version = gx.key_evidence_version(self.rewards)
        if self.task_kind != "answer" and evidence_version not in key_evidence.NO_CHECK_VERSIONS:
            evidence_version = None

        def _run():
            try:
                rec = self.episode_runner(self.cfg, self.row, doctor, self.patient,
                                  self.swap_pool,
                                  on_turn=lambda t: self._req_q.put(("turn", t)),
                                  required_test_rubric=self.required_test_rubric,
                                  key_evidence_version=evidence_version,
                                  rubric_gold=(session_gold(self.row) if self.task_kind == "answer"
                                               and self.rewards.get("coverage_mode") in
                                               ("required_tests", "diagnostic_sufficiency") else None),
                                  local_redundant_orders=self.rewards.get("local_redundant_orders", False))
                self._req_q.put(("done", rec))
            except _Abort:
                pass
            except Exception as e:                          # noqa: BLE001
                self._req_q.put(("error", e))

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()
        kind, payload = self._next()
        assert kind == "act", f"episode ended before the first policy call: {kind}"
        return payload, {"pmcid": self.row.get("pmcid")}

    def price_terminal(self, rec: dict) -> float:
        """Price the terminal outcome with the task kind ON the record.

        export_gigpo.terminal_reward gates the ook floor on rec["meta"]["task_kind"]
        (None = legacy pricing = pay the floor). The env manager stamps meta only
        AFTER step() returns (envs.py), so every live episode was priced with the
        gate blind: abstaining on an answerable case still earned 0.15-0.40 (both
        2026-08-27/28 8B runs; over-abstention climbed to 58 % of episodes by step
        20). The session knows its task kind -- put it on the record first."""
        rec.setdefault("meta", {}).setdefault("task_kind", self.task_kind)
        return gx.terminal_reward(rec, self.rewards)

    def step(self, raw_action: str) -> tuple[dict | None, float, bool, dict]:
        assert self._thread and not self._done, "call reset() first"
        self._act_q.put(raw_action)
        kind, payload = self._next()
        assert kind == "turn", f"expected a turn after an action, got {kind}"
        turn = payload
        reward = float(turn.get("reward", 0.0))
        forfeit = reward < 0                 # rl_mode forfeit (invalid_penalty); ask shaping is >= 0
        info: dict[str, Any] = {"anchor": turn.get("anchor"),
                                "verb": turn.get("verb"),
                                "phase": turn.get("phase"),
                                # P15-lite (plan section 5, 2026-09-08): envs.py turns this into
                                # is_action_valid=False, and the fork's apply_invalid_action_penalty
                                # charges THAT ROW alone (its A^E score and its post-discount A^S
                                # return). The record keeps turn.reward = invalid_penalty, so
                                # step_reward_sum / composite / export / rails are unchanged.
                                "forfeit": forfeit,
                                "redundant_order": (turn.get("redundant_order")
                                                    if self.rewards.get("local_redundant_orders") else None)}
        if turn.get("error"):
            info["error"] = turn["error"]
        if forfeit and getattr(self.cfg, "local_penalty", False):
            reward = 0.0                     # the trainer-facing scalar carries no penalty
        kind, payload = self._next()
        if kind == "act":
            return payload, reward, False, info
        assert kind == "done", kind
        rec = payload
        self._done = True
        gold = rec["metrics"].get("clinical_gold_diagnosis") or session_gold(self.row)
        rec["metrics"]["outcome_reward"] = self.score_fn(rec, gold)
        ok, sub = sr.classify_outcome(rec)
        rec["metrics"]["outcome_kind"] = ok
        if sub is not None:
            rec["metrics"]["outcome_subkind"] = sub
        term = self.price_terminal(rec)
        # replay-safe pricing: the matrix this visit was priced with (the
        # step's scheduled r_ook / blind_cap, the run's coverage floor) and the
        # scalar it produced live on the record, so export_gigpo replays THIS
        # reward rather than one global matrix (codex 2026-08-24)
        rec["metrics"]["reward_matrix"] = dict(self.rewards)
        # which reward contract priced this episode (fm<false_mismatch>_fo<false_ook>_zw<zero_workup_wrong>_ff<format_failure>_wv<waved_dx>):
        # the sha of the matrix alone cannot say, and the A/B analysis and
        # replay audits split on exactly this tag
        rec["metrics"]["reward_contract"] = gx.contract_name(self.rewards)
        rec["metrics"]["terminal_reward"] = float(term)
        clinical = rec["metrics"].get("required_tests") or {}
        image_coverage = gx.image_report_coverage(rec)
        coverage = clinical.get("criteria_coverage", image_coverage)
        key_stats = {}
        if self.rewards.get("coverage_mode") == "key_evidence":
            measured = rec["metrics"].get("key_evidence") or {}
            coverage = measured.get("coverage")
            key_stats = {"key_evidence": measured or None, "image_report_coverage": round(image_coverage, 4)}
        info.update(record=rec, outcome_kind=ok, terminal_reward=term,
                    won=episode_won(rec["metrics"], self.task_kind),
                    slim={"pmcid": rec["meta"]["pmcid"],
                          "reward": round(reward + term, 4),
                          "workup_turns": rec["metrics"]["workup_turns"],
                          "searches": rec["metrics"]["actions_by_verb"]
                          .get("search", 0),
                          "outcome_kind": ok,
                          # the dx channel's provenance -- the canary feed
                          # (judge-in-the-loop plan §3.4)
                          "dx_score": rec["metrics"].get("dx_score"),
                          "dx_scorer": rec["metrics"].get("dx_scorer"),
                          "dx_source": rec["metrics"].get("dx_source"),
                          "fused_t_reward": rec["metrics"].get("fused_t_reward"),
                          "n_judges": (rec["metrics"].get("panel") or {}).get("n_judges"),
                          "judge_latency_ms": rec["metrics"].get("judge_latency_ms"),
                          "flagged": bool(rec["metrics"].get("injection_flags")),
                          # the rest of the pilot canary (v4 plan §7)
                          "terminal_reward": float(term),
                          "turns": len(rec.get("turns") or []),
                          "invalid_turns": rec["metrics"].get("invalid_turns"),
                          "normalized_turns": rec["metrics"].get("normalized_turns"),
                          "rule_noops": rec["metrics"].get("rule_noops"),
                          "rule_forfeits": rec["metrics"].get("rule_forfeits"),
                          **({key: rec["metrics"][key] for key in ("required_tests", "redundant_orders",
                                                             "repeat_only_test_orders", "orders_after_confirmation")
                              if key in rec["metrics"]}),
                          "format_forfeits": rec["metrics"].get("format_forfeits"),
                          "coverage": round(coverage, 4) if coverage is not None else None,
                          **key_stats,
                          **({"diagnostic_sufficient": clinical["sufficient"],
                              "diagnostic_order_units": rec["metrics"]["diagnostic_order_units"],
                              "image_report_coverage": round(image_coverage, 4)}
                             if clinical.get("schema") == "diagnostic_sufficiency/v1" else {}),
                          "corruption_armed": bool(rec["metrics"].get("corruption_armed")),
                          "corruption_exposed": bool(rec["metrics"].get("corruption_exposed")),
                          "gate_correct": rec["metrics"].get("gate_correct"),
                          # chunked delivery telemetry (review F19)
                          "gate_turns": rec["metrics"].get("gate_turns"),
                          "delivery_batches": rec["metrics"].get("delivery_batches"),
                          "pending_max": rec["metrics"].get("pending_max"),
                          "verdict_source": (rec["metrics"].get("panel") or {}).get("verdict_source"),
                          "judge_cost_usd": rec["metrics"].get("judge_cost_usd")})
        return None, reward + term, True, info

    def close(self) -> None:
        if self._thread and self._thread.is_alive():
            self._act_q.put(_ABORT)
            self._thread.join(timeout=5)
        self._thread, self._done = None, True

    # -- internals ---------------------------------------------------------
    def _next(self):
        kind, payload = self._req_q.get()
        if kind == "error":
            self._done = True
            raise payload
        return kind, payload
