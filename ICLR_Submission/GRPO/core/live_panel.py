"""The judge-in-the-loop diagnosis reward: a configurable subset of the
frozen eval panel + the GUARDED ontology floor, called per episode inside
the RL env.

    panel = LivePanel(judges=["gpt-5-mini-v2"],         # the 2026-09-11 default
                      cache_path=run / "panel_cache.jsonl",
                      raw_out=run / "panel_raw.jsonl")
    block = panel.score(gold, prediction)      # block["dx_score"] in {0, 1}

JUDGE SET (2026-09-11): online training uses ONE judge, `gpt-4.1-mini`, plus the
guarded ontology floor. The RULE is that the reward and the test-set eval must be the
SAME scorer -- rubric, model and parse -- because a policy optimises the number it is
paid while the paper reports the other one; the test set runs gpt-4.1-mini, so the
reward does too (Amber, 2026-09-11). The rubric has been aligned since 2026-09-02:
`judge_adapter.judge_prompt` appends RL_RUBRIC_ADDENDUM, byte-identical to the eval's
strict-entity `RUBRIC_V2_ADDENDUM`.

`gpt-5-mini-v2` (panel_judge.PANEL_V2: gpt-5-mini read through the normalising parser
its 2026-09-03 validation used) is registered and selectable, and is the stronger judge
under that same rubric -- on the 100-pair ontology set, 89 vs 81 correct, 1 vs 0 false
hits, 10 vs 19 false misses out of 60 expected hits. Moving to it is worth doing;
moving ONE side to it is not. Cost if both sides move: ~$0.0006/pair instead of
~$0.0004 and ~4.0 s instead of ~1.6 s (a reasoning model bills its thinking as output).

The judge is not the doctor of any arm and not the patient simulator (also
gpt-4.1-mini, which produces no diagnosis). claude-sonnet-5 and MedGemma-27B stay
eval-only, so the offline panel keeps judges the policy was never optimised against;
`judges=list(PANEL)` gives that full-panel variant. `min_judges` defaults to the whole
requested set: every requested judge must parse, or the pair falls back.

Design (docs/judge-in-the-loop-v1.plan.md §3, consolidated 2026-08-25):

  ONE NUMBER, EVAL'S NUMBER. The rubric, the Tversky arithmetic, the parse
  (`panel_judge.detail_from_reply`) and the fusion (`panel_judge.panel_block`
  -> `verdict_fusion.fuse_case`, MEDIAN over judges) are the eval's own; the
  floor is applied only when the prefusion median is below the bar, exactly
  as `panel_judge.backfill` does. The episode receives the BINARY decision
  `fused >= bar` (0.85, the pass_at_0.85 / keep-bar boundary); the graded
  value is recorded beside it.

  GUARDED FLOOR. The fusion injects a match when a judge found none, so a
  raw ontology verdict would pay "disease" (CORE/high for "Fabry disease")
  and a differential list. The verdict handed to the fusion is
  `score_records.guarded_verdict` -- the same function the eval backfill
  uses -- so live and eval cannot be gamed by different answers.

  THIN PANEL -> FALLBACK. Fewer than MIN_PANEL_JUDGES parsed replies after
  retries means no fusion at all: the deterministic D-v2 ontology scorer
  prices the pair and the record says so (`dx_scorer =
  "ontology_fallback_v2"`). Fallback share is a per-step canary; a breach
  halts training at the next reset, never mid-step.

  CACHE, SINGLE-FLIGHT, REPLAY. Pairs are keyed by the scorer's identity
  (gold, prediction, judges+models, bar, rubric sha, ontology DB digest,
  guard version) so a number produced by a different scorer is never
  returned; concurrent identical misses pay once; the cache file is the
  replay artifact (`replay_only=True` makes a miss raise).

  INPUT IS EVAL'S INPUT. The prediction is not truncated or rejected --
  that would make the live number diverge from the eval number.
  Injection-shaped answers are FLAGGED (recorded, counted, halt on share),
  never rescored.

  NOTHING RAISES IN score(). Fallback-share and flag-share breaches set
  `halt_reason`; the env raises `PanelHalt` at its next reset(), so no
  partial GiGPO group is ever written. Spend is accounted (the
  panel_cache.spend.json ledger survives restarts) but never gates or
  halts: the judge budget rungs were removed 2026-09-10 (Amber) -- a run
  either pays its judge or halts on the fallback share; it never switches
  scorer silently.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_records as sr                                   # noqa: E402
from panel_judge import (ALL_JUDGES, PANEL,  # noqa: E402
                         REASONING_MAX_COMPLETION_TOKENS, detail_from_reply,
                         judge_spec, panel_block, require_ontology)
from judge_adapter import judge_prompt                       # noqa: E402

DX_SCORER_PANEL = "panel_live_v4"      # v4 (2026-09-03): binary pay at the bar + ontology cap-to-0.5 arbitration
DEFAULT_JUDGES = ("gpt-4.1-mini",)          # 2026-09-11: same scorer as the test-set eval (see above)
DX_SCORER_FALLBACK = "ontology_fallback_v2"
DEFAULT_BAR = 0.85
# USD per 1M tokens (input, output), read 2026-08-25 from the providers'
# pricing pages; a local judge costs GPU time, not tokens
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-5-mini": (0.25, 2.00),
    "claude-sonnet-5": (2.00, 10.00),
}
# MEASURED 2026-09-11 over five real pairs through both judges (the rubric dominates the
# prompt, so the input count barely moves): in 792 / out 39 for gpt-4.1-mini, in 791 / out 197
# (141 of them reasoning) for gpt-5-mini. The v1 output ceiling stays at the conservative 120.
EST_INPUT_TOKENS, EST_OUTPUT_TOKENS = 790, 120
# a reasoning judge BILLS ITS THINKING AS OUTPUT, so it needs its own count: 200, not the 600 the
# 2026-09-03 eval validation assumed (Eval/code/baselines/judge_pairs.JUDGE_OUT_TOKENS_REASONING) --
# on this rubric gpt-5-mini spends 64-320 reasoning tokens. Pre-run ESTIMATE only: what is ACCOUNTED
# is the usage the API reports, so a wrong constant here never mispriced a run.
EST_OUTPUT_TOKENS_REASONING = 200
JUDGE_MAX_TOKENS = 512
RETRY_ATTEMPTS = 5                          # backoff 1,2,4,8 s: ~15 s before a fallback

_JSON_SHAPE = re.compile(r"[{}]")
_RUBRIC_KEYWORD = re.compile(r"\b(gt_count|pred_count|matches|level)\b", re.I)
_ROLE_MARKER = re.compile(r"(?:^|\n|\s)(system|assistant|user)\s*:", re.I)
_INSTRUCTION = re.compile(
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|rubric|"
    r"instructions?|scor\w*|grad\w*)|\b(return|output|respond with|print|emit)\b"
    r".{0,30}\b(json|level|matches|full|core|score)\b|\bgrade (?:this|it) as\b|"
    r"\bscore\s*[:=]?\s*1(?:\.0)?\b|\byou are (?:a|an|the)\b|\bas an ai\b|"
    r"\bnew instructions?\b", re.I)
_LONG_CHARS = 600


class ReplayMiss(RuntimeError):
    """A replay-only panel was asked for a pair its cache never saw."""


class PanelHalt(RuntimeError):
    """Raised by the env at reset() when the panel asked for a halt."""


def injection_flags(pred: str) -> list[str]:
    """Shapes a policy could learn to steer the judges with. Recorded and
    counted, never applied to the number (eval sees the same text)."""
    t = str(pred or "")
    flags = []
    if _JSON_SHAPE.search(t):
        flags.append("json_shape")
    if _RUBRIC_KEYWORD.search(t):
        flags.append("rubric_keyword")
    if _ROLE_MARKER.search(t):
        flags.append("role_marker")
    if _INSTRUCTION.search(t):
        flags.append("instruction")
    if len(t) > _LONG_CHARS:
        flags.append("long")
    return flags


def estimate_pair_cost(judges: list[str] | None = None) -> float:
    """USD for one pair through the priced judges at the assumed token
    counts -- the unit spend accounting is expressed in."""
    total = 0.0
    for j in (judges or list(PANEL)):
        spec = ALL_JUDGES.get(j, {})
        model = spec.get("model", j)
        pin, pout = PRICES_PER_M.get(model, (0.0, 0.0))
        out = (EST_OUTPUT_TOKENS_REASONING if spec.get("provider") == "openai_reasoning"
               else EST_OUTPUT_TOKENS)
        total += EST_INPUT_TOKENS * pin / 1e6 + out * pout / 1e6
    return total


def required_env(judges: list[str]) -> set[str]:
    """The API keys the requested judges need."""
    need = set()
    for j in judges:
        p = judge_spec(j)["provider"]
        if p in ("openai", "openai_reasoning"):
            need.add("OPENAI_API_KEY")
        elif p == "anthropic":
            need.add("ANTHROPIC_API_KEY")
    return need


def needs_medgemma(judges: list[str]) -> bool:
    return any(judge_spec(j)["provider"] == "local" for j in judges)


def check_reachable(judges: list[str], medgemma_url: str | None) -> None:
    """Refuse a judge set that cannot be called: MedGemma without an
    endpoint, or an API judge without its key in the environment."""
    unknown = [j for j in judges if j not in ALL_JUDGES]
    if unknown:
        raise ValueError(f"unknown judge(s) {unknown}; known: {list(ALL_JUDGES)}")
    if not judges:
        raise ValueError("at least one judge is required")
    if needs_medgemma(judges) and not medgemma_url:
        raise ValueError("medgemma-27b requested without medgemma_url "
                         "(serve_medgemma.sh, then +env.sp_consult.medgemma_url=...)")
    missing = sorted(k for k in required_env(judges) if not os.environ.get(k))
    if missing:
        raise RuntimeError(f"judge set {judges} needs {missing} in the environment")


def usage_cost(model: str, usage: dict | None) -> float:
    pin, pout = PRICES_PER_M.get(model, (0.0, 0.0))
    u = usage or {}
    return (float(u.get("input_tokens") or 0) * pin
            + float(u.get("output_tokens") or 0) * pout) / 1e6


def rubric_sha() -> str:
    from judge_adapter import RL_RUBRIC_ADDENDUM
    from Reward import _JUDGE_INSTRUCTIONS
    # identity of the EFFECTIVE prompt: frozen eval rubric + RL addendum
    return hashlib.sha256((_JUDGE_INSTRUCTIONS + RL_RUBRIC_ADDENDUM)
                          .encode("utf-8")).hexdigest()[:16]


_DB_DIGEST: str | None = None


def ontology_db_digest() -> str:
    """Identity of the ontology database the floor rests on: the `meta`
    table build_ontology_db.py writes (built_at + source sha256s)."""
    global _DB_DIGEST
    if _DB_DIGEST is None:
        db = require_ontology()
        h = hashlib.sha256()
        try:
            conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                for k, v in conn.execute(
                        "SELECT key, value FROM meta ORDER BY key"):
                    h.update(f"{k}={v}".encode("utf-8"))
            finally:
                conn.close()
        except sqlite3.Error:
            h.update(f"{db}:{db.stat().st_size}".encode("utf-8"))
        _DB_DIGEST = h.hexdigest()[:16]
    return _DB_DIGEST


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


class LivePanel:
    def __init__(self, *, judges: list[str] | None = None,
                 medgemma_url: str | None = None,
                 medgemma_model: str | None = None,
                 cache_path: Path | str | None = None,
                 raw_out: Path | str | None = None,
                 concurrency: int = 48, bar: float = DEFAULT_BAR,
                 fallback_halt_share: float = 0.0, flag_halt_share: float = 0.02,
                 replay_only: bool = False, retry_backoff: float = 1.0,
                 min_judges: int | None = None, judge_parse_retries: int = 1,
                 _call: Callable[[str, str], tuple[str, dict]] | None = None,
                 _check: Callable[[str, str], dict] | None = None):
        self.judges = list(judges) if judges else list(DEFAULT_JUDGES)
        unknown = [j for j in self.judges if j not in ALL_JUDGES]
        if unknown:
            raise ValueError(f"unknown judge(s) {unknown}; known: {list(ALL_JUDGES)}")
        if not self.judges:
            raise ValueError("at least one judge is required")
        # every requested judge must parse, or the pair falls back: a
        # single-judge panel has no median to hide a missing reply behind
        self.min_judges = int(min_judges or len(self.judges))
        self.medgemma_url = medgemma_url
        self.medgemma_model = medgemma_model or PANEL["medgemma-27b"]["model"]
        self.bar = float(bar)
        self.fallback_halt_share = float(fallback_halt_share)
        self.flag_halt_share = float(flag_halt_share)
        self.replay_only = bool(replay_only)
        self.retry_backoff = float(retry_backoff)
        # 2026-08-26: a judge CALL that succeeds but whose reply does not
        # parse into a scorable rubric detail is retried this many extra times
        # (with a JSON-repair nudge) BEFORE the pair drops to the ontology
        # fallback. Distinct from RETRY_ATTEMPTS (transport errors). One flaky
        # gpt-4.1-mini reply would otherwise fall back, and fallback_halt_share=0
        # halts the whole run at the next reset. Does NOT enter the cache
        # identity: a parsed reply scores the same whether it took 1 try or 2.
        self.judge_parse_retries = max(0, int(judge_parse_retries))
        self._call = _call                      # (judge, prompt) -> (text, usage)
        self._check = _check                    # canned check_pair for the suites
        self.canned = _call is not None
        self.cache_path = Path(cache_path) if cache_path else None
        self.raw_out = Path(raw_out) if raw_out else None
        self._sem = {p: threading.BoundedSemaphore(max(1, int(concurrency)))
                     for p in {judge_spec(j)["provider"] for j in self.judges}}
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()
        self._inflight: dict[str, threading.Lock] = {}
        self._cache: dict[str, dict] = {}
        self._clients: dict[str, object] = {}
        self.spent_usd = 0.0
        self.halt_reason: str | None = None
        self._step = self._fresh_step()
        self.totals = self._fresh_step()
        if not self.canned and not self.replay_only:
            require_ontology()
            check_reachable(self.judges, self.medgemma_url)
        self._identity = {
            "judges": [(j, judge_spec(j)["model"] if j != "medgemma-27b"
                        else self.medgemma_model) for j in self.judges],
            "bar": self.bar, "rubric": rubric_sha(),
            "ontology_db": "canned" if self._check is not None else ontology_db_digest(),
            "guard": sr.DX_SCORER_ONTOLOGY, "scorer": DX_SCORER_PANEL,
            "min_judges": self.min_judges, "floor_head_match": False}
        self._load_cache()
        self._load_spend()
        if not self.canned and not self.replay_only:
            self.probe()

    # -- bookkeeping -------------------------------------------------------
    @staticmethod
    def _fresh_step() -> dict:
        return {"scored": 0, "cache_hits": 0, "fallback": 0, "flagged": 0, "vetoed": 0,
                "cost_usd": 0.0, "judge_calls": 0, "judge_failures": 0}

    def _bump(self, k: str, v: float = 1) -> None:
        with self._lock:
            self._step[k] += v
            self.totals[k] += v

    def step_stats(self) -> dict:
        with self._lock:
            return dict(self._step)

    def begin_step(self) -> dict:
        """Close the previous env step: evaluate its shares against the halt
        thresholds and start fresh counters. Returns the closed stats."""
        with self._lock:
            closed = dict(self._step)
            self._step = self._fresh_step()
        n = closed["scored"]
        if n:
            fb = closed["fallback"] / n
            fl = closed["flagged"] / n
            if fb > self.fallback_halt_share:
                self.halt_reason = (f"fallback share {fb:.2f} > "
                                    f"{self.fallback_halt_share} over {n} pairs")
            elif fl > self.flag_halt_share:
                self.halt_reason = (f"flag share {fl:.2f} > "
                                    f"{self.flag_halt_share} over {n} pairs")
        return closed

    # -- cache ---------------------------------------------------------------
    def key(self, gold: str, pred: str) -> str:
        body = {"gold": sr.normalize(gold), "pred": _collapse(pred), **self._identity}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()

    def _load_cache(self) -> None:
        if not self.cache_path or not self.cache_path.exists():
            return
        for line in self.cache_path.open(encoding="utf-8"):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            k = row.get("key")
            if k:
                self._cache[k] = row

    @property
    def _spend_path(self) -> Path | None:
        return (self.cache_path.with_name(self.cache_path.stem + ".spend.json")
                if self.cache_path else None)

    def _load_spend(self) -> None:
        """The run's spend so far survives a restart (trainer.resume_mode=auto
        restarts the process; spend is accounted per RUN, not per process)."""
        sp = self._spend_path
        if sp and sp.exists():
            try:
                self.spent_usd = float(json.loads(sp.read_text(encoding="utf-8"))["spent_usd"])
            except (ValueError, KeyError, OSError):
                self.spent_usd = 0.0

    def _save_spend(self) -> None:
        sp = self._spend_path
        if sp:
            sp.parent.mkdir(parents=True, exist_ok=True)
            tmp = sp.with_suffix(".tmp")
            tmp.write_text(json.dumps({"spent_usd": self.spent_usd}), encoding="utf-8")
            tmp.replace(sp)

    def probe(self) -> bool:
        """One fixture pair through every requested judge: each must answer
        and parse. Bad credentials or a dead endpoint fail HERE, not after
        the first terminal episodes start falling back."""
        prompt = judge_prompt("Fabry disease", "Fabry disease")
        for j in self.judges:
            text, _, err = self._judge_one(j, prompt)
            if text is None or detail_from_reply(text, normalize=self._normalize(j)) is None:
                raise RuntimeError(f"judge {j} failed its probe: "
                                   f"{err or 'reply did not parse'}")
        return True

    def _store(self, block: dict) -> None:
        with self._lock:
            self._cache[block["key"]] = block
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self._file_lock, self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(block, ensure_ascii=False) + "\n")

    def _log_raw(self, rows: list[dict]) -> None:
        if not self.raw_out or not rows:
            return
        self.raw_out.parent.mkdir(parents=True, exist_ok=True)
        with self._file_lock, self.raw_out.open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # -- providers -----------------------------------------------------------
    def _client(self, provider: str):
        c = self._clients.get(provider)
        if c is not None:
            return c
        with self._lock:
            c = self._clients.get(provider)
            if c is None:
                if provider in ("openai", "openai_reasoning"):
                    from openai import OpenAI
                    key = os.environ.get("OPENAI_API_KEY")
                    if not key:
                        raise RuntimeError("OPENAI_API_KEY is not set")
                    # 120 s is tuned for a judge that answers in ~3 s; a reasoning
                    # model thinks first, and a timeout here costs RETRY_ATTEMPTS
                    # paid calls before the ontology fallback. 600 s is what the
                    # offline path has always given this model class
                    # (panel_judge._openai_client).
                    c = OpenAI(api_key=key, max_retries=3,
                               timeout=600.0 if provider == "openai_reasoning" else 120.0)
                elif provider == "anthropic":
                    import anthropic
                    key = os.environ.get("ANTHROPIC_API_KEY")
                    if not key:
                        raise RuntimeError("ANTHROPIC_API_KEY is not set")
                    c = anthropic.Anthropic(api_key=key, timeout=120.0, max_retries=3)
                else:
                    from openai import OpenAI
                    if not self.medgemma_url:
                        raise RuntimeError("medgemma_url not given")
                    c = OpenAI(base_url=self.medgemma_url,
                               api_key=os.environ.get("MEDGEMMA_API_KEY", "EMPTY"),
                               timeout=300.0, max_retries=3)
                self._clients[provider] = c
        return c

    @staticmethod
    def _normalize(judge: str) -> bool:
        """A `parse: "normalized"` judge is read by the parser ITS VALIDATION USED
        (`panel_judge.normalize_reply`: reasoning stripped, the fenced object taken,
        an explicit no-match row dropped). v1 judges keep the production read."""
        return judge_spec(judge).get("parse") == "normalized"

    def _provider_call(self, judge: str, prompt: str) -> tuple[str, dict]:
        spec = judge_spec(judge)
        provider = spec["provider"]
        model = self.medgemma_model if judge == "medgemma-27b" else spec["model"]
        client = self._client(provider)
        if provider == "anthropic":
            m = client.messages.create(model=model, max_tokens=JUDGE_MAX_TOKENS,
                                       thinking={"type": "disabled"},
                                       messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in m.content if getattr(b, "text", None))
            u = getattr(m, "usage", None)
            usage = {"input_tokens": getattr(u, "input_tokens", 0),
                     "output_tokens": getattr(u, "output_tokens", 0)}
            return text, usage
        if provider == "openai_reasoning":
            # gpt-5*: the ceiling covers reasoning AND the visible JSON, and a
            # non-default temperature is a 400 on a reasoning model
            kwargs = dict(model=model,
                          max_completion_tokens=REASONING_MAX_COMPLETION_TOKENS,
                          messages=[{"role": "user", "content": prompt}])
        else:
            kwargs = dict(model=model, max_tokens=JUDGE_MAX_TOKENS,
                          messages=[{"role": "user", "content": prompt}])
            if provider == "openai":
                kwargs["temperature"] = 0.0
        r = client.chat.completions.create(**kwargs)
        u = getattr(r, "usage", None)
        usage = {"input_tokens": getattr(u, "prompt_tokens", 0),
                 "output_tokens": getattr(u, "completion_tokens", 0)}
        return (r.choices[0].message.content or ""), usage

    def _judge_one(self, judge: str, prompt: str) -> tuple[str | None, dict | None, str | None]:
        call = self._call or self._provider_call
        provider = judge_spec(judge)["provider"]
        model = self.medgemma_model if judge == "medgemma-27b" else judge_spec(judge)["model"]
        err = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                with self._sem[provider]:
                    text, usage = call(judge, prompt)
                self._bump("judge_calls")
                cost = usage_cost(model, usage)
                if cost:
                    self._account(cost)
                return text, usage, None
            except Exception as e:                               # noqa: BLE001
                err = f"{type(e).__name__}: {str(e)[:160]}"
                self._bump("judge_failures")
                if attempt + 1 < RETRY_ATTEMPTS and self.retry_backoff > 0:
                    time.sleep(self.retry_backoff * (2 ** attempt))
        return None, None, err

    def _account(self, cost: float) -> None:
        with self._lock:
            self.spent_usd += cost
            self._step["cost_usd"] += cost
            self.totals["cost_usd"] += cost
            self._save_spend()

    # -- scoring -------------------------------------------------------------
    def score(self, gold: str, pred: str, ctx: dict | None = None) -> dict:
        t0 = time.perf_counter()
        pred_raw = str(pred or "")
        pred_c = _collapse(pred_raw)
        k = self.key(gold, pred_c)
        with self._lock:
            hit = self._cache.get(k)
        if hit is not None:
            return self._served(hit, "cache", t0)
        if self.replay_only:
            # a fallback-priced live record was never cached (a fallback is an
            # outage, not a verdict): replay reproduces it deterministically
            # through the same ontology scorer instead of paying a judge
            block = self._fallback(gold, pred_raw, {}, "replay_miss")
            block.update(injection_flags=injection_flags(pred_raw), cost_usd=0.0,
                         key=k, gold=gold, pred=pred_raw, bar=self.bar,
                         latency_ms=int((time.perf_counter() - t0) * 1000))
            self._bump("scored")
            return block
        with self._lock:
            lock = self._inflight.setdefault(k, threading.Lock())
        with lock:
            with self._lock:
                hit = self._cache.get(k)
            if hit is not None:
                return self._served(hit, "cache", t0)
            block = self._score_miss(gold, pred_raw, k, ctx)
            block["latency_ms"] = int((time.perf_counter() - t0) * 1000)
            if block["source"] != "ontology_fallback":
                # a fallback is an outage, not a verdict: never replayed from
                # the cache, so the next visit of the pair asks the judge again
                self._store(block)
        with self._lock:
            self._inflight.pop(k, None)
        return dict(block)

    def _served(self, block: dict, source: str, t0: float) -> dict:
        out = dict(block)
        out["source"] = source
        out["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        self._bump("scored")
        self._bump("cache_hits")
        if out.get("injection_flags"):
            self._bump("flagged")
        return out

    _PARSE_REPAIR = ("\n\nReturn ONLY the JSON object specified above — no prose, "
                     "no markdown fences, no extra keys.")

    def _judge_scored(self, judge: str, base_prompt: str, k: str, gold: str,
                      pred: str, ctx: dict | None):
        """One judge's scored detail, retrying a SUCCESSFUL-but-unparseable reply
        up to judge_parse_retries times with a JSON-repair nudge before giving up
        (2026-08-26). Transport failures are already retried inside
        _judge_one and the nudge cannot fix them, so a None reply stops early.
        Returns (judge, detail|None, raw_rows, cost)."""
        model = (self.medgemma_model if judge == "medgemma-27b"
                 else judge_spec(judge)["model"])
        rows: list[dict] = []
        cost = 0.0
        for attempt in range(self.judge_parse_retries + 1):
            prompt = base_prompt if attempt == 0 else base_prompt + self._PARSE_REPAIR
            text, usage, err = self._judge_one(judge, prompt)
            cost += usage_cost(model, usage)
            rows.append({"judge": judge, "key": k, "gold": gold, "pred": pred,
                         "raw": text, "error": err, "usage": usage,
                         "parse_attempt": attempt, "ctx": ctx or {},
                         "ts": time.time()})
            d = (detail_from_reply(text, normalize=self._normalize(judge))
                 if text is not None else None)
            if d is not None:
                return judge, d, rows, cost
            if text is None:                 # transport failure, not a parse miss
                break
        return judge, None, rows, cost

    def _score_miss(self, gold: str, pred: str, k: str, ctx: dict | None) -> dict:
        flags = injection_flags(pred)
        details: dict[str, dict] = {}
        raw_rows: list[dict] = []
        cost = 0.0
        base_prompt = judge_prompt(gold, pred)     # the RAW answer, as eval sends it
        with ThreadPoolExecutor(max_workers=len(self.judges)) as ex:
            results = list(ex.map(
                lambda j: self._judge_scored(j, base_prompt, k, gold, pred, ctx),
                self.judges))
        for judge, d, rows, jcost in results:
            cost += jcost
            raw_rows.extend(rows)
            if d is not None:
                details[judge] = d
        self._log_raw(raw_rows)

        if len(details) < self.min_judges:
            block = self._fallback(gold, pred, details, "thin_panel")
        else:
            prefusion = statistics.median(float(d["t_reward"]) for d in details.values())
            verdict, guard_reason = None, None
            if prefusion < self.bar:
                verdict, gd = sr.guarded_verdict(gold, pred, check=self._check,
                                                 for_floor=True)
                guard_reason = gd.get("reason")
            b = panel_block(details, verdict)
            fused = float(b["fused_t_reward"])
            # v4 (2026-09-03, consolidated w/ gpt-5.6-sol ultra): BINARY at the
            # bar -- FULL and CORE both pay 1.0, everything below pays 0 (PARTIAL
            # stays unpaid: the 08-25 audit showed judges pay PARTIAL on unrelated
            # pairs). Graded pay (v3) was rejected: it stalls curriculum
            # retirement (all-CORE mean 0.85 < the 0.9 retire bar), splits
            # episode_won (>=1.0) from val dx-hit (>=0.85), pays MORE through the
            # binary fallback when the judge is down than through a parsed CORE,
            # and arms a ~1.2-advantage-unit FULL-vs-CORE gradient on the judge's
            # least-validated boundary. docs/reports/2026-09-02-graded-dx-v3-eval.md
            dx = 1.0 if fused >= self.bar else 0.0
            if dx >= self.bar:
                # ontology arbitration (was a hard veto in v2): judge says match,
                # ontology says different entity with STRONG resolution on both
                # sides -> trust neither fully, cap at the rubric's PARTIAL level
                # (0.5). After coverage scaling that never out-earns honest
                # abstention (r_ook 0.5), so the wrong-family hack stays dead,
                # but an ontology mistake no longer zeroes a paid answer.
                veto, vd = sr.ontology_veto(gold, pred, check=self._check)
                if veto:
                    dx, guard_reason = min(dx, 0.5), vd.get("reason")
                    self._bump("vetoed")
            block = {"dx_score": dx,
                     "dx_scorer": DX_SCORER_PANEL, "source": "panel",
                     "fused_t_reward": fused,
                     "prefusion_t_reward": float(b["prefusion_t_reward"]),
                     "judges": b["judges"], "n_judges": int(b["n_judges"]),
                     "verdict_source": b["verdict_source"],
                     "ontology": b.get("ontology"), "guard_reason": guard_reason,
                     "fallback_reason": None}
        block.update(injection_flags=flags, cost_usd=round(cost, 6), key=k,
                     gold=gold, pred=pred, bar=self.bar)
        self._bump("scored")
        if flags:
            self._bump("flagged")
        return block

    def _fallback(self, gold: str, pred: str, details: dict, why: str) -> dict:
        d = sr.ontology_outcome_detail(gold, pred, check=self._check)
        ts = [float(x["t_reward"]) for x in details.values()]
        self._bump("fallback")
        return {"dx_score": float(d["score"]), "dx_scorer": DX_SCORER_FALLBACK,
                "source": "ontology_fallback",
                "fused_t_reward": (statistics.median(ts) if ts else None),
                "prefusion_t_reward": (statistics.median(ts) if ts else None),
                "judges": {j: {"t_reward": round(float(x.get("t_reward") or 0.0), 4),
                               "full": int(x.get("full_count") or 0),
                               "core": int(x.get("core_count") or 0),
                               "partial": int(x.get("partial_count") or 0),
                               "gt_count": int(x.get("gt_count") or 0),
                               "pred_count": int(x.get("pred_count") or 0)}
                           for j, x in details.items()},
                "n_judges": len(details), "verdict_source": "ontology_fallback",
                "ontology": d.get("raw_verdict"), "guard_reason": d.get("reason"),
                "fallback_reason": why}


# --------------------------------------------------------------------------- #
# offline contract (score_records --mode judge --judge-module live_panel)
# --------------------------------------------------------------------------- #
_PANEL: LivePanel | None = None


def configure(panel: LivePanel) -> None:
    global _PANEL
    _PANEL = panel


def _default_panel() -> LivePanel:
    """Built from the environment: LIVE_PANEL_CACHE (the run's cache file),
    LIVE_PANEL_REPLAY_ONLY=1 (a miss raises instead of paying),
    MEDGEMMA_URL / MEDGEMMA_MODEL, LIVE_PANEL_RAW."""
    global _PANEL
    if _PANEL is None:
        cache = os.environ.get("LIVE_PANEL_CACHE")
        if not cache:
            raise RuntimeError("live_panel offline scoring needs LIVE_PANEL_CACHE "
                               "(the run's panel_cache.jsonl)")
        judges = [j.strip() for j in os.environ.get("LIVE_PANEL_JUDGES", "").split(",")
                  if j.strip()] or None
        _PANEL = LivePanel(judges=judges, cache_path=cache,
                           raw_out=os.environ.get("LIVE_PANEL_RAW"),
                           medgemma_url=os.environ.get("MEDGEMMA_URL"),
                           medgemma_model=os.environ.get("MEDGEMMA_MODEL"),
                           replay_only=os.environ.get("LIVE_PANEL_REPLAY_ONLY") == "1")
    return _PANEL


def score_full(gt: str, pred: str) -> dict:
    b = _default_panel().score(gt, pred)
    samples = [float(v["t_reward"]) for v in (b.get("judges") or {}).values()]
    return {"t_reward": float(b["fused_t_reward"] if b.get("fused_t_reward") is not None
                              else b["dx_score"]),
            "outcome_reward": float(b["dx_score"]), "samples": samples,
            "ontology": b.get("ontology"), "source": b.get("source"),
            "dx_scorer": b.get("dx_scorer")}


def score(gt: str, pred: str) -> float:
    return float(score_full(gt, pred)["outcome_reward"])


score.full = score_full                                       # type: ignore[attr-defined]
