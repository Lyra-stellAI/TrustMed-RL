"""The project's canonical 3-judge panel + ontology fusion, over sp_consult records.

    python -u panel_judge.py --records results/sft_v1/B1/trajectories.jsonl \
        --profiles <profiles.parquet> --mode batch \
        --medgemma-url http://127.0.0.1:8000/v1

    metrics.panel            per-judge t_reward + the fused detail, per episode
    metrics.fused_t_reward   the number the SFT keep-bar (>= 0.85) reads,
                             written only when >= MIN_PANEL_JUDGES parsed
    panel_raw.jsonl          every raw judge reply, beside the records

THIS IS THE RERUN ENTRY POINT. `qc_filter --judge` is the canonical one for a
freshly collected run: it runs the deterministic gates first and pays for the
panel only on the survivors. Run this file directly to re-judge a file whose
gates are already known — a judge that was unreachable the first time, a batch
re-scored after a backfill.

A BRIDGE, LIKE `judge_adapter` — AND FOR THE SAME REASON. The rubric
(`Reward._JUDGE_INSTRUCTIONS`), the Tversky arithmetic
(`compute_diagnosis_reward`), the ontology lookup (`ontology_check.check_pair`)
and the fusion (`verdict_fusion.fuse_case`) all live in `D:\\TrustMed-RL\\code\\eval`
and are imported unmodified. Nothing here reimplements a number that the
offline eval also reports, because the whole point of using the canonical panel
is that a kept SFT episode and an eval row mean the same thing.

WHAT THIS IS NOT. `judge_adapter` is THREE SAMPLES OF ONE JUDGE (gpt-5-mini) —
cheap, and enough to smooth sampling noise inside RL. This is ONE SAMPLE OF
THREE DIFFERENT JUDGES — gpt-4o, claude-sonnet-5 and MedGemma-27B — which is a
different and stronger claim: independent models agreeing is evidence about the
diagnosis, where one model agreeing with itself is evidence about the model.
The panel median is then floored by the ontology (`verdict_fusion`: FULL/high ->
"full", FULL/low and CORE -> "core", everything else -> no floor) and RESCORED
through the same arithmetic, so ontology influence arrives as a match level
rather than as a second opinion bolted onto the outside.

**THE EPISODIC JUDGE IS NEVER THE GENERATOR.** A model grading its own
transcripts scores its own failure modes as successes, and the SFT bar is the
only thing standing between a bad episode and the training set. The panel is
checked against `models.doctor` of every record before a single call is made,
and a collision REFUSES the run rather than warning about it.

Only DIAGNOSIS episodes reach the panel. An abstention has no diagnosis to
grade and is priced by its kind (`score_records.classify_outcome`); paying for
three judges to read "out_of_knowledge" would buy a number nothing reads.

Prompt caching does not apply here and is not a bug: the rubric embeds the two
diagnoses near its top, so no two requests share a prefix — and at ~500 tokens
it sits under the cache minimum anyway. The saving is the Batch API's 50%.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

# appended, not prepended, exactly as judge_adapter does it: code\eval is a
# sibling project and a name it happens to share with one of ours must not
# shadow ours just because this module was imported
EVAL_DIR = Path(os.environ.get("TRUSTMED_EVAL_DIR", r"D:\TrustMed-RL\code\eval"))
if str(EVAL_DIR) not in sys.path:
    sys.path.append(str(EVAL_DIR))

from judge_adapter import extract_json, judge_prompt  # noqa: E402
from score_records import classify_outcome, gold_of, guarded_verdict   # noqa: E402
from sp_consult import done_key, load_profiles        # noqa: E402

from Reward import compute_diagnosis_reward           # noqa: E402
from verdict_fusion import fuse_case                  # noqa: E402

# The panel, in the eval's own spelling. `claude-sonnet-5` is the id
# `code\eval\run_n15k_full.py` submits (DEFAULT_ANTHROPIC_MODEL) — the same
# string the Anthropic API takes, with no date suffix.
PANEL: dict[str, dict] = {
    # gpt-4o -> gpt-4.1-mini (2026-08-17, "apply to all future
    # judgement"). The judge!=generator rule is about the DOCTOR: gpt-4.1-mini
    # plays the SP, which produces no diagnosis, so it never grades its own
    # work on the judged surface. Sampling pins the same way gpt-4o's did.
    "gpt-4.1-mini":    {"provider": "openai",    "model": "gpt-4.1-mini"},
    "claude-sonnet-5": {"provider": "anthropic", "model": "claude-sonnet-5"},
    # the name vLLM serves (`vllm serve google/medgemma-27b-text-it`), so a
    # panel run without --medgemma-model no longer 404s on "MedGemma-27B"
    "medgemma-27b":    {"provider": "local",     "model": "google/medgemma-27b-text-it"},
}

# Rubric-v2 judges (2026-09-07). A SEPARATE registry: `PANEL` above is the frozen
# v1 panel — the CLI default, run_eval's pass-through and common.PANEL_JUDGES all
# assume exactly those three ids, so nothing is ever added to it. These ids carry
# the rubric in their name, so the per-judge caches under judge_cache/ can never
# mix a v1 and a v2 verdict of the same pair.
#   rubric      : judge_adapter.judge_prompt(..., rubric=) — "v2" = the strict-entity
#                 addendum the RL reward uses (judge_adapter.RUBRIC_V2_ADDENDUM)
#   parse       : "normalized" = the validation-side reply normaliser
#                 (`normalize_reply`: <think> blocks stripped, first ```json fence
#                 else first balanced object, explicit no-match rows dropped) runs
#                 BEFORE `detail_from_reply`, exactly as in the 2026-09-03 validation
#                 (code/eval/eval_ontology_pairs.py); v1 judges keep the production
#                 parser byte for byte
#   served_name : what a vLLM box serves a local judge as (judge_pairs passes it)
PANEL_V2: dict[str, dict] = {
    "gpt-5-mini-v2":      {"provider": "openai_reasoning", "model": "gpt-5-mini",
                           "rubric": "v2", "parse": "normalized"},
    "claude-sonnet-5-v2": {"provider": "anthropic", "model": "claude-sonnet-5",
                           "rubric": "v2", "parse": "normalized"},
    "gemma-4-26b-a4b-v2": {"provider": "local", "model": "google/gemma-4-26B-A4B-it",
                           "served_name": "gemma-4-26b-a4b",
                           "rubric": "v2", "parse": "normalized"},
    # 2026-09-12 (Amber 00:39 "gpt4.1mini as judge + ontology", rubric v2): the RL
    # reward's own judge under the eval's strict-entity rubric, so the test-set
    # metric and the training reward are ONE scorer (the 09-11 revert caf8757 kept
    # the reward on gpt-4.1-mini for exactly this reason). Same openai transport
    # as the v1 judge; the v2 prompt + normalised parse come from the spec.
    "gpt-4.1-mini-v2":    {"provider": "openai", "model": "gpt-4.1-mini",
                           "rubric": "v2", "parse": "normalized"},
    # 2026-11-09 (Amber 22:04 "use sonnet5-5 batch api with ontology to judge our GiGPO
    # 9 passes"): the best single judge of the 2026-11-09 validation rerun (consensus-139
    # credit agreement 0.813, QWK 0.658 under rubric v2). `thinking` overrides
    # ANTHROPIC_THINKING: claude-sonnet-5-5 rejects {"type": "disabled"} with a 400, its
    # thinking-off form is {"type": "between_tools"}. With thinking off it often writes
    # a short rationale before the JSON, so it gets the validation run's 4096-token
    # ceiling instead of JUDGE_MAX_TOKENS (512 would truncate the JSON away).
    "claude-sonnet-5-5-v2": {"provider": "anthropic", "model": "claude-sonnet-5-5",
                             "rubric": "v2", "parse": "normalized",
                             "thinking": {"type": "between_tools"}, "max_tokens": 4096},
}
ALL_JUDGES: dict[str, dict] = {**PANEL, **PANEL_V2}


def judge_spec(judge: str) -> dict:
    """The spec of any registered judge (frozen v1 panel or v2), or a clear
    refusal — never a silent default."""
    try:
        return ALL_JUDGES[judge]
    except KeyError:
        raise KeyError(f"unknown judge {judge!r}; known: {list(ALL_JUDGES)}") from None

# Eval-only, never fused, never in the RL loop: with the frozen panel now
# also the LIVE reward (judge-in-the-loop, 2026-08-25), a policy that games
# the panel games the eval. The held-out column is the overfitting check the
# paper reports beside the fused score.
HELD_OUT: dict[str, dict] = {
    "gpt-4o": {"provider": "openai", "model": "gpt-4o"},
}

# A ceiling, not an allocation. The rubric's JSON runs ~90-140 completion
# tokens; 512 covers a multi-condition case with room, and a truncated reply is
# unparseable, which scores 0 without raising anything.
JUDGE_MAX_TOKENS = 512
LOCAL_MAX_TOKENS = 1024
# gpt-5* judges reason before they answer and `max_completion_tokens` caps the
# reasoning AND the visible JSON together: 4096 is what the 2026-09-03
# validation used (eval_ontology_pairs.REASONING_MAX_COMPLETION_TOKENS); they
# also reject a non-default temperature, so none is sent.
REASONING_MAX_COMPLETION_TOKENS = 4096
# operational knob only (throughput against the account's RPM/TPM), never a
# scoring parameter: the reply is the same at any concurrency
REASONING_LIVE_WORKERS = int(os.environ.get("TRUSTMED_REASONING_LIVE_WORKERS", "16"))
# gpt-4o is the only panel member whose sampling can be pinned: claude-sonnet-5
# REJECTS a non-default temperature with a 400, and the local endpoint is set at
# serve time. 0.0 because this number feeds a deterministic fusion layer and a
# re-run should reproduce.
OPENAI_TEMPERATURE = 0.0
# claude-sonnet-5 thinks when `thinking` is omitted, and max_tokens caps
# thinking plus visible text TOGETHER — left alone the budget is spent reasoning
# and the reply comes back empty, which the parser turns into reward 0 on every
# record with no error anywhere.
ANTHROPIC_THINKING = {"type": "disabled"}
BATCH_POLL_SECONDS = 20.0
LIVE_WORKERS = 8
_CID_BAD = re.compile(r"[^A-Za-z0-9_-]")

# Below this many PARSED judges the episode is not scored at all. The median of
# one reply is one model's opinion wearing a panel's name, and the whole claim
# of this module is that independent models agreeing is evidence about the
# diagnosis. The dry run's B2 came back gpt-4o 2/2, MedGemma 0/2, and every
# episode in it was then kept-or-dropped on gpt-4o alone. 3 (
# 2026-08-24): the full panel or nothing - a two-judge median is the mean of
# two opinions and flips on whichever judge happened to answer.
MIN_PANEL_JUDGES = 3

# Match-level order, best first. Used to decide WHICH rows survive when a judge
# hands back more matches than a one-to-one alignment can carry (see
# `_clip_matches`); the arithmetic itself only ever counts levels.
_LEVEL_RANK = {"full": 0, "core": 1, "partial": 2, "none": 3}

# Where the raw judge text lands. One line per (episode, judge), written beside
# the trajectories: without it a "0/2 parsed" is a dead end — there is nothing to
# read, nothing to reproduce, and no way to tell a truncated reply from a judge
# that answered in prose. The dry run had exactly that and cost a whole batch.
RAW_REPLIES_NAME = "panel_raw.jsonl"


def _cid(key: str) -> str:
    """A done-key as a provider-legal custom_id (Anthropic: [A-Za-z0-9_-]{1,64})."""
    return _CID_BAD.sub("_", key)[:64]


# --------------------------------------------------------------------------- #
# judge <-> generator
# --------------------------------------------------------------------------- #

def _norm_model(name: str) -> str:
    """`Qwen/Qwen3-VL-235B-A22B-Thinking` -> `qwen3-vl-235b-a22b-thinking`."""
    return str(name or "").split("/")[-1].strip().lower()


# No LOJO (2026-08-24). claude-sonnet-5 is never an evaluated arm, so
# the only panel member that is also a graded doctor is MedGemma-27B, and its
# arm is graded by the FULL panel with its own vote included: one voice of
# three under the median and the ontology floor, which is the price of keeping
# ONE frozen panel across every arm (a leave-own-judge-out median of two was a
# different statistic wearing the same column name). Every other panel member
# as generator is still refused.
# gpt-4.1-mini joined 2026-08-27 (Amber): it is THE API arm of the baseline
# experiment as well as the patient simulator and a judge -- same rule as
# MedGemma: the full panel grades it, own vote included, LOJO column beside.
SELF_GRADED_ARMS = frozenset({"medgemma-27b", "gpt-4.1-mini"})


def assert_judge_not_generator(records: list[dict], judges: list[str]) -> None:
    """Refuse to grade a record whose own doctor sits on the panel - except
    the arms in SELF_GRADED_ARMS, which the full panel grades, own vote and all.

    A refusal, not a warning: the fused score is the SFT keep bar, and a judge
    grading its own output is exactly the failure the bar exists to catch. The
    check runs over the records rather than over the CLI so a mixed file (a
    235B escalation pass appended beside the gpt-5-mini pass) is caught too."""
    panel = {_norm_model(judge_spec(j)["model"]) for j in judges} | {
        _norm_model(j) for j in judges}
    panel -= {_norm_model(PANEL[j]["model"]) for j in SELF_GRADED_ARMS} | set(
        SELF_GRADED_ARMS)
    doctors = {str((r.get("models") or {}).get("doctor") or "") for r in records}
    clash = sorted(d for d in doctors if _norm_model(d) in panel)
    if clash:
        raise SystemExit(
            f"judge == generator: {clash} produced these episodes and is on the "
            f"panel {judges}. Drop that judge (--judges) or judge a different "
            f"file; a model grading its own transcripts cannot set the SFT bar.")


# --------------------------------------------------------------------------- #
# one reply -> one scored detail
# --------------------------------------------------------------------------- #

def _norm_term(v) -> str:
    return " ".join(str(v or "").lower().split())


def _clip_matches(verdict: dict) -> dict:
    """A verdict whose `matches` really are a ONE-TO-ONE alignment.

    `Reward.compute_diagnosis_reward` raises ValueError the moment the match
    rows outnumber `gt_count` or `pred_count`, and a raised judge is scored as
    unparseable — which is how the dry run's MedGemma came back "0/2 parsed" on
    a batch where it had answered both. The reply was not malformed: it had
    split a COMPOUND prediction ("X with Y") into two rows against one ground
    truth, so 2 matches sat over gt_count 1. That is a judge describing a real
    alignment slightly too enthusiastically, not a judge failing.

    So the rows are made one-to-one here, deterministically and in the episode's
    favour: HIGHEST LEVEL FIRST, then at most one row per ground truth and one
    per prediction, then capped at min(gt_count, pred_count). Nothing is
    invented and no level is raised — only extras are dropped. A ValueError
    AFTER this is a genuinely malformed reply (a negative count, a missing key,
    a level nobody recognises) and is reported as a parse failure."""
    gt = int(verdict.get("gt_count") or 0)
    pred = int(verdict.get("pred_count") or 0)
    rows = [m for m in (verdict.get("matches") or []) if isinstance(m, dict)]
    # stable: equal levels keep the judge's own order, so the choice among ties
    # is the judge's and not this function's
    rows = sorted(rows, key=lambda m: _LEVEL_RANK.get(
        str(m.get("level") or "").lower(), len(_LEVEL_RANK)))
    kept: list[dict] = []
    seen_gt: set[str] = set()
    seen_pred: set[str] = set()
    for m in rows:
        g, p = _norm_term(m.get("ground_truth")), _norm_term(m.get("predicted"))
        if (g and g in seen_gt) or (p and p in seen_pred):
            continue                       # a second reading of the same pair
        if g:
            seen_gt.add(g)
        if p:
            seen_pred.add(p)
        kept.append(m)
    out = dict(verdict)
    out["matches"] = kept[:max(0, min(gt, pred))]
    return out


# --------------------------------------------------------------------------- #
# reply normalisation (rubric-v2 judges only) — VERBATIM from
# code/eval/eval_ontology_pairs.py, the script whose numbers validated the v2
# judges (2026-09-03). A `parse: "normalized"` judge gets its reply through
# `normalize_reply` before the production parser, so the eval reproduces the
# parser the validation was measured with; v1 judges never come through here.
# --------------------------------------------------------------------------- #

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.S | re.I)


def strip_reasoning(text: str | None) -> str | None:
    """Only `message.content` is ever parsed, never `reasoning_content`.
    Every closed <think>...</think> block is removed; an unclosed <think>
    drops the rest of the text. What remains goes to the production parser;
    no JSON there is a parse failure, never a fallback to the reasoning."""
    if text is None:
        return None
    t = _THINK_BLOCK.sub("", text)
    t = _THINK_OPEN.sub("", t)
    return t


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)
# level strings a judge may use for an EXPLICIT no-match row; the rubric asks
# for an empty `matches` list instead, and the production parser treats an
# unknown level as a malformed reply
NO_MATCH_LEVELS = frozenset({"none", "no match", "no_match", "nomatch", "unrelated",
                             "different", "discrepant", "mismatch", "no-match",
                             "not matched", "unmatched"})


def _first_balanced_object(t: str) -> str | None:
    """The first top-level {...} span with balanced braces (string-aware)."""
    i = t.find("{")
    if i < 0:
        return None
    depth, in_str, esc = 0, False, False
    for k in range(i, len(t)):
        ch = t[k]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return t[i:k + 1]
    return None


def normalize_reply(text: str | None) -> tuple[str | None, dict]:
    """Validation-side normalisation of a judge reply, applied identically to
    every judge BEFORE the production parser (`detail_from_reply`).

      1. reasoning blocks removed (`strip_reasoning`);
      2. the JSON object is taken from the first ```json fence, else the first
         balanced {...} — never the outermost braces, which a trailing note
         containing a brace turns into an invalid span;
      3. an explicit no-match row (a `matches` entry whose `level` is one of
         NO_MATCH_LEVELS) is dropped — the rubric's spelling of "no match" is
         an empty list; the level itself is never invented or raised.

    Returns (normalized text or the original when nothing applied, info) with
    info = {"fenced": bool, "dropped_no_match_rows": int, "changed": bool}.
    A reply that still carries a non-rubric level stays as it is and fails the
    production parser, exactly as in production."""
    info = {"fenced": False, "dropped_no_match_rows": 0, "changed": False}
    if not text:
        return text, info
    t = strip_reasoning(text) or ""
    m = _FENCE_RE.search(t)
    span = m.group(1) if m else _first_balanced_object(t)
    info["fenced"] = bool(m)
    if span is None:
        return text, info
    try:
        obj = json.loads(span)
    except ValueError:
        return text, info
    if not isinstance(obj, dict):
        return text, info
    # would the production reading (outermost braces of the de-reasoned text)
    # have parsed the same object? If not, the normaliser made a difference.
    i, j = t.find("{"), t.rfind("}")
    try:
        prod_obj = json.loads(t[i:j + 1]) if 0 <= i < j else None
    except ValueError:
        prod_obj = None
    matches = obj.get("matches")
    if isinstance(matches, list):
        kept = []
        for row in matches:
            lv = str((row or {}).get("level", "")).strip().lower() if isinstance(row, dict) else ""
            if lv in NO_MATCH_LEVELS:
                info["dropped_no_match_rows"] += 1
                continue
            kept.append(row)
        obj["matches"] = kept
    out = json.dumps(obj, ensure_ascii=False)
    info["changed"] = prod_obj != obj
    return out, info


def detail_from_reply(raw: str | None, *, normalize: bool = False) -> dict | None:
    """Judge text -> the scorer's detail dict, or None when it never parsed.

    None is a real answer and is recorded as such: a judge that failed to reply
    is MISSING EVIDENCE, not evidence of a wrong diagnosis, and scoring it 0
    would drag a fused median under the keep bar on the judge's bad day rather
    than on the episode's. `normalize` = run `normalize_reply` first (the v2
    judges' validated parser); the default keeps the v1 path unchanged."""
    if not raw:
        return None
    if normalize:
        raw, _ = normalize_reply(raw)
    try:
        verdict = _clip_matches(extract_json(raw))
        detail = compute_diagnosis_reward(verdict, return_details=True)
    except Exception:                                            # noqa: BLE001
        return None
    if not isinstance(detail, dict):
        return None
    # carried through for provenance: fuse_detail rewrites `matches` when the
    # ontology raises a level and needs the list the counts came from. That is
    # the CLIPPED list — the judge's own text is in `panel_raw.jsonl`, which is
    # where a "why did this row go" question belongs.
    detail = dict(detail)
    detail["matches"] = list(verdict.get("matches") or [])
    return detail


# --------------------------------------------------------------------------- #
# providers
# --------------------------------------------------------------------------- #

def _openai_client():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=key, timeout=600.0, max_retries=3)


def _anthropic_client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set")
    return anthropic.Anthropic()


def _openai_body(model: str, prompt: str) -> dict:
    """The v1 chat body: pinned temperature, a visible-token ceiling."""
    return {"model": model, "max_tokens": JUDGE_MAX_TOKENS,
            "temperature": OPENAI_TEMPERATURE,
            "messages": [{"role": "user", "content": prompt}]}


def _openai_reasoning_body(model: str, prompt: str) -> dict:
    """gpt-5*: `max_completion_tokens` (reasoning + visible), NO temperature —
    a non-default value is a 400 on a reasoning model, and the Batch API
    validates the same body (probed 2026-09-07)."""
    return {"model": model, "max_completion_tokens": REASONING_MAX_COMPLETION_TOKENS,
            "messages": [{"role": "user", "content": prompt}]}


def openai_batch(model: str, items: list[tuple[str, str]],
                 poll_seconds: float = BATCH_POLL_SECONDS,
                 body_of: Callable[[str, str], dict] = _openai_body) -> dict[str, str | None]:
    """items: (custom_id, prompt). Submits one Batch job, polls, returns replies."""
    import io
    client = _openai_client()
    lines = [json.dumps({
        "custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
        "body": body_of(model, prompt),
    }, ensure_ascii=False) for cid, prompt in items]
    buf = io.BytesIO(("\n".join(lines) + "\n").encode())
    buf.name = "panel_judge.jsonl"
    fh = client.files.create(file=buf, purpose="batch")
    job = client.batches.create(input_file_id=fh.id,
                                endpoint="/v1/chat/completions",
                                completion_window="24h")
    print(f"  openai batch {job.id}: {len(items)} request(s)")
    while True:
        job = client.batches.retrieve(job.id)
        if job.status in ("completed", "failed", "expired", "cancelled"):
            break
        time.sleep(poll_seconds)
    out: dict[str, str | None] = {cid: None for cid, _ in items}
    if job.output_file_id:
        for line in client.files.content(job.output_file_id).text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("error"):
                continue
            out[row["custom_id"]] = (row["response"]["body"]["choices"][0]
                                     ["message"]["content"])
    return out


def anthropic_batch(model: str, items: list[tuple[str, str]],
                    poll_seconds: float = BATCH_POLL_SECONDS,
                    thinking: dict | None = None, max_tokens: int | None = None
                    ) -> dict[str, str | None]:
    """The Message Batches route, with claude-sonnet-5's two silent traps shut:
    no `temperature` (a non-default value is a 400 that fails the whole job at
    validation) and `thinking` explicitly disabled (see ANTHROPIC_THINKING)."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = _anthropic_client()
    reqs = [Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
        model=model, max_tokens=max_tokens or JUDGE_MAX_TOKENS,
        thinking=dict(thinking or ANTHROPIC_THINKING),
        messages=[{"role": "user", "content": prompt}]))
        for cid, prompt in items]
    job = client.messages.batches.create(requests=reqs)
    print(f"  anthropic batch {job.id}: {len(items)} request(s)")
    while True:
        job = client.messages.batches.retrieve(job.id)
        if job.processing_status == "ended":
            break
        time.sleep(poll_seconds)
    out: dict[str, str | None] = {cid: None for cid, _ in items}
    for entry in client.messages.batches.results(job.id):
        if entry.result.type == "succeeded":
            out[entry.custom_id] = "".join(
                b.text for b in entry.result.message.content
                if getattr(b, "text", None))
    return out


def _live(call: Callable[[str], str], items: list[tuple[str, str]],
          workers: int = LIVE_WORKERS) -> dict[str, str | None]:
    out: dict[str, str | None] = {}

    def one(item: tuple[str, str]) -> None:
        cid, prompt = item
        try:
            out[cid] = call(prompt)
        except Exception as e:                                   # noqa: BLE001
            print(f"  live judge failed on {cid}: {str(e)[:160]}")
            out[cid] = None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, items))
    return out


def openai_live(model: str, items) -> dict[str, str | None]:
    client = _openai_client()

    def call(prompt: str) -> str:
        r = client.chat.completions.create(**_openai_body(model, prompt))
        return r.choices[0].message.content or ""
    return _live(call, items)


def openai_reasoning_batch(model: str, items: list[tuple[str, str]],
                           poll_seconds: float = BATCH_POLL_SECONDS) -> dict[str, str | None]:
    return openai_batch(model, items, poll_seconds, body_of=_openai_reasoning_body)


def openai_reasoning_live(model: str, items) -> dict[str, str | None]:
    """gpt-5* live: only `message.content` is returned (the reasoning never
    reaches the parser); 16 workers — the visible reply is the same ~130-token
    JSON, the latency is the model's thinking."""
    client = _openai_client()

    def call(prompt: str) -> str:
        r = client.chat.completions.create(**_openai_reasoning_body(model, prompt))
        return r.choices[0].message.content or ""
    return _live(call, items, workers=REASONING_LIVE_WORKERS)


def anthropic_live(model: str, items, thinking: dict | None = None,
                   max_tokens: int | None = None) -> dict[str, str | None]:
    client = _anthropic_client()

    def call(prompt: str) -> str:
        m = client.messages.create(
            model=model, max_tokens=max_tokens or JUDGE_MAX_TOKENS,
            thinking=dict(thinking or ANTHROPIC_THINKING),
            messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in m.content if getattr(b, "text", None))
    return _live(call, items)


def local_live(model: str, items, base_url: str) -> dict[str, str | None]:
    """MedGemma-27B on an OpenAI-compatible vLLM endpoint. Live only — a rented
    GPU has no batch queue to discount, only its own throughput."""
    from openai import OpenAI
    client = OpenAI(base_url=base_url,
                    api_key=os.environ.get("MEDGEMMA_API_KEY", "EMPTY"),
                    timeout=600.0, max_retries=3)

    def call(prompt: str) -> str:
        r = client.chat.completions.create(
            model=model, max_tokens=LOCAL_MAX_TOKENS, temperature=0.0,
            messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content or ""
    return _live(call, items, workers=16)


# --------------------------------------------------------------------------- #
# the panel
# --------------------------------------------------------------------------- #

def run_panel(pairs: dict[str, tuple[str, str]], judges: list[str], *,
              mode: str = "batch", medgemma_url: str | None = None,
              medgemma_model: str | None = None,
              _replies: dict[str, dict[str, str | None]] | None = None
              ) -> tuple[dict[str, dict[str, dict]], dict[str, dict],
                         list[dict]]:
    """{key: (gt, pred)} -> ({key: {judge: detail}}, {judge: status}, raw rows).

    THE STATUS SEPARATES THE TWO FAILURES, because they have opposite fixes. A
    judge that could not be REACHED is an ops problem (a key, a dead endpoint, a
    rented box that expired) and the same run repeated may simply work; a judge
    that answered and did not PARSE is a prompt/model problem, and repeating it
    changes nothing. The dry run reported both as one number, `0/2 parsed`, with
    no replies kept — so neither could be diagnosed.

    `_replies` short-circuits the network for the suites: pass
    {judge: {custom_id: raw text}} and the whole scoring path runs unchanged
    against canned judge replies.
    """
    by_cid = {_cid(k): k for k in pairs}
    details: dict[str, dict[str, dict]] = {k: {} for k in pairs}
    status: dict[str, dict] = {}
    raw_rows: list[dict] = []

    for judge in judges:
        spec = judge_spec(judge)
        # the prompt list is built PER JUDGE: a v1 judge keeps receiving the
        # frozen bytes, a v2 judge the addendum (spec["rubric"])
        rubric = spec.get("rubric", "v1")
        normalize = spec.get("parse") == "normalized"
        items = [(_cid(k), judge_prompt(gt, pred, rubric=rubric))
                 for k, (gt, pred) in pairs.items()]
        try:
            if _replies is not None:
                replies = _replies.get(judge) or {}
            elif spec["provider"] == "openai":
                replies = (openai_batch(spec["model"], items) if mode == "batch"
                           else openai_live(spec["model"], items))
            elif spec["provider"] == "openai_reasoning":
                replies = (openai_reasoning_batch(spec["model"], items) if mode == "batch"
                           else openai_reasoning_live(spec["model"], items))
            elif spec["provider"] == "anthropic":
                replies = (anthropic_batch(spec["model"], items, thinking=spec.get("thinking"),
                                           max_tokens=spec.get("max_tokens"))
                           if mode == "batch"
                           else anthropic_live(spec["model"], items, thinking=spec.get("thinking"),
                                               max_tokens=spec.get("max_tokens")))
            else:
                if not medgemma_url:
                    raise RuntimeError("--medgemma-url not given")
                replies = local_live(medgemma_model or spec["model"], items,
                                     medgemma_url)
        except Exception as e:                                   # noqa: BLE001
            # a judge that cannot be reached is recorded as absent and the panel
            # runs thinner; it is never silently scored 0, and n_judges in the
            # output says how deep the panel that produced a number really was
            status[judge] = {"state": "unreachable", "requested": len(pairs),
                             "parsed": 0, "parse_failed": 0,
                             "missing": len(pairs), "error": str(e)[:200]}
            print(f"  {judge}: unreachable — {str(e)[:160]}")
            continue
        scored = parse_failed = 0
        for cid, raw in replies.items():
            key = by_cid.get(cid)
            if key is None:
                continue
            raw_rows.append({"judge": judge, "key": key, "custom_id": cid,
                             "raw": raw, "rubric": rubric})
            d = detail_from_reply(raw, normalize=normalize)
            if d is not None:
                details[key][judge] = d
                scored += 1
            else:
                parse_failed += 1
        status[judge] = {
            "state": "ok", "requested": len(pairs), "parsed": scored,
            "parse_failed": parse_failed,
            "missing": len(pairs) - scored - parse_failed}
        print(f"  {judge}: {scored}/{len(pairs)} parsed"
              f" ({parse_failed} parse-fail, {status[judge]['missing']} missing)")
    return details, status, raw_rows


def ontology_verdicts(pairs: dict[str, tuple[str, str]],
                      check: Callable[[str, str], dict] | None = None
                      ) -> dict[str, dict | None]:
    """MedGen/MONDO/ORDO on every (gt, pred), cached and keyless.

    The ontology is MANDATORY (2026-08-24): a backend that cannot be
    loaded, or a pair it cannot look up, RAISES. The old UNAVAILABLE
    pass-through made a panel without the floor look like a panel with it -
    a different scorer wearing the same field names - and the local database
    is deterministic, so a lookup failure is a defect, not weather. The only
    backend is the LOCAL database (`ontology_local.db` - offline, keyless);
    `require_ontology` says how to build it."""
    if check is None:
        require_ontology()
        from ontology_check import default_check_pair
        check = default_check_pair()
    out: dict[str, dict | None] = {}
    cache: dict[tuple[str, str], dict | None] = {}
    for key, (gt, pred) in pairs.items():
        ck = (gt, pred)
        if ck not in cache:
            try:
                cache[ck] = check(gt, pred)
            except Exception as e:                               # noqa: BLE001
                raise RuntimeError(
                    f"ontology lookup failed for {key} {ck!r}: {e}") from e
        out[key] = cache[ck]
    return out


def ontology_db_path() -> Path:
    """Where the local backend will look: TRUSTMED_ONTOLOGY_DB, else the file
    beside ontology_local.py (EVAL_DIR)."""
    forced = os.environ.get("TRUSTMED_ONTOLOGY_DB")
    if forced:
        return Path(forced)
    try:
        import ontology_local
        return Path(ontology_local.DB_PATH)
    except Exception:                                            # noqa: BLE001
        return EVAL_DIR / "ontology_local.db"


_PROBE_PAIR = ("Fabry disease", "Fabry disease")
_probe_verdict: str | None = None


def ontology_probe_verdict() -> str | None:
    """What the last `require_ontology` probe returned (None before any)."""
    return _probe_verdict


def require_ontology(db: Path | None = None) -> Path:
    """Preflight: refuse to run the panel without the ontology floor.

    Called before the first PAID judge call so a missing database fails for
    free. Checks the file AND runs one lookup through the real backend -
    SQLite opens lazily on the first pair, so a corrupt or schema-incompatible
    database would otherwise surface only after the judges were paid.
    Returns the database path, or raises with the command that builds it."""
    global _probe_verdict
    db = Path(db) if db is not None else ontology_db_path()
    if not db.exists():
        raise RuntimeError(
            f"ontology_local.db not found at {db}; the panel refuses to run "
            "without the ontology floor. Build it with "
            "`python build_ontology_db.py --download` in the eval dir, or "
            "point TRUSTMED_ONTOLOGY_DB at an existing database")
    try:
        from ontology_local import LocalOntology
        v = LocalOntology(db).check_pair(*_PROBE_PAIR)
    except Exception as e:                                       # noqa: BLE001
        raise RuntimeError(
            f"ontology backend at {db} failed its probe {_PROBE_PAIR}: {e}"
        ) from e
    verdict = str((v.get("verdict") if isinstance(v, dict) else v) or "")
    if not verdict or verdict.upper() == "UNAVAILABLE":
        raise RuntimeError(
            f"ontology backend at {db} returned no verdict for {_PROBE_PAIR}: "
            f"{v!r}")
    _probe_verdict = verdict
    return db


def assert_panel_deep_enough(judges: list[str], medgemma_url: str | None = None,
                             *, canned: bool = False) -> None:
    """Refuse, BEFORE the first paid call, a panel that cannot reach
    MIN_PANEL_JUDGES: fewer judges than the bar (a panel of two), or
    MedGemma requested with no --medgemma-url - it is tried LAST,
    after the OpenAI and Anthropic batches have been paid for, and every
    episode would then come back unjudged. `canned` = replies injected by
    the suites, which need no endpoint."""
    reachable = [j for j in judges
                 if canned or judge_spec(j)["provider"] != "local" or medgemma_url]
    if len(reachable) < MIN_PANEL_JUDGES:
        needs_url = (not medgemma_url
                     and any(judge_spec(j)["provider"] == "local" for j in judges))
        raise SystemExit(
            f"panel {judges} can reach {len(reachable)} judge(s), below "
            f"MIN_PANEL_JUDGES={MIN_PANEL_JUDGES}: every episode would come "
            "back unjudged after the paid judges were spent. Use the full panel"
            + (" and pass --medgemma-url" if needs_url else "") + ".")


# Resolution kinds a FLOOR may rest on. A floor overrules three judges, so the
# concept it rests on has to be the one the clinician wrote — an exact title,
# label, normalized label or exact synonym. Everything else is a SEARCH RESULT:
# `fuzzy` / `top_hit_fuzzy` accept a concept when half the tokens match, so one
# shared anatomical word carries the resolution while the disease identity is
# discarded (2026-08-18, found by tracing PMC5696670):
#
#   "Actinomycosis of the cecum" -> MONDO "cecum cancer"      (token: cecum)
#                               -> MedGen "Plasmacytoma"
#   "Hydatid cyst of the breast" -> MONDO "breast lipoma"     (token: breast)
#
# The prediction "cecal adenocarcinoma" is then a true subtype of "cecum
# cancer", so the floor promoted a 0.31 panel to 0.85 and kept an episode that
# answers CANCER for a bacterial infection. Two of the four but-for floor keeps
# in this run were this exact shape, and both are clinically opposite to the
# gold. The guard is deliberately narrow: it fires only where a floor would be
# RAISED (FULL/CORE), and only on the legs that actually decided the verdict.
TRUSTED_MATCHES = frozenset({
    "label", "normalized_label", "exact_title", "exact_synonym",
    "exact_title_synonym", "title", "synonym",
    "exact_title_normalized", "exact_synonym_normalized",
    "normalized_title", "normalized_synonym",
})
# `subtype_siblings` = ORDO types both terms as subtypes of one disorder
# (ontology_check.combine_legs -> CORE, 2026-08-25); it decides a floor, so
# its leg is vetted like the others
_DECIDING_RELATIONS = ("equivalent", "a_subtype_of_b", "b_subtype_of_a",
                       "subtype_siblings")


def _norm_term(t: str) -> str:
    """Comparison key: punctuation-, dash- and possessive-insensitive.

    "Pallister-Hall syndrome" (EN DASH in the corpus) and "Alzheimer's
    Disease" have to compare equal to the concepts literally named
    "Pallister-Hall syndrome" and "Alzheimer disease", or a legitimate floor
    is refused for typography. Apostrophes are deleted rather than spaced
    (so "Alzheimer's" -> "alzheimers") and a trailing plural/possessive -s is
    stripped per token."""
    import unicodedata
    # fold diacritics FIRST: the corpus writes "Rosai-Dorfman" as
    # "Rosaï-Dorfman" and "Sjogren" as "Sjögren", and an unfolded compare
    # calls those different concepts and refuses their (correct) floors
    t = unicodedata.normalize("NFKD", t or "")
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.strip().lower()
    for ch in "'’ʼ":
        t = t.replace(ch, "")
    for ch in ",.-/()‐‑‒–—―":
        t = t.replace(ch, " ")
    toks = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in t.split()]
    return " ".join(toks)


def _node_label(node: dict | None) -> str:
    """The label a leg resolved to, whichever source spelled it."""
    if not isinstance(node, dict):
        return ""
    return str(node.get("label") or node.get("title") or "")


def _side_kind(node: dict | None, term: str) -> str:
    """How well one resolved concept stands for the term it came from.

    exact      the concept IS the term (trusted match kind, or the label
               normalizes onto it — the corpus writes "Pallister-Hall" with an
               EN DASH and "Alzheimer's" with an apostrophe, which the
               backend's search reports as `fuzzy` while landing on exactly
               the right concept)
    contained  the label's words are all present in the term: the concept is
               the term with qualifiers stripped ("Probable Alzheimer disease"
               -> "Alzheimer disease", "HHT (Osler-Weber-Rendu syndrome)" ->
               "hereditary hemorrhagic telangiectasia")
    wandered   the label introduces a word the clinician never wrote, which is
               how a floor ends up resting on a different disease:
               "Actinomycosis of the cecum" -> "cecum cancer",
               "Hydatid cyst of the breast" -> "breast lipoma",
               "Probable Alzheimer disease" -> ORDO "presenilin 1"
    """
    if not isinstance(node, dict) or not node.get("match"):
        return "missing"
    label = _node_label(node)
    nt, nl = _norm_term(term), _norm_term(label)
    if str(node["match"]) in TRUSTED_MATCHES or nt == nl:
        return "exact"
    if nl and set(nl.split()) <= set(nt.split()):
        return "contained"
    return "wandered"


def _node_id(node: dict | None) -> str:
    """Whichever key this source calls its concept identifier."""
    if not isinstance(node, dict):
        return ""
    return str(node.get("id") or node.get("cui") or "")


def _leg_untrusted(leg: dict | None, terms: tuple[str, str]) -> list[str]:
    """Empty when this source's claim may carry a floor, else the reasons.

    A floor has to be ANCHORED: one endpoint must be the concept as written
    (`exact`), and the other may be that concept with qualifiers dropped
    (`contained`). Two `contained` sides are not enough — that is how
    "Hydatid cyst of the breast" and "Breast parasitic cyst" both collapse
    into the generic "Breast cyst" and a floor promotes the wrong parasite."""
    kinds = [(side, _side_kind((leg or {}).get(side), term))
             for side, term in zip(("a", "b"), terms)]
    # A side that landed on the SAME concept as a trusted anchor has not
    # wandered — it reached the anchor's own concept through a synonym, which
    # is why the relation reads `equivalent` at all: gold "Mucormycosis"
    # resolves by exact synonym onto the concept labelled "Zygomycosis", and
    # "Invasive Mucormycosis" reaches that identical concept by search. The
    # label test still governs pairs that land on DIFFERENT concepts, which is
    # every wrong-disease case ("cecum cancer" vs "cecum adenocarcinoma").
    ids = {side: _node_id((leg or {}).get(side)) for side, _ in kinds}
    kmap = dict(kinds)
    if ids["a"] and ids["a"] == ids["b"]:
        for side, other in (("a", "b"), ("b", "a")):
            if kmap[side] == "wandered" and kmap[other] == "exact":
                kmap[side] = "same_concept_as_anchor"
        kinds = [(s, kmap[s]) for s, _ in kinds]
    bad = [f"{side}:{k}:{_node_label((leg or {}).get(side))[:36]!r}"
           for side, k in kinds if k in ("wandered", "missing")]
    if bad:
        return bad
    if not any(k == "exact" for _, k in kinds):
        return [f"{side}:{k}:{_node_label((leg or {}).get(side))[:36]!r}"
                for side, k in kinds] + ["no-exact-anchor"]
    return []


def guard_verdict(verdict: dict | None, lookup=None) -> dict | None:
    """Neutralize a floor-raising verdict that rests on fuzzy resolution.

    Returns the verdict unchanged when it is trustworthy (or has no floor to
    give), and a COPY downgraded to UNKNOWN — carrying `guard` evidence, so
    the record still shows what was refused and why — when it is not.

    `lookup(term) -> {source: match_kind}` re-resolves the qualifier-stripped
    heads for a `head_terms_match` verdict, whose `per_source` legs are the
    UNMAPPED full strings and therefore say nothing about how the heads were
    matched. Without it, a head verdict is judged on the strictest reading:
    unmapped everywhere means nothing trustworthy decided it."""
    if not verdict:
        return verdict
    name = str(verdict.get("verdict") or "").upper()
    if name not in ("FULL", "CORE"):
        return verdict                       # PARTIAL/NONE/UNKNOWN floor nothing

    per_source = verdict.get("per_source") or {}
    head = verdict.get("head_check") or {}
    if verdict.get("direction") == "head_terms_match" and head:
        # the per_source legs here are the UNMAPPED full strings; the verdict
        # was decided on the qualifier-stripped heads, so those are what has
        # to be re-resolved and checked
        terms = (str(head.get("head_a") or ""), str(head.get("head_b") or ""))
        rels = head.get("head_relations") or {}
        deciding_srcs = [s for s, r in rels.items() if r in _DECIDING_RELATIONS]
        bad: list[str] = []
        resolved = 0
        if lookup is not None:
            for s in deciding_srcs:
                pair_bad: list[str] = []
                ok = True
                for term in terms:
                    node = (lookup(term) or {}).get(s)
                    if not node:
                        ok = False
                        continue
                    resolved += 1
                    pair_bad += _leg_untrusted({"a": node}, (term, term))
                if ok and not pair_bad:
                    trusted_src = True
                bad += pair_bad
        trusted = resolved > 0 and bool(locals().get("trusted_src"))
        matches = bad
    else:
        terms = (str(verdict.get("a") or ""), str(verdict.get("b") or ""))
        deciding = [leg for leg in per_source.values()
                    if isinstance(leg, dict)
                    and leg.get("relation") in _DECIDING_RELATIONS]
        # ONE trustworthy deciding source is enough. A floor is justified when
        # some ontology makes a same-disease claim about the terms as written;
        # a second source whose fuzzy search wandered onto a gene ("Probable
        # Alzheimer disease" -> ORDO "presenilin 1") should not veto MedGen's
        # exact-title agreement. What is NOT enough is a claim where EVERY
        # deciding source resolved onto some other concept.
        per_leg = [_leg_untrusted(leg, terms) for leg in deciding]
        trusted = any(not bad for bad in per_leg)
        matches = [m for bad in per_leg for m in bad]

    if trusted:
        return verdict
    out = dict(verdict)
    out["verdict"] = "UNKNOWN"
    out["implied_weight"] = 0.0
    out["guard"] = {"refused": name,
                    "reason": "floor rests on a concept that is not the term",
                    "untrusted": matches}
    out["flags"] = list(verdict.get("flags") or []) + [
        f"GUARD: {name} refused — deciding legs resolved onto "
        f"{sorted(set(matches)) or 'nothing'}"]
    return out


def _head_lookup():
    """`{source: match_kind}` per term from the local database, or None."""
    try:
        import sys as _sys
        _sys.path.insert(0, str(EVAL_DIR))
        from ontology_local import LocalOntology
        lo = LocalOntology()
    except Exception:                                            # noqa: BLE001
        return None

    def lookup(term: str) -> dict:
        if not term:
            return {}
        out: dict[str, str] = {}
        try:
            mg = lo.medgen_concept(term)
            if mg and mg.get("match"):
                out["medgen_umls"] = mg["match"]
        except Exception:                                        # noqa: BLE001
            pass
        for onto in ("mondo", "ordo"):
            try:
                d = lo.ols_lookup(term, onto)
                if d and d.get("match"):
                    out[onto] = d["match"]
            except Exception:                                    # noqa: BLE001
                pass
        return out
    return lookup


def _floorable(verdict: dict | None) -> dict | None:
    """Only a verdict the fusion knows how to read is handed to it; an
    `unavailable` marker is kept in the record but never fused.

    `guard_verdict` USED TO RUN HERE and no longer does (2026-08-18,
    after a cross-model review). It was written against the same defect the
    resolver was independently fixed for — a fuzzy rung that matched on a
    query's MODIFIER, so "Cutaneous Sporotrichosis" reached ORDO "Pai
    syndrome" and floored a wrong diagnosis. With the root fix in
    `ontology_local._fuzzy_best` (rare-token anchoring) the guard killed no
    additional false floor on this corpus and cost 2-3 legitimate keeps
    (7 ontology floors -> 0), because five defects made it refuse whole
    CLASSES rather than bad cases: the head branch hands `_leg_untrusted`
    match-kind STRINGS where it needs node dicts and never supplies a `b`
    side, a verdict carrying no flat `per_source` (the sweep-line shape
    nests it under `evidence`) is refused outright, containment is refused
    even when the prediction names the gold verbatim, and MedGen's
    `synonym_title` is missing from TRUSTED_MATCHES.

    And it broke this module's own contract: panel_judge is a BRIDGE, so a
    kept SFT episode and an eval row must mean the same thing. A scoring
    rule that exists only on the SFT side cannot hold that. The trust check
    is still a good idea — it belongs in the RESOLVER (`ontology_local` /
    `combine_legs`), where the node dicts are native and both consumers get
    it. `guard_verdict` and its helpers are kept below, unwired, as the
    starting point for that port."""
    if not verdict or str(verdict.get("verdict") or "").upper() == "UNAVAILABLE":
        return None
    return verdict


_HEAD_LOOKUP = None                 # set on first use by `ensure_head_lookup`


def ensure_head_lookup() -> None:
    global _HEAD_LOOKUP
    if _HEAD_LOOKUP is None:
        _HEAD_LOOKUP = _head_lookup()


def panel_block(judge_details: dict[str, dict], verdict: dict | None) -> dict:
    """One episode's `metrics.panel`: per-judge scores + the fused verdict."""
    fused = fuse_case(judge_details, _floorable(verdict))
    return {
        "judges": {name: {"t_reward": round(float(d.get("t_reward") or 0.0), 4),
                          "full": int(d.get("full_count") or 0),
                          "core": int(d.get("core_count") or 0),
                          "partial": int(d.get("partial_count") or 0),
                          "gt_count": int(d.get("gt_count") or 0),
                          "pred_count": int(d.get("pred_count") or 0)}
                   for name, d in judge_details.items()},
        "fused_t_reward": round(float(fused["median_t_reward"]), 4),
        "prefusion_t_reward": round(float(fused["median_t_reward_prefusion"]), 4),
        "verdict_source": fused["verdict_source"],
        "none_conflict": bool(fused["none_conflict"]),
        "n_judges": int(fused["n_judges"]),
        "judges_present": list(fused["judges_present"]),
        "ontology": verdict,
    }


# --------------------------------------------------------------------------- #
# backfill
# --------------------------------------------------------------------------- #

def is_dx(rec: dict) -> bool:
    return classify_outcome(rec)[0] == "dx"


def _socket_belt() -> None:
    # 2026-08-18: three parallel ontology stages sat wedged inside SSL
    # do_handshake with near-zero CPU for 45 minutes — the per-call
    # timeout=30 in `ontology_check._get` never fired (Windows handshake
    # wedge, same signature qc_filter's belt fixed). A process-wide default
    # makes ANY socket raise; `_get`'s retry ladder then degrades gracefully.
    import socket
    socket.setdefaulttimeout(75)


def backfill(records: Path, profiles: Path, judges: list[str], *,
             mode: str = "batch", medgemma_url: str | None = None,
             medgemma_model: str | None = None, limit: int | None = None,
             restrict: set[str] | None = None, raw_out: Path | None = None,
             _replies=None, _check=None) -> dict:
    """Score every dx episode in `records` and write the panel back into it.

    `restrict` is a set of done-keys: only those episodes are judged. That is
    how `qc_filter` spends the panel budget — an episode the deterministic gates
    already rejected is not going into the training set whatever three judges
    say about it, so it is never paid for.

    A PANEL THINNER THAN `MIN_PANEL_JUDGES` SCORES NOTHING. The block is still
    written (with `unjudged: true`, so the thin panel is inspectable) but
    `metrics.fused_t_reward` is not — and is REMOVED if an earlier run left one,
    because a number nobody should read is worse than no number. `qc_filter`
    then reports the episode as `unjudged` and escalates rather than rejects it.

    Every raw judge reply is appended to `raw_out` (default: `panel_raw.jsonl`
    beside the records). A parse failure with no text to read is not diagnosable.

    Atomic and idempotent, the way `score_records.backfill` is: streamed into a
    sibling tmp file and `os.replace`d, so a crash leaves the trajectories
    intact and a second run over the same replies reproduces the file."""
    _socket_belt()
    ensure_head_lookup()
    if _check is None:
        # before any paid call: no database, no panel
        print("ontology:", require_ontology())
    recs = [json.loads(l) for l in records.open(encoding="utf-8") if l.strip()]
    truth = {r["pmcid"]: gold_of(r) for r in load_profiles(profiles)}
    assert_judge_not_generator(recs, judges)
    assert_panel_deep_enough(judges, medgemma_url, canned=_replies is not None)

    pairs: dict[str, tuple[str, str]] = {}
    for rec in recs:
        key = done_key(rec)
        gt = truth.get(rec["meta"]["pmcid"])
        if restrict is not None and key not in restrict:
            continue
        if gt and is_dx(rec):
            pairs[key] = (gt, rec["metrics"].get("final_answer", ""))
    if limit:
        pairs = dict(list(pairs.items())[:limit])
    print(f"{len(pairs)} dx episode(s) of {len(recs)} -> panel {judges}")
    if not pairs:
        return {"records": len(recs), "judged": 0, "judges": {}}

    details, status, raw_rows = run_panel(pairs, judges, mode=mode,
                                          medgemma_url=medgemma_url,
                                          medgemma_model=medgemma_model,
                                          _replies=_replies)
    raw_path = raw_out or records.with_name(RAW_REPLIES_NAME)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("a", encoding="utf-8") as fh:
        for row in raw_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    # ONTOLOGY ONLY WHERE IT CAN CHANGE THE VERDICT (2026-08-18): the floor
    # is floor-never-ceiling, so a panel whose PREFUSION median already clears
    # the keep bar keeps whatever the ontology says — its lookups were pure
    # reporting at ~1s/rate-limited call, and they were ~60% of a qc pass's
    # wall clock. Below the bar every prefusion can still be raised (a 0.5
    # pair floored to 1.0 in B1, and unanimous-judges-wrong synonymy is the
    # floor's whole purpose), so everything under it is still looked up.
    import statistics as _stats

    def _prefusion(ds: dict | None) -> float | None:
        ts = [v.get("t_reward") for v in (ds or {}).values()
              if isinstance(v, dict) and v.get("t_reward") is not None]
        return _stats.median(ts) if ts else None

    _need = {k: p for k, p in pairs.items()
             if (_prefusion(details.get(k)) or 0.0) < 0.85}
    if len(_need) < len(pairs):
        print(f"  ontology: {len(_need)}/{len(pairs)} pair(s) below the bar "
              "(the rest keep on the panel alone)")
    verdicts = ontology_verdicts(_need, check=_check)

    blocks: dict[str, dict] = {}
    for key in pairs:
        if details[key]:
            # GUARDED floor (2026-08-25, judge-in-the-loop plan §3.1): the
            # fusion injects a match when a judge found none, so the raw
            # verdict would pay "disease" or a differential list. The guard is
            # the same function the live reward uses; the ontology lookup
            # itself was already done above, so this costs the D-v2 check only
            gt, pred = pairs[key]
            verdict = verdicts.get(key)
            guard_reason = None
            if verdict is not None:
                allowed, d = guarded_verdict(gt, pred, for_floor=True)
                guard_reason = d.get("reason")
                if allowed is None:
                    verdict = None
            block = panel_block(details[key], verdict)
            block["unjudged"] = block["n_judges"] < MIN_PANEL_JUDGES
            block["guard_reason"] = guard_reason
            blocks[key] = block

    tmp = records.with_name(records.name + ".tmp")
    n_written = n_thin = 0
    with records.open(encoding="utf-8") as src, \
            tmp.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            rec = json.loads(line)
            block = blocks.get(done_key(rec))
            if block is not None:
                rec["metrics"]["panel"] = block
                if block["unjudged"]:
                    # a median of fewer than two judges is not a panel verdict;
                    # leaving one behind from an earlier, deeper run would be a
                    # number the keep bar reads and nobody stands behind
                    rec["metrics"].pop("fused_t_reward", None)
                    n_thin += 1
                else:
                    rec["metrics"]["fused_t_reward"] = block["fused_t_reward"]
                    n_written += 1
            dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(tmp, records)

    kept = sum(1 for b in blocks.values()
               if not b["unjudged"] and b["fused_t_reward"] >= 0.85)
    return {"records": len(recs), "dx": len(pairs), "judged": n_written,
            "at_or_above_0.85": kept, "judges": status,
            "min_judges": MIN_PANEL_JUDGES,
            "thin_panel": n_thin, "raw_replies": str(raw_path),
            # never scored at all: no judge parsed for them
            "unjudged_dx": len(pairs) - len(blocks) + n_thin}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", type=Path, required=True,
                    help="trajectories.jsonl, rewritten in place")
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--judges", default=",".join(PANEL),
                    help="comma list from " + ", ".join(ALL_JUDGES)
                         + " (default: the frozen v1 panel)")
    ap.add_argument("--mode", choices=("batch", "live"), default="batch",
                    help="batch (default): OpenAI + Anthropic Batch APIs, -50%%")
    ap.add_argument("--medgemma-url", default=None,
                    help="OpenAI-compatible vLLM endpoint, e.g. "
                         "http://127.0.0.1:8000/v1")
    ap.add_argument("--medgemma-model", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None,
                    help="also write the run summary here")
    ap.add_argument("--raw-out", type=Path, default=None,
                    help=f"raw judge replies (default: {RAW_REPLIES_NAME} "
                         "beside --records)")
    a = ap.parse_args()

    judges = [j.strip() for j in a.judges.split(",") if j.strip()]
    unknown = [j for j in judges if j not in ALL_JUDGES]
    if unknown:
        raise SystemExit(f"unknown judge(s) {unknown}; known judges: "
                         f"{list(ALL_JUDGES)}")
    counts = backfill(a.records, a.profiles, judges, mode=a.mode,
                      medgemma_url=a.medgemma_url,
                      medgemma_model=a.medgemma_model, limit=a.limit,
                      raw_out=a.raw_out)
    print(json.dumps(counts, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
