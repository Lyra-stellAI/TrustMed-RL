
import argparse
import json
import os
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

from dotenv import load_dotenv

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# cwd, then code/, then the repo root. load_dotenv never overrides an
# already-set variable, so a real environment variable still wins over all
# three. The repo root matters: `kimi-k3` and `Baichuan_api_key` live in
# D:/TrustMed-RL/.env, not code/.env, and without it those judges fail with a
# 401 that looks like a bad key rather than a missing file.
load_dotenv()
load_dotenv(Path(__file__).resolve().parents[2] / ".env")
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# ---------------------------------------------------------------------------
# Verbatim from medexagent/evaluation/data.py
# ---------------------------------------------------------------------------


def extract_diagnosis(text: str) -> str | None:
    """Extract diagnosis from [DIAGNOSIS: ...] format."""
    if text is None:
        return None
    match = re.search(r'\[DIAGNOSIS:\s*(.+?)\]', text, re.IGNORECASE)
    return match.group(1).strip() if match else None


# ---------------------------------------------------------------------------
# The judge prompt, shared by all three providers: a fixed instructions
# block (ported from medexagent/evaluation/metrics.py's
# _JUDGE_PROMPT_TEMPLATE) plus a per-record dynamic turn. Splitting the two
# is what lets Claude and OpenAI cache the former -- see module docstring.
# ---------------------------------------------------------------------------

_JUDGE_INSTRUCTIONS = """
You are a medical expert evaluating a predicted diagnosis against a ground-truth diagnosis.

Ground truth:
{ground_truth}

Prediction:
{predicted}

### 1. Identify conditions

Identify all distinct medical conditions in the ground truth and prediction.

Count conditions by clinical meaning, not wording. Do not treat subtype, site, etiology, pathology, grade, stage, severity, or complication as a separate condition unless it is an independent diagnosis.

### 2. Match conditions

Match conditions one-to-one using the best overall assignment. Each condition can be matched at most once.

Classify each matched pair as:

* FULL: Same fully specified disease. Synonyms, abbreviations, spelling variants, and clinically equivalent wording count as FULL.

* CORE: captures core disease, but one or more clinically relevant qualifiers are missing or incorrect, such as subtype, site, etiology, pathology, severity, grade, stage, or complication.

For example:
{
"ground_truth": "Erysipelothrix bacteremia with endocarditis",
"predicted": "Erysipelothrix rhusiopathiae bacteremia",
"level": "core"
}
{
"ground_truth": "Catastrophic antiphospholipid syndrome",
"predicted": "Antiphospholipid syndrome",
"level": "core"
},

* PARTIAL: The core disease is not fully identified, but the prediction correctly identifies a meaningful component of the ground-truth diagnosis, such as an organism, complication, manifestation, or syndrome component.

A match requires either the same core disease or a specific component of the ground-truth diagnosis.


### 3. Output

Return only valid JSON using this format:

{
"gt_count": int,
"pred_count": int,
"matches": [
{
"ground_truth": "",
"predicted": "",
"level": ""
},
]
}

Report the number of distinct ground-truth and predicted conditions in "gt_count" and "pred_count".
Level must be one of "full", "core", or "partial".
Include only valid matched pairs in "matches". Unmatched conditions should not appear in "matches".
"""


from statistics import fmean


def score_judge_result(
    judge_result: dict,
    reward_min: float = 0.0,
    reward_max: float = 1.0,
    core_weight: float = 0.85,
    partial_weight: float = 0.50,
    return_details: bool = False,
) -> float | dict:
    """
    Compute diagnosis rewards from four-level LLM judge results.

    Match weights:
        FULL    = 1.00
        CORE    = core_weight
        PARTIAL = partial_weight
        NONE    = 0.00

    Primary reward:
        Tversky with alpha=0.3, beta=0.7,
        which penalizes missed ground-truth diagnoses more strongly.
    """

    gt = judge_result["gt_count"]
    pred = judge_result["pred_count"]
    matches = judge_result["matches"]

    # ------------------------------------------------------------
    # Count FULL, CORE, and PARTIAL one-to-one matches.
    # ------------------------------------------------------------
    full_count = sum(
        m["level"].lower() == "full"
        for m in matches
    )

    core_count = sum(
        m["level"].lower() == "core"
        for m in matches
    )

    partial_count = sum(
        m["level"].lower() == "partial"
        for m in matches
    )

    matched_count = (
        full_count
        + core_count
        + partial_count
    )

    unmatched_gt_count = gt - matched_count
    unmatched_pred_count = pred - matched_count

    if unmatched_gt_count < 0 or unmatched_pred_count < 0:
        raise ValueError(
            "Invalid judge output: number of matched pairs "
            "cannot exceed gt_count or pred_count."
        )

    # ------------------------------------------------------------
    # Soft TP gives graded credit:
    # FULL=1, CORE=core_weight, PARTIAL=partial_weight.
    # ------------------------------------------------------------
    soft_tp = (
        full_count
        + core_weight * core_count
        + partial_weight * partial_count
    )

    # ------------------------------------------------------------
    # Soft FN is the ground-truth diagnostic mass not recovered.
    # ------------------------------------------------------------
    soft_fn = gt - soft_tp

    # ------------------------------------------------------------
    # Soft FP is the predicted diagnostic mass not supported by GT.
    # ------------------------------------------------------------
    soft_fp = pred - soft_tp

    soft_fn = max(0.0, soft_fn)
    soft_fp = max(0.0, soft_fp)

    def safe_divide(
        numerator: float,
        denominator: float,
        empty_value: float = 1.0,
    ) -> float:
        if denominator == 0:
            return empty_value
        return numerator / denominator

    # ============================================================
    # 1. TVERSKY REWARD
    # Tversky controls the relative penalty for false positives
    # and false negatives:
    # TP / (TP + alpha*FP + beta*FN).
    # ============================================================

    def tversky(alpha: float, beta: float) -> float:
        return safe_divide(
            soft_tp,
            soft_tp
            + alpha * soft_fp
            + beta * soft_fn,
        )

    # Balanced: FP and FN receive equal penalties.
    # alpha=beta=0.5 is equivalent to Dice/F1.
    tversky_balanced = tversky(
        alpha=0.50,
        beta=0.50,
    )

    # FN-heavy: missed ground-truth diagnoses are penalized more.
    # Recommended primary clinical setting when recall is prioritized.
    tversky_fn_heavy = tversky(
        alpha=0.30,
        beta=0.70,
    )

    # FP-heavy: unsupported extra diagnoses are penalized more.
    tversky_fp_heavy = tversky(
        alpha=0.70,
        beta=0.30,
    )

    # Use FN-heavy Tversky as the primary T-reward.
    t_reward = tversky_fn_heavy

    # ============================================================
    # 2. JACCARD REWARD
    # Jaccard measures weighted intersection over weighted union:
    # TP / (TP + FP + FN).
    # ============================================================

    jaccard_weighted = safe_divide(
        soft_tp,
        soft_tp + soft_fp + soft_fn,
    )

    # Count-based Jaccard: the same intersection-over-union with every matched
    # pair counting exactly 1 regardless of level -- |matches| / |union of
    # conditions|. This is the number the batch path's counts-only scorer used
    # to report as its `reward`; it is kept alongside the weighted form so the
    # two are directly comparable per record. For a single core match with
    # gt_count == pred_count == 1 it reads 1.0 where the weighted form reads
    # 0.85/1.15 = 0.739 -- the gap IS the level information.
    jaccard_count = safe_divide(
        float(matched_count),
        float(gt + pred - matched_count),
    )

    # ============================================================
    # 3. DICE / F1 REWARD
    # Dice/F1 is the harmonic overlap measure:
    # 2*TP / (2*TP + FP + FN).
    # ============================================================

    dice_f1 = safe_divide(
        2.0 * soft_tp,
        2.0 * soft_tp + soft_fp + soft_fn,
    )

    # ============================================================
    # 4. GRADED ACCURACY
    # ACC gives graded diagnostic credit while penalizing both
    # missing diagnoses and unsupported extra diagnoses.
    # ============================================================

    acc = safe_divide(
        soft_tp,
        max(gt, pred),
    )

    # ============================================================
    # 5. EXACT / STRICT / LENIENT ACCURACY (paper definition, 2026-09-19)
    # m = gt_count, n = pred_count, F / C = FULL / CORE matched pairs.
    #   ACC_EXACT   = 1{F = m = n}   full semantic set match
    #   ACC_STRICT  = 1{F = m}       every ground-truth condition FULL
    #   ACC_LENIENT = 1{F + C = m}   every ground-truth condition FULL or CORE
    # exact <= strict <= lenient. Strict and lenient permit unmatched
    # predictions; those are penalised through precision and Tversky.
    # ============================================================

    acc_exact = float(
        full_count == gt
        and gt == pred
    )

    acc_strict = float(
        full_count == gt
    )

    acc_lenient = float(
        full_count + core_count == gt
    )

    # ------------------------------------------------------------
    # Scale the primary T-reward to [reward_min, reward_max].
    # ------------------------------------------------------------
    reward = (
        reward_min
        + (reward_max - reward_min) * t_reward
    )

    details = {
        "reward": reward,

        # Primary reward
        "t_reward": t_reward,

        # Three Tversky settings
        "tversky_balanced_0.5_0.5": tversky_balanced,
        "tversky_fn_heavy_0.3_0.7": tversky_fn_heavy,
        "tversky_fp_heavy_0.7_0.3": tversky_fp_heavy,

        # Other metrics. The two Jaccard forms differ only in whether a match's
        # level counts; the old `jaccard_reward` name (an alias of the weighted
        # form) is gone -- one value, one name.
        "jaccard_weighted": jaccard_weighted,
        "jaccard_count": jaccard_count,
        "dice_f1": dice_f1,
        "acc": acc,
        "acc_exact": acc_exact,
        "acc_strict": acc_strict,
        "acc_lenient": acc_lenient,

        # Raw counts
        "gt_count": gt,
        "pred_count": pred,
        "full_count": full_count,
        "core_count": core_count,
        "partial_count": partial_count,
        "matched_count": matched_count,
        "unmatched_gt_count": unmatched_gt_count,
        "unmatched_pred_count": unmatched_pred_count,

        # Weighted counts used by soft metrics
        "soft_tp": soft_tp,
        "soft_fp": soft_fp,
        "soft_fn": soft_fn,

        # Match weights
        "full_weight": 1.0,
        "core_weight": core_weight,
        "partial_weight": partial_weight,
    }

    return details if return_details else reward


import math
from typing import Any


def aggregate_case_scores(
    judge_scores: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Aggregate all diagnosis-evaluation metrics across J judges.

    Continuous / graded metrics are averaged:
        - T-reward
        - Tversky (all alpha/beta settings)
        - Jaccard
        - Dice/F1
        - graded accuracy
        - A_lenient, according to the specified aggregation rule

    Binary metrics are aggregated by majority vote:
        - A
        - A_exact   (F = m = n)
        - A_strict  (F = m)

    Majority threshold:
        ceil(J / 2)
    """

    if not judge_scores:
        raise ValueError(
            "judge_scores must contain at least one judge result."
        )

    J = len(judge_scores)
    majority_threshold = math.ceil(J / 2)

    def mean_metric(name: str) -> float | None:
        """Average a metric across all judges, or None if no judge reports it.

        `graded_acc` is asked for here but emitted by no scorer in this module,
        so a strict lookup raised KeyError on the first real record and took the
        whole aggregation with it. Missing means missing -- reported as None
        rather than silently substituted with 0.0, which would read as "every
        judge scored zero" instead of "nobody measured this".
        """
        values = [
            float(result[name])
            for result in judge_scores
            if name in result and result[name] is not None
        ]
        return sum(values) / len(values) if values else None

    def majority_metric(name: str) -> int | None:
        """Aggregate a binary metric by majority vote, or None if unreported."""
        values = [
            int(result[name])
            for result in judge_scores
            if name in result and result[name] is not None
        ]
        if not values:
            return None

        if any(value not in {0, 1} for value in values):
            raise ValueError(
                f"{name} must be binary (0 or 1) "
                "for majority-vote aggregation."
            )

        return int(
            sum(values) >= majority_threshold
        )

    # ============================================================
    # 1. T-REWARD
    # Mean diagnosis reward across judges.
    # ============================================================
    t_reward = mean_metric("t_reward")

    # ============================================================
    # 2. BALANCED TVERSKY
    # Mean Tversky score with alpha=0.5 and beta=0.5.
    # ============================================================
    tversky_balanced = mean_metric(
        "tversky_balanced_0.5_0.5"
    )

    # ============================================================
    # 3. FN-HEAVY TVERSKY
    # Mean Tversky score with alpha=0.3 and beta=0.7,
    # placing greater penalty on missed diagnoses.
    # ============================================================
    tversky_fn_heavy = mean_metric(
        "tversky_fn_heavy_0.3_0.7"
    )

    # ============================================================
    # 4. FP-HEAVY TVERSKY
    # Mean Tversky score with alpha=0.7 and beta=0.3,
    # placing greater penalty on unsupported extra diagnoses.
    # ============================================================
    tversky_fp_heavy = mean_metric(
        "tversky_fp_heavy_0.7_0.3"
    )

    # ============================================================
    # 5. JACCARD
    # Mean weighted intersection-over-union score across judges.
    # ============================================================
    # Both Jaccard forms, aggregated the same way: weighted uses the
    # full/core/partial soft counts, count-based treats every matched pair
    # as 1.
    jaccard_weighted = mean_metric(
        "jaccard_weighted"
    )
    jaccard_count = mean_metric(
        "jaccard_count"
    )

    # ============================================================
    # 6. DICE / F1
    # Mean weighted Dice/F1 overlap score across judges.
    # ============================================================
    dice_f1 = mean_metric(
        "dice_f1"
    )

    # ============================================================
    # 7. GRADED ACCURACY
    # Mean graded diagnostic accuracy across judges.
    # ============================================================
    graded_acc = mean_metric(
        "graded_acc"
    )

    # ============================================================
    # 8. ACCURACY (A)
    # Binary case-level accuracy aggregated by majority vote.
    # ============================================================
    acc = majority_metric(
        "acc"
    )

    # ============================================================
    # 8b. EXACT ACCURACY (A_exact)
    # Binary exact accuracy (F = m = n) aggregated by majority vote.
    # ============================================================
    acc_exact = majority_metric(
        "acc_exact"
    )

    # ============================================================
    # 9. STRICT ACCURACY (A_strict)
    # Binary strict accuracy aggregated by majority vote.
    # ============================================================
    acc_strict = majority_metric(
        "acc_strict"
    )

    # ============================================================
    # 10. LENIENT ACCURACY (A_lenient)
    # Mean lenient accuracy across judges, as specified.
    # For binary per-judge scores, this is the fraction of judges
    # assigning a leniently correct diagnosis.
    # ============================================================
    acc_lenient = mean_metric(
        "acc_lenient"
    )

    return {
        "num_judges": J,
        "majority_threshold": majority_threshold,

        # Aggregated evaluation metrics
        "t_reward": t_reward,
        "tversky_balanced_0.5_0.5": tversky_balanced,
        "tversky_fn_heavy_0.3_0.7": tversky_fn_heavy,
        "tversky_fp_heavy_0.7_0.3": tversky_fp_heavy,
        "jaccard_weighted": jaccard_weighted,
        "jaccard_count": jaccard_count,
        "dice_f1": dice_f1,
        "graded_acc": graded_acc,
        "acc": acc,
        "acc_exact": acc_exact,
        "acc_strict": acc_strict,
        "acc_lenient": acc_lenient,

        # Per-judge values for auditing
        "per_judge": {
            "t_reward": [
                s.get("t_reward")
                for s in judge_scores
            ],
            "tversky_balanced_0.5_0.5": [
                s.get("tversky_balanced_0.5_0.5")
                for s in judge_scores
            ],
            "tversky_fn_heavy_0.3_0.7": [
                s.get("tversky_fn_heavy_0.3_0.7")
                for s in judge_scores
            ],
            "tversky_fp_heavy_0.7_0.3": [
                s.get("tversky_fp_heavy_0.7_0.3")
                for s in judge_scores
            ],
            "jaccard_weighted": [
                s.get("jaccard_weighted")
                for s in judge_scores
            ],
            "jaccard_count": [
                s.get("jaccard_count")
                for s in judge_scores
            ],
            "dice_f1": [
                s.get("dice_f1")
                for s in judge_scores
            ],
            "graded_acc": [
                s.get("graded_acc")
                for s in judge_scores
            ],
            "acc": [
                s.get("acc")
                for s in judge_scores
            ],
            "acc_exact": [
                s.get("acc_exact")
                for s in judge_scores
            ],
            "acc_strict": [
                s.get("acc_strict")
                for s in judge_scores
            ],
            "acc_lenient": [
                s.get("acc_lenient")
                for s in judge_scores
            ],
        },

        # Majority-vote audit information
        "acc_positive_votes": sum(
            int(s["acc"])
            for s in judge_scores
        ),
        "acc_exact_positive_votes": sum(
            int(s["acc_exact"])
            for s in judge_scores
        ),
        "acc_strict_positive_votes": sum(
            int(s["acc_strict"])
            for s in judge_scores
        ),
    }

JUDGE_TEMPERATURE = 0.9
JUDGE_MAX_TOKENS = 150

GEMMA_THINKING_CONFIG = {"thinking_level": "MINIMAL"}

# Kimi (Moonshot) and Baichuan are both OpenAI-compatible, so they reuse the
# chat-completions call shape and differ only in base URL, key and quirks.
KIMI_BASE_URL = "https://api.moonshot.ai/v1"
BAICHUAN_BASE_URL = "https://api.baichuan-ai.com/v1"

# Env var names as this repo's .env actually spells them, with the conventional
# names as fallbacks. `kimi-k3` contains a hyphen, so it is not a legal shell
# identifier and can only arrive via the .env file.
KIMI_KEY_NAMES = ("kimi-k3", "KIMI_API_KEY", "MOONSHOT_API_KEY")
BAICHUAN_KEY_NAMES = ("Baichuan_api_key", "BAICHUAN_API_KEY")

# Baichuan-M3 is a thinking model and the same trap as gemma applies, but the
# fix is different: `budget_tokens` is REJECTED below 1024 ("must be greater
# than or equal to 1024"), so thinking cannot be switched off, only bounded.
# max_tokens must then clear that floor with room for the answer, or the model
# spends the whole budget reasoning and returns empty text -- which
# _parse_judge_response turns into (1, 1, 0), i.e. reward 0 on every record,
# silently. Measured: budget 1024 + max_tokens 1200 answers in 862 completion
# tokens and emits the three-line format exactly.
# 1024 is the API FLOOR, not a choice: anything lower is rejected with
# "`budget_tokens` must be greater than or equal to 1024". This is already the
# least thinking Baichuan-M3 can be made to do.
BAICHUAN_THINKING_BUDGET = 1024
# A CEILING, not an allocation -- unused headroom is neither billed nor waited
# on, so sizing it generously costs nothing while sizing it tight breaks things.
# At 1200 only ~176 tokens remained after the reasoning: enough for a three-line
# reply but not for the rubric's JSON, and 8 of 24 replies came back
# mid-token-truncated and unparseable. Measured actual use on a real case: 1099
# completion tokens.
BAICHUAN_MAX_TOKENS = 2600

# Moonshot's Batch API is ~40% cheaper than live calls but only serves these
# models -- kimi-k3 is live-only. Batch mode substitutes KIMI_BATCH_DEFAULT and
# says so, rather than silently judging with a different model than the flag
# names or failing validation an hour in.
KIMI_BATCH_MODELS = ("kimi-k2.6", "kimi-k2.5")
KIMI_BATCH_DEFAULT = "kimi-k2.6"
KIMI_COMPLETION_WINDOW = "24h"

# K3 thinks on every call and cannot be told not to, only how hard. `low` is
# right for a judge that outputs three integers. The budget must clear the
# reasoning or `content` comes back empty with finish_reason=length: measured,
# a clean call spends ~190 completion tokens, ~150 of them reasoning, so the
# shared JUDGE_MAX_TOKENS (150) is unusable here.
# "low" is the minimum the API offers (low | high | max, default max), so this
# is already the least thinking K3 can be made to do; it cannot be disabled.
# gpt-5 family: reasoning tokens are billed but never returned, so the budget
# must cover them plus the answer. "low" is the cheapest effort that still
# answers; measured 89 completion tokens on a trivial prompt.
GPT5_REASONING_EFFORT = "low"
GPT5_MAX_COMPLETION_TOKENS = 2000

KIMI_REASONING_EFFORT = "low"
# Ceiling, not allocation: measured actual use is 178 completion tokens on a real
# case, so this is ~11x headroom that is never billed. It exists because at the
# shared JUDGE_MAX_TOKENS (150) the reasoning consumed the whole budget and
# `content` came back EMPTY with finish_reason=length -- a silent reward 0.
KIMI_MAX_COMPLETION_TOKENS = 2000


class _RateLimiter:
    """Blocks each caller until fewer than `max_calls` calls have gone out in
    the trailing `period` seconds, so N concurrent worker threads throttle
    themselves down to one shared budget instead of bursting past it."""

    def __init__(self, max_calls: int, period: float):
        self._max_calls = max_calls
        self._period = period
        self._lock = threading.Lock()
        self._call_times: deque[float] = deque()

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                while self._call_times and now - self._call_times[0] >= self._period:
                    self._call_times.popleft()
                if len(self._call_times) < self._max_calls:
                    self._call_times.append(now)
                    return
                sleep_for = self._period - (now - self._call_times[0])
            time.sleep(max(sleep_for, 0.05))


# Gemma's live-only quota is 30 requests/minute per model (see the 429
# RESOURCE_EXHAUSTED body: "limit: 30, model: gemma-4-26b"). Capped a bit
# below that so the retry attempts judge_diagnosis_score itself makes on a
# transient error don't also count toward tripping the same wall.
GEMMA_RATE_LIMITER = _RateLimiter(max_calls=25, period=60.0)
# Moonshot has per-minute limits too, so it gets the same treatment rather than
# being hammered from N worker threads.
KIMI_RATE_LIMITER = _RateLimiter(max_calls=25, period=60.0)


def _user_content(predicted: str, ground_truth: str) -> str:
    return f"Ground truth diagnosis: {ground_truth}\nPredicted diagnosis: {predicted}"


# Anthropic-only: _JUDGE_INSTRUCTIONS as its own system content block, with
# cache_control set. Every Claude call, live or batched, uses this plus
# _user_content's per-record user turn.
CLAUDE_SYSTEM_BLOCKS = [
    {
        "type": "text",
        "text": _JUDGE_INSTRUCTIONS,
        # Only actually engages once this block clears Anthropic's per-model
        # minimum (1024 tokens for Sonnet/Opus) -- below that, cache_control
        # is silently a no-op rather than an error, so this is harmless even
        # on an instructions block this short, and correct if it grows later
        # (e.g. few-shot examples added to it).
        "cache_control": {"type": "ephemeral"},
    },
]


def _parse_judge_result(response: str) -> dict | None:
    """Raw judge text -> the rubric's dict with `matches`, or None.

    The level-aware scorer needs match LEVELS (full/core/partial), which
    _parse_judge_response throws away when it collapses to three integers. This
    keeps them, so t_reward / dice_f1 / the tversky variants can be computed at
    all -- they were unreachable while the only parser returned counts.
    """
    text = (response or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("matches"), list):
        return None
    obj.setdefault("gt_count", 1)
    obj.setdefault("pred_count", 1)
    return obj


def _parse_judge_response(response: str) -> tuple[int, int, int]:
    """Parse a judge response into (gt_count, pred_count, matched).

    JSON FIRST, because that is what _JUDGE_INSTRUCTIONS actually asks for:
    {"gt_count": n, "pred_count": n, "matches": [{"level": "full"|"core"|...}]}.
    The line-prefix branch below only recognises `gt_count:` / `matched:`, and a
    JSON line reads `"gt_count": 1,` -- so every well-formed reply fell through
    to the (1, 1, 0) default and scored reward 0, for EVERY provider. Verified
    against real replies from gpt-4o, kimi-k3 and Baichuan-M3, all of which
    return correct JSON and all of which scored 0 before this.

    `matched` is the number of matched pairs, ignoring level. The full/core/
    partial weighting lives in score_judge_result, fed by _parse_judge_result's
    level-keeping view of the same reply; reproducing its weights here would
    silently pick a winner between two different scoring schemes, which is a
    decision for _detail_from_judge, not this parser.
    """
    text = (response or "").strip()
    if text.startswith("```"):                  # ```json ... ``` fences
        text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            gt = max(1, int(obj.get("gt_count", 1)))
            pred = max(1, int(obj.get("pred_count", 1)))
            matches = obj.get("matches")
            if isinstance(matches, list):
                matched = len(matches)
            else:                               # some models emit a bare count
                matched = max(0, int(obj.get("matched", 0)))
            return gt, pred, min(matched, gt, pred)
        except (ValueError, TypeError, AttributeError):
            pass                                # fall through to the line format

    gt_count, pred_count, matched = 1, 1, 0
    for line in response.split("\n"):
        line = line.strip().lower()
        if line.startswith("gt_count:"):
            try:
                gt_count = max(1, int(line.split(":")[1].strip()))
            except (ValueError, IndexError):
                pass
        elif line.startswith("pred_count:"):
            try:
                pred_count = max(1, int(line.split(":")[1].strip()))
            except (ValueError, IndexError):
                pass
        elif line.startswith("matched:"):
            try:
                matched = max(0, int(line.split(":")[1].strip()))
            except (ValueError, IndexError):
                pass

    matched = min(matched, gt_count, pred_count)
    return gt_count, pred_count, matched


# ---------------------------------------------------------------------------
# Live mode: one shared retry/parse loop (judge_diagnosis_score), one tiny
# raw-request function per provider (_CALL_FN). Only the request itself
# differs between providers -- retries, backoff, and response parsing are
# written once.
# ---------------------------------------------------------------------------


def _call_openai(client, model: str, predicted: str, ground_truth: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_INSTRUCTIONS},
            {"role": "user", "content": _user_content(predicted, ground_truth)},
        ],
        max_tokens=JUDGE_MAX_TOKENS, temperature=JUDGE_TEMPERATURE,
    )
    return resp.choices[0].message.content or ""


def _call_anthropic(client, model: str, predicted: str, ground_truth: str) -> str:
    message = client.messages.create(
        model=model, max_tokens=JUDGE_MAX_TOKENS, temperature=JUDGE_TEMPERATURE,
        system=CLAUDE_SYSTEM_BLOCKS,
        messages=[{"role": "user", "content": _user_content(predicted, ground_truth)}],
    )
    return "".join(b.text for b in message.content if getattr(b, "text", None))


def _call_gemma(client, model: str, predicted: str, ground_truth: str) -> str:
    from google.genai import types

    GEMMA_RATE_LIMITER.acquire()
    resp = client.models.generate_content(
        model=model, contents=_user_content(predicted, ground_truth),
        config=types.GenerateContentConfig(
            system_instruction=_JUDGE_INSTRUCTIONS,
            temperature=JUDGE_TEMPERATURE, max_output_tokens=JUDGE_MAX_TOKENS,
            thinking_config=types.ThinkingConfig(**GEMMA_THINKING_CONFIG),
        ),
    )
    return resp.text or ""


def _call_gpt5(client, model: str, predicted: str, ground_truth: str) -> str:
    """OpenAI reasoning models (gpt-5 family). Same endpoint as _call_openai,
    different parameter contract -- which is why it is its own provider rather
    than a model swap on `openai`:

    * `max_tokens` is REJECTED ("Unsupported parameter: 'max_tokens' is not
      supported with this model. Use 'max_completion_tokens' instead"), and the
      budget has to cover hidden reasoning tokens as well as the answer.
    * sampling knobs are fixed, so no temperature is sent, exactly as for
      kimi-k3. The judge therefore runs at this model's own sampling rather than
      the shared JUDGE_TEMPERATURE -- worth remembering when comparing it with
      gpt-4o, which does honour it.
    * `reasoning_effort` is dialled down: this judge emits a short verdict, not
      an argument, and effort is the only lever on how much invisible thinking
      gets billed.

    Registering it separately also means gpt-4o and gpt-5 can sit on the judge
    board at the same time; `judge_specs` is keyed by provider, so one provider
    cannot carry two models.
    """
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_INSTRUCTIONS},
            {"role": "user", "content": _user_content(predicted, ground_truth)},
        ],
        max_completion_tokens=GPT5_MAX_COMPLETION_TOKENS,
        reasoning_effort=GPT5_REASONING_EFFORT,
    )
    return resp.choices[0].message.content or ""


def _call_kimi(client, model: str, predicted: str, ground_truth: str) -> str:
    """Moonshot/Kimi. OpenAI-compatible in shape, with three K3 rules.

    Sampling parameters are FIXED for K3 and must be omitted: sending the
    JUDGE_TEMPERATURE the other providers use returns
    `400 invalid temperature: only 1 is allowed for this model`. So this caller
    sends neither temperature nor top_p, and the judge runs at the model's
    fixed sampling rather than the shared setting -- worth knowing when
    comparing its scores against the others.

    Thinking is ALWAYS on for K3 and cannot be disabled, only dialled with
    `reasoning_effort`. Effort is set low because this judge emits three
    integers, not an argument. The budget is `max_completion_tokens`, and it has
    to clear the reasoning: measured, a clean call spends ~190 completion tokens
    of which ~150 are reasoning, while JUDGE_MAX_TOKENS (150) returns
    finish_reason=length with EMPTY content -- which _parse_judge_response turns
    into (1, 1, 0), i.e. a silent reward 0.

    Reasoning arrives as a separate `reasoning_content` field, so `.content` is
    already just the answer and needs no stripping.
    """
    KIMI_RATE_LIMITER.acquire()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_INSTRUCTIONS},
            {"role": "user", "content": _user_content(predicted, ground_truth)},
        ],
        max_completion_tokens=KIMI_MAX_COMPLETION_TOKENS,
        reasoning_effort=KIMI_REASONING_EFFORT,
    )
    return resp.choices[0].message.content or ""


def _call_baichuan(client, model: str, predicted: str, ground_truth: str) -> str:
    """Baichuan-M3. OpenAI-compatible in shape, with two deviations.

    `thinking.budget_tokens` is mandatory-ish here: the model reasons by default
    and, left alone, spends the entire completion budget doing it and returns an
    empty string. The floor is 1024 (lower values are rejected outright), so
    JUDGE_MAX_TOKENS is overridden with BAICHUAN_MAX_TOKENS to leave room for the
    answer after the reasoning.

    The `thinking` parameter is M2/M3 only -- M3-Plus 400s on it -- and M3-Plus
    additionally rejects the system role, so both are handled by falling back
    rather than by branching on a model-name guess.
    """
    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_INSTRUCTIONS},
            {"role": "user", "content": _user_content(predicted, ground_truth)},
        ],
        max_tokens=BAICHUAN_MAX_TOKENS, temperature=JUDGE_TEMPERATURE,
        extra_body={"thinking": {"budget_tokens": BAICHUAN_THINKING_BUDGET}},
    )
    try:
        resp = client.chat.completions.create(**kwargs)
    except Exception as exc:  # noqa: BLE001 -- model-variant capability differences
        msg = str(exc)
        if "budget_tokens" in msg and "only applicable" in msg:
            kwargs.pop("extra_body")                  # M3-Plus: no thinking knob
        if "role only supports" in msg or "role" in msg and "support" in msg:
            # M3-Plus: no system role. Fold the instructions into the user turn.
            kwargs["messages"] = [{
                "role": "user",
                "content": _JUDGE_INSTRUCTIONS + "\n\n"
                           + _user_content(predicted, ground_truth),
            }]
            kwargs.pop("extra_body", None)
        else:
            raise
        resp = client.chat.completions.create(**kwargs)
    return resp.choices[0].message.content or ""


_CALL_FN = {"openai": _call_openai, "anthropic": _call_anthropic, "gemma": _call_gemma,
            "kimi": _call_kimi, "baichuan": _call_baichuan, "gpt5": _call_gpt5}


# Side channel for the level-aware scorer. judge_diagnosis_score's return type
# is (gt, pred, matched) and is depended on elsewhere, so the richer parse rides
# alongside rather than changing that contract. Bounded: one entry per in-flight
# call, cleared as soon as the orchestrator reads it.
_LAST_JUDGE_RESULT: dict = {}


def judge_diagnosis_score(
    predicted: str, ground_truth: str, provider: str, client, model_name: str,
    max_retries: int = 3, session_id: str | None = None,
) -> tuple[int, int, int]:
    """One retry/parse loop for every provider -- swap `provider` and the only
    thing that changes is which _CALL_FN entry actually makes the request.

    Each attempt is timed and traced, including the failing ones: a judge that
    is quietly erroring and falling back to (1, 1, 0) looks identical in the
    output to one that scored every case zero, and the trace is what separates
    them.
    """
    call = _CALL_FN[provider]
    session = session_id or judge_session_id(model_name, 0)
    for attempt in range(max_retries):
        started = time.perf_counter()
        try:
            text = call(client, model_name, predicted, ground_truth).strip()
            counts = _parse_judge_response(text)
            _LAST_JUDGE_RESULT[(provider, model_name, predicted, ground_truth)] =                 _parse_judge_result(text)
            _trace_judge_call(provider=provider, model_name=model_name,
                              session_id=session, predicted=predicted,
                              ground_truth=ground_truth, response=text,
                              latency_ms=(time.perf_counter() - started) * 1000,
                              counts=counts)
            return counts
        except Exception as e:
            latency_ms = (time.perf_counter() - started) * 1000
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"[{provider}:{model_name}] judge API request failed after {max_retries} attempts: {e}")
                _trace_judge_call(provider=provider, model_name=model_name,
                                  session_id=session, predicted=predicted,
                                  ground_truth=ground_truth, response="",
                                  latency_ms=latency_ms, counts=(1, 1, 0),
                                  error=f"{type(e).__name__}: {e}"[:500])
                return 1, 1, 0


# ---------------------------------------------------------------------------
# Batch mode: one shared submit -> poll -> fetch loop (run_judge_batch), one
# (submit, status, results) adapter triple per batch-capable provider
# (_BATCH_ADAPTERS). OpenAI and Anthropic's own Batch APIs have a genuinely
# different request/response shape (confirmed against the installed SDKs,
# not guessed from memory):
#   - OpenAI: upload a JSONL file of {custom_id, method, url, body} lines,
#     then batches.create(input_file_id=...); results come back as another
#     JSONL file fetched via files.content().
#   - Anthropic: inline anthropic.types.messages.batch_create_params.Request
#     objects passed straight to messages.batches.create(requests=...);
#     results stream from messages.batches.results().
#
# Gemma is deliberately absent from BATCH_CAPABLE / _BATCH_ADAPTERS -- see
# module docstring for the two independent confirmations (supported_actions
# metadata, and an actual submitted job) that gemma-4-26b-a4b-it has no
# batchGenerateContent endpoint to submit to.
# ---------------------------------------------------------------------------

# kimi is deliberately NOT here: the judge model is pinned to kimi-k3, which has
# no batch endpoint, so it always takes the live path. The adapter below still
# works for kimi-k2.6/k2.5 -- add "kimi" back here and set --kimi-model to a
# batch model to use it.
BATCH_CAPABLE = ("openai", "anthropic")

# The tighter of the two batch-capable providers' per-batch request-count
# limits is OpenAI's (50,000 requests / 200MB); chunking here at a safe
# margin below that keeps one call site correct for both rather than
# tracking two different limits.
BATCH_CHUNK_SIZE = 40_000
BATCH_POLL_SECONDS = 10


def _openai_batch_submit(client, model: str, items: list[tuple[str, str, str]]) -> str:
    import io

    lines = []
    for cid, predicted, ground_truth in items:
        lines.append(json.dumps({
            "custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
            "body": {
                "model": model,
                "messages": [
                    {"role": "system", "content": _JUDGE_INSTRUCTIONS},
                    {"role": "user", "content": _user_content(predicted, ground_truth)},
                ],
                "max_tokens": JUDGE_MAX_TOKENS, "temperature": JUDGE_TEMPERATURE,
            },
        }))
    buf = io.BytesIO(("\n".join(lines) + "\n").encode())
    buf.name = "judge_batch.jsonl"  # files.create() needs a filename on the buffer
    file = client.files.create(file=buf, purpose="batch")
    batch = client.batches.create(
        input_file_id=file.id, endpoint="/v1/chat/completions", completion_window="24h",
    )
    return batch.id


def _openai_batch_status(client, handle: str) -> tuple[bool, str]:
    batch = client.batches.retrieve(handle)
    c = batch.request_counts
    ended = batch.status in ("completed", "failed", "expired", "cancelled")
    return ended, f"{batch.status} completed={c.completed} failed={c.failed} total={c.total}"


def _openai_batch_results(client, handle: str) -> dict[str, str | None]:
    batch = client.batches.retrieve(handle)
    out: dict[str, str | None] = {}
    if not batch.output_file_id:
        return out
    content = client.files.content(batch.output_file_id).text
    for line in content.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = row["custom_id"]
        if row.get("error"):
            out[cid] = None
            continue
        out[cid] = row["response"]["body"]["choices"][0]["message"]["content"]
    return out


def _kimi_batch_submit(client, model: str, items: list[tuple[str, str, str]]) -> str:
    """Moonshot batch: same wire shape as OpenAI's, two rules of its own.

    Sampling parameters are REJECTED -- Moonshot fixes temperature, top_p, n,
    presence_penalty and frequency_penalty for batch models, so unlike
    _openai_batch_submit this body carries neither temperature nor JUDGE_
    TEMPERATURE. It cannot: including them fails the batch at validation, and a
    failed batch surfaces as every record scoring 0.

    The model is also constrained: kimi-k3 is not batch-capable. The caller
    substitutes a batch model (see KIMI_BATCH_DEFAULT); this asserts it rather
    than letting the batch fail an hour later.
    """
    import io

    if model not in KIMI_BATCH_MODELS:
        raise ValueError(
            f"kimi batch supports {KIMI_BATCH_MODELS}, got {model!r}. "
            f"kimi-k3 is live-only; pass --kimi-batch-model or --mode live."
        )

    lines = []
    for cid, predicted, ground_truth in items:
        lines.append(json.dumps({
            "custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
            "body": {
                "model": model,
                "messages": [
                    {"role": "system", "content": _JUDGE_INSTRUCTIONS},
                    {"role": "user", "content": _user_content(predicted, ground_truth)},
                ],
                # max_tokens is allowed; the sampling knobs are not.
                "max_tokens": JUDGE_MAX_TOKENS,
            },
        }, ensure_ascii=False))
    buf = io.BytesIO(("\n".join(lines) + "\n").encode())
    buf.name = "judge_batch.jsonl"  # files.create() needs a filename on the buffer
    file = client.files.create(file=buf, purpose="batch")
    batch = client.batches.create(
        input_file_id=file.id, endpoint="/v1/chat/completions",
        completion_window=KIMI_COMPLETION_WINDOW,
    )
    return batch.id


def _anthropic_batch_submit(client, model: str, items: list[tuple[str, str, str]]) -> str:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    requests = [
        Request(
            custom_id=cid,
            params=MessageCreateParamsNonStreaming(
                model=model, max_tokens=JUDGE_MAX_TOKENS, temperature=JUDGE_TEMPERATURE,
                system=CLAUDE_SYSTEM_BLOCKS,
                messages=[{"role": "user", "content": _user_content(predicted, ground_truth)}],
            ),
        )
        for cid, predicted, ground_truth in items
    ]
    return client.messages.batches.create(requests=requests).id


def _anthropic_batch_status(client, handle: str) -> tuple[bool, str]:
    batch = client.messages.batches.retrieve(handle)
    c = batch.request_counts
    return (batch.processing_status == "ended",
            f"{batch.processing_status} succeeded={c.succeeded} errored={c.errored} processing={c.processing}")


def _anthropic_batch_results(client, handle: str) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for entry in client.messages.batches.results(handle):
        if entry.result.type == "succeeded":
            out[entry.custom_id] = "".join(
                b.text for b in entry.result.message.content if getattr(b, "text", None)
            )
        else:
            out[entry.custom_id] = None
    return out


_BATCH_ADAPTERS = {
    "openai": (_openai_batch_submit, _openai_batch_status, _openai_batch_results),
    "anthropic": (_anthropic_batch_submit, _anthropic_batch_status, _anthropic_batch_results),
    # Moonshot mirrors OpenAI's batch endpoints exactly, so status and results
    # reuse those readers; only submission differs (no sampling params).
    "kimi": (_kimi_batch_submit, _openai_batch_status, _openai_batch_results),
}


_BATCH_JUDGE_RESULT: dict = {}


def run_judge_batch(
    provider: str, client, model_name: str, items: list[tuple[str, str, str]],
    poll_seconds: int = BATCH_POLL_SECONDS,
) -> dict[str, tuple[int, int, int]]:
    """items: (custom_id, predicted, ground_truth) triples. Submits, polls,
    and parses one provider's whole judge run as a Batch API job (or several
    chunks of one, if items exceeds BATCH_CHUNK_SIZE) -- the control flow is
    identical for both batch-capable providers; only _BATCH_ADAPTERS[provider]'s
    three functions differ. Blocks until every chunk ends, so call this from
    a background thread per provider if more than one provider should run
    concurrently rather than serialize behind each other (see run_all).

    Returns {custom_id: (gt_count, pred_count, matched)}. A request that
    itself errored, or whose custom_id went missing from the results for any
    reason, falls back to (1, 1, 0) -- the same max-retries-exhausted
    fallback judge_diagnosis_score's live path uses, since a batch request
    that failed isn't retried (the batch has already ended by the time
    failures are visible)."""
    if not items:
        return {}
    submit, status, fetch = _BATCH_ADAPTERS[provider]

    scores: dict[str, tuple[int, int, int]] = {}
    for i in range(0, len(items), BATCH_CHUNK_SIZE):
        chunk = items[i:i + BATCH_CHUNK_SIZE]
        handle = submit(client, model_name, chunk)
        print(f"[{provider} batch] submitted {handle} ({len(chunk)} requests)", flush=True)

        ended, line = status(client, handle)
        print(f"[{provider} batch] {handle}: {line}", flush=True)
        while not ended:
            time.sleep(poll_seconds)
            ended, line = status(client, handle)
            print(f"[{provider} batch] {handle}: {line}", flush=True)

        texts = fetch(client, handle)
        for cid, _, _ in chunk:
            text = texts.get(cid)
            scores[cid] = _parse_judge_response(text) if text else (1, 1, 0)
            # Keep the level-aware parse for the batch path too, so batch and
            # live produce the same metric set rather than two different ones.
            if text:
                _BATCH_JUDGE_RESULT[(provider, cid)] = _parse_judge_result(text)
    return scores


# ---------------------------------------------------------------------------
# Langfuse, called directly rather than through a helper module -- this file is
# meant to run standalone. Every entry point degrades to a no-op when the SDK is
# absent or LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY are unset, because telemetry
# being down must never take an eval with it.
# ---------------------------------------------------------------------------

LANGFUSE_USER_ID = "rl-eval"


def _langfuse_client():
    """Cached client, or None. Never raises."""
    if getattr(_langfuse_client, "_cached", "unset") != "unset":
        return _langfuse_client._cached
    client = None
    if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
        # The repo .env spells the host LANGFUSE_BASE_URL; the SDK reads
        # LANGFUSE_HOST, and getting it wrong does not raise -- traces just land
        # in the wrong project, which you notice at the end of a run.
        if not os.environ.get("LANGFUSE_HOST") and os.environ.get("LANGFUSE_BASE_URL"):
            os.environ["LANGFUSE_HOST"] = os.environ["LANGFUSE_BASE_URL"]
        try:
            from langfuse import Langfuse

            client = Langfuse(should_export_span=lambda span: True)
        except Exception as exc:  # noqa: BLE001
            print(f"[langfuse] disabled ({type(exc).__name__}: {exc})")
    _langfuse_client._cached = client
    return client


def judge_session_id(model_name: str, n_records: int) -> str:
    """`<model>-eval-test_n<N>`: one Langfuse session per judged model per run,
    so five judges over the same file are five comparable sessions."""
    return f"{model_name}-eval-test_n{n_records}"


def _trace_judge_call(*, provider: str, model_name: str, session_id: str,
                      predicted: str, ground_truth: str, response: str,
                      latency_ms: float, counts: tuple[int, int, int],
                      error: str | None = None) -> None:
    """One generation observation per judge call: latency, tokens, cost, verdict.

    Token counts are not returned by the shared `_CALL_FN` contract (it hands
    back text), so usage is estimated from characters at ~4 chars/token and
    labelled as such in metadata -- an honest approximation is more useful here
    than a confident wrong number, and Langfuse prices from usage_details.
    """
    lf = _langfuse_client()
    if lf is None:
        return
    try:
        from langfuse import propagate_attributes

        prompt = _JUDGE_INSTRUCTIONS + "\n\n" + _user_content(predicted, ground_truth)
        est_in = max(len(prompt) // 4, 1)
        est_out = max(len(response or "") // 4, 1)
        gt_count, pred_count, matched = counts
        with propagate_attributes(trace_name="diagnosis-judge",
                                  user_id=LANGFUSE_USER_ID, session_id=session_id,
                                  tags=["diagnosis-eval", provider, model_name]):
            with lf.start_as_current_observation(
                as_type="generation", name=f"judge:{provider}",
                model=model_name,
                input={"predicted": predicted, "ground_truth": ground_truth},
                output={"response": response, "gt_count": gt_count,
                        "pred_count": pred_count, "matched": matched},
                metadata={"provider": provider,
                          "latency_ms": f"{latency_ms:.0f}",
                          "usage_is_estimated": "true (chars/4; _CALL_FN returns text only)",
                          "error": error or ""},
                level="ERROR" if error else None,
                status_message=error or None,
            ) as gen:
                gen.update(usage_details={"input": est_in, "output": est_out})
                gen.score(name="latency_ms", value=float(latency_ms),
                          data_type="NUMERIC")
                gen.score(name="matched", value=float(matched), data_type="NUMERIC")
    except Exception as exc:  # noqa: BLE001 -- telemetry must not break the eval
        print(f"[langfuse] trace failed: {type(exc).__name__}: {exc}")


def _first_env(names: tuple[str, ...]) -> str | None:
    """First of `names` that is set and non-empty, else None.

    Lets a provider be configured under either this repo's .env spelling or the
    conventional one, without the caller caring which is present.
    """
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return None


def build_clients(args, providers=None) -> dict:
    """One client per REQUESTED provider, built once and reused across calls.

    Each SDK reads its own API key from the environment (already loaded from
    .env above): OpenAI from OPENAI_API_KEY, Anthropic from ANTHROPIC_API_KEY.
    genai.Client() only auto-detects GOOGLE_API_KEY / GEMINI_API_KEY, not this
    repo's GEMMA_API_KEY, so that one is passed explicitly. Kimi and Baichuan
    are OpenAI-compatible endpoints -- OpenAI clients pointed elsewhere -- and
    their keys are passed explicitly too, because this repo's .env spells them
    `kimi-k3` and `Baichuan_api_key`, which no SDK auto-detects and the first of
    which is not even a legal shell variable name.

    Only what `providers` asks for is constructed. Building all five eagerly
    meant one missing SDK took down every judge: with google-genai absent, an
    `--judges baichuan` run died on `from google import genai` before reaching
    Baichuan at all.
    """
    from openai import OpenAI

    wanted = set(providers) if providers else set(_CALL_FN)
    clients: dict = {}

    if "openai" in wanted:
        clients["openai"] = OpenAI(base_url=args.judge_base_url,
                                   timeout=1800.0, max_retries=2)
    if "anthropic" in wanted:
        import anthropic

        clients["anthropic"] = anthropic.Anthropic()
    if "gemma" in wanted:
        from google import genai

        clients["gemma"] = genai.Client(api_key=os.environ.get("GEMMA_API_KEY"))
    if "gpt5" in wanted:
        # Same key and endpoint as `openai`; only the parameter contract differs.
        clients["gpt5"] = OpenAI(base_url=args.judge_base_url,
                                 timeout=1800.0, max_retries=2)
    if "kimi" in wanted:
        clients["kimi"] = OpenAI(api_key=_first_env(KIMI_KEY_NAMES),
                                 base_url=args.kimi_base_url,
                                 timeout=1800.0, max_retries=2)
    if "baichuan" in wanted:
        clients["baichuan"] = OpenAI(api_key=_first_env(BAICHUAN_KEY_NAMES),
                                     base_url=args.baichuan_base_url,
                                     timeout=1800.0, max_retries=2)
    return clients


# ---------------------------------------------------------------------------
# The one scoring path, shared verbatim by both modes. Which API carried a
# judge's reply -- Batch or live -- must never change the number it scores;
# every mode reduces to _detail_from_judge, and _detail_from_judge reduces to
# score_judge_result. (It did not always: the batch path used to score from a
# counts-only Jaccard with its own key names -- `accuracy_strict` vs the
# scorer's `acc_strict` -- so gpt-4o and Claude got count-Jaccard rewards
# while the live judges got weighted Tversky, on the same records.)
# ---------------------------------------------------------------------------


def _score_from_counts(
    gt_count: int, pred_count: int, matched: int,
    reward_min: float = 0.0, reward_max: float = 1.0,
) -> dict:
    """Counts-only fallback -> the SAME detail dict score_judge_result returns.

    Reached only when a reply carried no parseable JSON but did carry the
    line-format counts, or for the (1, 1, 0) API-failure fallback. Match
    LEVELS are unknown here, so each matched pair scores as `full` and the
    record is marked `scored_from: counts_only`; `jaccard_count` is the one
    metric in the result that is exactly what the reply supported."""
    matched = min(matched, gt_count, pred_count)
    detail = score_judge_result(
        {"gt_count": gt_count, "pred_count": pred_count,
         "matches": [{"level": "full"}] * matched},
        reward_min, reward_max, return_details=True,
    )
    detail["scored_from"] = "counts_only"
    return detail


def _unreachable_detail(reward_min: float = 0.0) -> dict:
    """The detail dict for a record no judgment exists for -- predicted was
    None (nothing to judge), or, in the batch path, a provider's whole
    submission failed. Zeros under the same key schema score_judge_result
    emits (counts included: 0, not the parser's floor of 1), so the summary,
    pairwise_compare, aggregate_case_scores and the CSV exports all read one
    schema no matter how a record was (not) judged."""
    return {
        "reward": reward_min, "t_reward": 0.0,
        "tversky_balanced_0.5_0.5": 0.0, "tversky_fn_heavy_0.3_0.7": 0.0,
        "tversky_fp_heavy_0.7_0.3": 0.0,
        "jaccard_weighted": 0.0, "jaccard_count": 0.0,
        "dice_f1": 0.0, "acc": 0.0, "acc_exact": 0.0, "acc_strict": 0.0, "acc_lenient": 0.0,
        "gt_count": 0, "pred_count": 0, "full_count": 0, "core_count": 0,
        "partial_count": 0, "matched_count": 0,
        "unmatched_gt_count": 0, "unmatched_pred_count": 0,
        "soft_tp": 0.0, "soft_fp": 0.0, "soft_fn": 0.0,
        "full_weight": 1.0, "core_weight": 0.85, "partial_weight": 0.50,
        "scored_from": "unreachable",
    }


def _detail_from_judge(
    parsed: dict | None, counts: tuple[int, int, int] | None,
    reward_min: float = 0.0, reward_max: float = 1.0,
) -> dict:
    """One judge reply -> its detail dict; the single scoring step both modes
    call. `parsed` is _parse_judge_result's level-aware view of the reply,
    `counts` is _parse_judge_response's (gt, pred, matched) view of the same
    text. Preference order:

      1. score_judge_result on `parsed` -- full/core/partial weighting;
      2. `counts` scored as level-unknown full matches (_score_from_counts);
      3. the judge-unreachable zeros.

    The guard around 1. exists because score_judge_result raises on a judge
    that reports more matched pairs than conditions; the clamped counts view
    of the same reply still scores."""
    if parsed is not None:
        try:
            detail = score_judge_result(parsed, reward_min, reward_max,
                                        return_details=True)
            detail["scored_from"] = "matches"
            return detail
        except (ValueError, TypeError, KeyError, AttributeError):
            pass
    if counts is None:
        return _unreachable_detail(reward_min)
    return _score_from_counts(*counts, reward_min=reward_min,
                              reward_max=reward_max)


def compute_diagnosis_reward(
    predicted: str | None,
    ground_truth: str,
    provider: str,
    client,
    model_name: str,
    reward_min: float = 0.0,
    reward_max: float = 1.0,
    return_details: bool = False,
    session_id: str | None = None,
) -> float | dict:
    """Live mode: run one judge's synchronous LLM-as-a-judge call and score
    it via the shared _detail_from_judge. Same shape as medexagent's
    compute_diagnosis_reward, generalized to dispatch to whichever provider
    this judge is via judge_diagnosis_score."""
    if predicted is None:
        detail = _unreachable_detail(reward_min)
        return detail if return_details else reward_min

    gt_count, pred_count, matched = judge_diagnosis_score(
        predicted, ground_truth, provider, client, model_name,
        session_id=session_id,
    )
    result = _LAST_JUDGE_RESULT.pop(
        (provider, model_name, predicted, ground_truth), None)
    detail = _detail_from_judge(result, (gt_count, pred_count, matched),
                                reward_min, reward_max)
    return detail if return_details else detail["reward"]


def score_detail(
    predicted: str | None, counts: tuple[int, int, int] | None,
    parsed: dict | None = None,
    reward_min: float = 0.0, reward_max: float = 1.0,
) -> dict:
    """Batch mode's wrapper around the same _detail_from_judge the live path
    uses -- run_all_batches hands it the parsed level-aware reply alongside
    the counts. Both views absent means the record was never submitted
    (predicted None, the same short-circuit the live path takes) or its
    custom_id went missing from that provider's batch results; both score as
    judge-unreachable."""
    if predicted is None or (counts is None and parsed is None):
        return _unreachable_detail(reward_min)
    return _detail_from_judge(parsed, counts, reward_min, reward_max)


_embed_model = None


def _get_embed_model():
    """Lazy-load the MedEmbed sentence-transformer (singleton)."""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer("abhinand/MedEmbed-base-v0.1")
    return _embed_model


def compute_diagnosis_embed_scores_batch(
    pairs: list[tuple[str | None, str]],
    batch_size: int = 64,
) -> list[float]:
    """Vectorised version of compute_diagnosis_embed_score for a list of pairs.
    Judge-independent (predicted/gold text only), so this runs once, not
    once per judge."""
    if not pairs:
        return []
    from sentence_transformers.util import cos_sim
    model = _get_embed_model()

    nonempty_idx, texts = [], []
    for i, (p, g) in enumerate(pairs):
        if p is None or not str(p).strip():
            continue
        nonempty_idx.append(i)
        texts.append(str(p))
        texts.append(str(g))

    out = [0.0] * len(pairs)
    if not texts:
        return out
    embs = model.encode(
        texts, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False,
    )
    for k, idx in enumerate(nonempty_idx):
        sim = float(cos_sim(embs[2 * k], embs[2 * k + 1]).item())
        out[idx] = max(0.0, sim)
    return out


# ---------------------------------------------------------------------------
# Pairwise judge comparison
# ---------------------------------------------------------------------------


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    denom = (vx * vy) ** 0.5
    return cov / denom if denom > 0 else 0.0


def _cohens_kappa(xs: list[float], ys: list[float]) -> float:
    """xs, ys: parallel 0/1 sequences from two judges. Chance-corrected
    agreement -- 0 means no better than the agreement expected from each
    judge's own marginal rate, 1 means perfect agreement."""
    n = len(xs)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(xs, ys) if x == y) / n
    p_x1, p_y1 = sum(xs) / n, sum(ys) / n
    pe = p_x1 * p_y1 + (1 - p_x1) * (1 - p_y1)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def pairwise_compare(results: list[dict], judge_keys: list[str]) -> dict:
    """dict["judge_a__vs__judge_b"] -> agreement metrics, one entry per pair
    of the (usually three) judges. Computed on the exact same
    predicted/ground_truth text every judge scored, so any disagreement is
    attributable to the judges' own behavior, not to different inputs."""
    comparisons = {}
    for a, b in combinations(judge_keys, 2):
        rewards_a = [r[a]["reward"] for r in results]
        rewards_b = [r[b]["reward"] for r in results]
        exact_a = [r[a].get("acc_exact", 0.0) for r in results]
        exact_b = [r[b].get("acc_exact", 0.0) for r in results]
        strict_a = [r[a]["acc_strict"] for r in results]
        strict_b = [r[b]["acc_strict"] for r in results]
        lenient_a = [r[a]["acc_lenient"] for r in results]
        lenient_b = [r[b]["acc_lenient"] for r in results]
        n = len(results) or 1
        comparisons[f"{a}__vs__{b}"] = {
            "n": len(results),
            "reward_pearson_r": round(_pearson(rewards_a, rewards_b), 4),
            "reward_mean_abs_diff": round(
                sum(abs(x - y) for x, y in zip(rewards_a, rewards_b)) / n, 4
            ),
            "accuracy_exact_agreement": round(
                sum(1 for x, y in zip(exact_a, exact_b) if x == y) / n, 4
            ),
            "accuracy_exact_kappa": round(_cohens_kappa(exact_a, exact_b), 4),
            "accuracy_strict_agreement": round(
                sum(1 for x, y in zip(strict_a, strict_b) if x == y) / n, 4
            ),
            "accuracy_strict_kappa": round(_cohens_kappa(strict_a, strict_b), 4),
            "accuracy_lenient_agreement": round(
                sum(1 for x, y in zip(lenient_a, lenient_b) if x == y) / n, 4
            ),
            "accuracy_lenient_kappa": round(_cohens_kappa(lenient_a, lenient_b), 4),
        }
    return comparisons


# ---------------------------------------------------------------------------
# Adapter: our gen.json / jsonl records, or a parquet source, -> the pipeline
# above
# ---------------------------------------------------------------------------


def _load_parquet(path: Path) -> list[dict]:
    """One parquet file. pyarrow is only imported here, so a plain jsonl/json
    run never needs it installed."""
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _load_parquet_dir(path: Path) -> list[dict]:
    """A directory of parquet part files -- e.g. a rarearena_vl run dir,
    which holds runs/<run_id>/generations/part-*.parquet (schema.py). Reads
    generations/*.parquet if that subdirectory exists, else every *.parquet
    directly under path, and concatenates every part (a resumed/crashed run
    can have more than one)."""
    gen_dir = path / "generations"
    parts = sorted((gen_dir if gen_dir.is_dir() else path).glob("*.parquet"))
    if not parts:
        raise SystemExit(f"no .parquet files found under {path}")
    records: list[dict] = []
    for part in parts:
        records.extend(_load_parquet(part))
    return records


def load_records(path: Path) -> list[dict]:
    """.jsonl / .json (a list) / a single .parquet file / a directory of
    parquet part files -- see pick_field for how differently-named
    prediction/gold columns across these sources (e.g. rarearena_vl's
    answer/gold_diagnosis vs osce's own prediction/gold) are reconciled
    without a separate conversion step."""
    if path.is_dir():
        return _load_parquet_dir(path)
    if path.suffix == ".parquet":
        return _load_parquet(path)
    text = path.read_text()
    if text.lstrip().startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def pick_field(rec: dict, names: list[str]) -> str:
    """First of `names` this record fills. Empty string when none of them do.

    gen.json calls the fields pred/gold_dx, gen.jsonl calls the same two
    prediction/gold, and pred_short (the <diagnosis_short> tag) is empty on
    runs whose prompt predates that tag. A list rather than one name lets one
    invocation read either file and fall through an unfilled field.
    """
    for name in names:
        v = rec.get(name)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def prepare_records(
    records: list[dict], pred_fields: list[str], gold_fields: list[str], strict_extract: bool,
) -> list[dict]:
    """Extraction only -- no judge calls. Needed up front regardless of
    --mode: batch mode needs every record's predicted/gold before it can
    build the batch, and live mode needs it before dispatching to the
    thread pool."""
    out = []
    for rec in records:
        raw_pred = pick_field(rec, pred_fields)
        gold = pick_field(rec, gold_fields)
        predicted = extract_diagnosis(raw_pred)
        if predicted is None and not strict_extract and raw_pred:
            predicted = raw_pred
        out.append({
            "idx": rec.get("idx"),
            "case_id": rec.get("case_id"),
            "predicted_diagnosis": predicted,
            "ground_truth_diagnosis": gold,
            "diagnosis_found": 1.0 if predicted is not None else 0.0,
        })
    return out


def run_all_batches(
    prelim: list[dict], judge_specs: list[tuple[str, str]], clients: dict, poll_seconds: int,
) -> tuple[list[dict[str, dict]], dict[str, str]]:
    """One run_judge_batch() per provider in judge_specs, each in its own
    background thread so they run concurrently instead of serializing
    behind whichever is slowest. Callers only ever pass batch-capable
    providers here (see run_all) -- this function itself doesn't filter.

    Returns (scores, provider_errors), where scores[i] is {model_name:
    detail, ...} covering only the judges in judge_specs -- record fields
    like case_id aren't this function's concern; run_all merges these onto
    the full per-record result. A provider whose batch submission itself
    raises (seen in practice: a model that doesn't support the provider's
    batchGenerateContent-equivalent endpoint at all, a 4xx before any
    request-level result exists) does not take the other provider(s) down
    with it -- its half of every record's scores falls back to
    score_detail's judge-unreachable case (reward 0, not "the judge
    reviewed this and found no match"), and provider_errors carries the
    reason so the caller can flag it instead of that 0 silently looking like
    a real judgment."""
    items = [
        (str(i), r["predicted_diagnosis"], r["ground_truth_diagnosis"])
        for i, r in enumerate(prelim) if r["predicted_diagnosis"] is not None
    ]
    print(f"batch: {len(items)}/{len(prelim)} records need a judge call", flush=True)

    provider_scores: dict[str, dict[str, tuple[int, int, int]]] = {}
    provider_errors: dict[str, str] = {}

    def _worker(provider: str, model_name: str):
        try:
            provider_scores[provider] = run_judge_batch(
                provider, clients[provider], model_name, items, poll_seconds=poll_seconds,
            )
        except Exception as e:
            print(f"[{provider} batch] FAILED, no scores collected for this provider: {e}", flush=True)
            provider_scores[provider] = {}
            provider_errors[provider] = str(e)

    threads = [threading.Thread(target=_worker, args=(p, m), daemon=True) for p, m in judge_specs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    scores = []
    for i, r in enumerate(prelim):
        row = {}
        for provider, model_name in judge_specs:
            counts = provider_scores[provider].get(str(i))
            # The level-aware parse run_judge_batch kept for this reply --
            # scoring from it (not from the counts) is what makes a batched
            # judge produce the exact same numbers it would have live.
            parsed = _BATCH_JUDGE_RESULT.pop((provider, str(i)), None)
            row[model_name] = score_detail(r["predicted_diagnosis"], counts, parsed)
        scores.append(row)
    return scores, provider_errors


def run_all_live(
    prelim: list[dict], judge_specs: list[tuple[str, str]], clients: dict, workers: int,
) -> list[dict[str, dict]]:
    """One synchronous call per record per judge in judge_specs, all of a
    record's judges run one after another inside run_one, but different
    records run concurrently across the thread pool. Returns scores[i] =
    {model_name: detail, ...}, same shape as run_all_batches -- see its
    docstring for why record fields aren't part of this return value."""
    done = 0

    def run_one(i: int) -> dict:
        nonlocal done
        r = prelim[i]
        row = {}
        for provider, model_name in judge_specs:
            row[model_name] = compute_diagnosis_reward(
                r["predicted_diagnosis"], r["ground_truth_diagnosis"], provider,
                clients[provider], model_name, return_details=True,
                session_id=judge_session_id(model_name, len(prelim)),
            )
        done += 1
        if done == 1 or done % 10 == 0 or done == len(prelim):
            print(f"judge {done}/{len(prelim)}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, range(len(prelim))))


def run_all(
    prelim: list[dict], judge_specs: list[tuple[str, str]], clients: dict,
    mode: str, workers: int, poll_seconds: int,
) -> tuple[list[dict], dict[str, str]]:
    """Splits judge_specs into a batch-capable group and a live-only group,
    runs both concurrently (one thread each), and merges their per-judge
    scores onto one full result list per record -- the only place in this
    file that builds the complete per-record dict (prelim's fields plus
    every judge's detail), so run_all_batches/run_all_live only need to
    hand back scores, not reconstruct records around them.

    mode == "live" forces everyone live (the batch group is empty). mode ==
    "batch" (default) batches every provider in BATCH_CAPABLE and leaves the
    rest -- currently just gemma, which has no batch endpoint at all -- on
    the live path regardless, so a full three-judge run never blocks on a
    batch job that can't exist."""
    batch_specs = [(p, m) for p, m in judge_specs if p in BATCH_CAPABLE] if mode == "batch" else []
    live_specs = [spec for spec in judge_specs if spec not in batch_specs]

    results = [dict(r) for r in prelim]
    provider_errors: dict[str, str] = {}
    threads = []

    if batch_specs:
        def _run_batch_group():
            batch_scores, errs = run_all_batches(prelim, batch_specs, clients, poll_seconds)
            for row, batch_row in zip(results, batch_scores):
                row.update(batch_row)

            # A provider whose batch job never produced scores is re-run LIVE
            # rather than left as reward 0. Batch access is provisioned
            # separately from model access -- Moonshot returns 403 权限错误 on
            # submission for an account whose live kimi-k3 calls work fine --
            # and "the judge could not be reached" is not a judgment. Slower and
            # dearer than batch, but it produces real scores.
            failed = [(p, m) for p, m in batch_specs if p in errs]
            if failed:
                for p, m in failed:
                    print(f"[{p} batch] unavailable ({errs[p][:90]}); "
                          f"falling back to live calls", flush=True)
                fallback_scores = run_all_live(prelim, failed, clients, workers)
                for row, live_row in zip(results, fallback_scores):
                    row.update(live_row)
                # Recovered, so it is not an error the caller should flag.
                errs = {p: e for p, e in errs.items()
                        if p not in {fp for fp, _ in failed}}
            provider_errors.update(errs)
        threads.append(threading.Thread(target=_run_batch_group, daemon=True))

    if live_specs:
        def _run_live_group():
            live_scores = run_all_live(prelim, live_specs, clients, workers)
            for row, live_row in zip(results, live_scores):
                row.update(live_row)
        threads.append(threading.Thread(target=_run_live_group, daemon=True))

    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return results, provider_errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", type=Path,
                    help="gen.json (list), .jsonl, a single .parquet file, or a "
                         "directory of parquet part files (e.g. a rarearena_vl run dir)")
    ap.add_argument("--out", type=Path, default=None,
                    help="results file (default: <input dir>/eval_<input stem>[_n<limit>].json)")
    ap.add_argument("--pred-field", default="pred,prediction,answer",
                    help="comma-separated; first field the record fills wins "
                         "(e.g. pred_short,pred to prefer the <diagnosis_short> tag). "
                         "`answer` covers rarearena_vl's generations parquet with no "
                         "extra flag needed")
    ap.add_argument("--gold-field",
                    default="orpha_name,Orpha_name,gold_dx,gold,gold_diagnosis",
                    help="comma-separated; first field the record fills wins. "
                         "`orpha_name` leads because Orphanet's canonical rare-"
                         "disease name is a cleaner grading target than the free-"
                         "text `diagnosis`, which varies in wording, casing and "
                         "abbreviation across records. Both capitalisations are "
                         "listed: the RareArena parquets spell it `Orpha_name`, "
                         "rarearena_vl's generations spell it `orpha_name`. Pass "
                         "--gold-field gold_diagnosis to score against the free-"
                         "text diagnosis instead")
    ap.add_argument("--openai-model", default="gpt-4o")
    ap.add_argument("--anthropic-model", default="claude-sonnet-4-6")
    ap.add_argument("--gemma-model", default="gemma-4-31b-it")
    ap.add_argument("--gpt5-model", default="gpt-5",
                    help="OpenAI reasoning judge, separate from --openai-model "
                         "so gpt-4o and gpt-5 can both sit on the board")
    ap.add_argument("--kimi-model", default="kimi-k3",
                    help="kimi judge model, used in every mode. kimi-k3 has no "
                         "batch endpoint, so kimi always judges live; it is "
                         "never silently swapped for a batchable k2.x")
    ap.add_argument("--kimi-reasoning-effort", default=KIMI_REASONING_EFFORT,
                    choices=["low", "high", "max"],
                    help="K3 always thinks; this dials how hard. Raising it also "
                         "needs a bigger --kimi-max-completion-tokens or the "
                         "answer is truncated to empty")
    ap.add_argument("--kimi-max-completion-tokens", type=int,
                    default=KIMI_MAX_COMPLETION_TOKENS,
                    help="must exceed the reasoning, or content comes back empty")
    ap.add_argument("--baichuan-model", default="Baichuan-M3")
    ap.add_argument("--kimi-base-url", default=KIMI_BASE_URL)
    ap.add_argument("--baichuan-base-url", default=BAICHUAN_BASE_URL)
    ap.add_argument("--judges", default="openai,anthropic,gemma,kimi,baichuan,gpt5",
                    help="comma-separated subset of the registered judges to "
                         "run. Handy when one provider's account is out of "
                         "credit and you do not want the whole run to inherit "
                         "its failures")
    ap.add_argument("--judge-base-url", default="https://api.openai.com/v1",
                    help="base URL for the OpenAI judge only -- Anthropic and Gemma "
                         "always use their own SDKs' default endpoints")
    ap.add_argument("--mode", choices=["batch", "live"], default="batch",
                    help="batch (default): OpenAI and Anthropic each become one Batch "
                         "API job -- cheaper, but a job can take anywhere from under a "
                         "minute to hours. Gemma has no batch endpoint (confirmed) and "
                         "always runs live regardless of this flag. live: every judge, "
                         "including Gemma, makes one synchronous call per record on a "
                         "thread pool -- fast turnaround, best for a quick --limit "
                         "smoke test.")
    ap.add_argument("--workers", type=int, default=8,
                    help="thread pool size for whichever judges run live this call "
                         "(always gemma; also openai/anthropic under --mode live)")
    ap.add_argument("--poll-seconds", type=int, default=BATCH_POLL_SECONDS,
                    help="--mode batch only: how often to poll each provider's job")
    ap.add_argument("--limit", type=int, default=None, help="only eval first N records")
    ap.add_argument("--strict-extract", action="store_true",
                    help="medexagent-exact: pred without [DIAGNOSIS: ...] tag scores 0")
    ap.add_argument("--embed", action="store_true",
                    help="also score MedEmbed cosine (needs sentence-transformers; "
                         "downloads abhinand/MedEmbed-base-v0.1 on first run)")
    args = ap.parse_args()

    pred_fields = [f.strip() for f in args.pred_field.split(",") if f.strip()]
    gold_fields = [f.strip() for f in args.gold_field.split(",") if f.strip()]
    all_specs = [
        ("openai", args.openai_model),
        ("anthropic", args.anthropic_model),
        ("gemma", args.gemma_model),
        ("kimi", args.kimi_model),
        ("baichuan", args.baichuan_model),
        ("gpt5", args.gpt5_model),
    ]
    # Module-level knobs the per-call functions read, overridable from the CLI.
    globals()["KIMI_REASONING_EFFORT"] = args.kimi_reasoning_effort
    globals()["KIMI_MAX_COMPLETION_TOKENS"] = args.kimi_max_completion_tokens

    wanted = [j.strip() for j in args.judges.split(",") if j.strip()]
    unknown = [j for j in wanted if j not in _CALL_FN]
    if unknown:
        raise SystemExit(f"unknown judge(s): {unknown}. known: {sorted(_CALL_FN)}")
    judge_specs = [(p, m) for p, m in all_specs if p in wanted]

    # No model substitution: whatever --kimi-model names is what judges, in
    # every mode. kimi-k3 has no batch endpoint, so kimi runs live (it is absent
    # from BATCH_CAPABLE) rather than being quietly downgraded to a batchable
    # k2.x. A judge silently swapped for a different model is a worse outcome
    # than a slower, dearer run.
    if args.mode == "batch" and any(p == "kimi" for p, _ in judge_specs):
        print(f"[kimi] {args.kimi_model} has no batch endpoint -- judging live "
              f"(~40% dearer than batch, and rate-limited)")

    records = load_records(args.input)
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} records, mode={args.mode}, judges=" +
          ", ".join(f"{p}:{m}" for p, m in judge_specs))

    # Which field actually supplied each side, so a run scored off an unexpected
    # field is visible in the log rather than only in the score.
    for label, names in (("pred", pred_fields), ("gold", gold_fields)):
        used = Counter(
            next((n for n in names if str(r.get(n) or "").strip()), "<none>")
            for r in records
        )
        print(f"{label} field: " + ", ".join(f"{k}={v}" for k, v in used.most_common()))

    clients = build_clients(args, [p for p, _ in judge_specs])
    prelim = prepare_records(records, pred_fields, gold_fields, args.strict_extract)

    # One session per judged MODEL (see judge_session_id), so the per-call
    # generations group by the model that produced them. This run-level span
    # carries the whole eval and is filed under the first judge's session.
    sessions = {m: judge_session_id(m, len(records)) for _, m in judge_specs}
    session = next(iter(sessions.values()), f"eval-test_n{len(records)}")
    trace_name = f"diagnosis-eval-{args.input.stem}"

    lf = _langfuse_client()
    if lf is None:
        print("[langfuse] no keys -> tracing disabled")
    else:
        print("langfuse sessions:", ", ".join(sessions.values()))

    from contextlib import nullcontext

    if lf is None:
        _outer, _root_cm = nullcontext(), nullcontext()
    else:
        from langfuse import propagate_attributes

        _outer = propagate_attributes(trace_name=trace_name,
                                      user_id=LANGFUSE_USER_ID, session_id=session)
        _root_cm = None                       # opened inside the `with` below

    with _outer:
        with (nullcontext() if lf is None else lf.start_as_current_observation(
            as_type="span", name="diagnosis-eval",
            input={"input_file": str(args.input), "n_records": len(records), "mode": args.mode},
            metadata={"judges": {p: m for p, m in judge_specs},
                      "sessions": sessions},
        )) as root:
            results, provider_errors = run_all(
                prelim, judge_specs, clients, mode=args.mode,
                workers=args.workers, poll_seconds=args.poll_seconds,
            )

            n = len(results) or 1
            found_rate = sum(r["diagnosis_found"] for r in results) / n

            judges_summary = {}
            for provider, model_name in judge_specs:
                judges_summary[model_name] = {
                    "provider": provider,
                    # `reward` is the scaled t_reward for every judge in every
                    # mode now that batch and live share one scorer.
                    "diagnosis_reward": sum(r[model_name]["reward"] for r in results) / n,
                    "t_reward": sum(r[model_name]["t_reward"] for r in results) / n,
                    "jaccard_count": sum(r[model_name]["jaccard_count"] for r in results) / n,
                    "jaccard_weighted": sum(r[model_name]["jaccard_weighted"] for r in results) / n,
                    "diagnosis_accuracy_exact": sum(r[model_name].get("acc_exact", 0.0) for r in results) / n,
                    "diagnosis_accuracy_strict": sum(r[model_name]["acc_strict"] for r in results) / n,
                    "diagnosis_accuracy_lenient": sum(r[model_name]["acc_lenient"] for r in results) / n,
                }
                if provider in provider_errors:
                    # A total submission failure, not a real judgment -- the
                    # reward/accuracy above are all 0 for this judge only
                    # because score_detail's judge-unreachable fallback
                    # applied to every record, not because the judge
                    # reviewed anything. Surfaced separately so it isn't
                    # mistaken for "this judge disagreed with every
                    # prediction."
                    judges_summary[model_name]["error"] = provider_errors[provider]

                # One Langfuse generation per judge with its aggregate
                # outcome, not one per record: a full run can be thousands
                # of records, and the batch path's calls happen server-side
                # with no per-request round-trip to hook a per-record trace
                # onto anyway.
                if root is not None:
                    child = root.start_observation(
                        as_type="generation", name=f"judge-{model_name}",
                        model=model_name, input={"n_records": n},
                        metadata={"provider": provider,
                                  "session": sessions.get(model_name),
                                  "ran_batched": provider in BATCH_CAPABLE
                                  and args.mode == "batch"},
                    )
                    child.update(output=judges_summary[model_name])
                    child.end()

            if args.embed:
                print("embedding (MedEmbed-base-v0.1)...", flush=True)
                scores = compute_diagnosis_embed_scores_batch(
                    [(r["predicted_diagnosis"], r["ground_truth_diagnosis"]) for r in results]
                )
                for r, s in zip(results, scores):
                    r["diagnosis_embed_score"] = s

            pairwise = pairwise_compare(results, [m for _, m in judge_specs])

            summary = {
                "n": len(results),
                "mode": args.mode,
                "strict_extract": args.strict_extract,
                "diagnosis_found_rate": found_rate,
                "judges": judges_summary,
                "pairwise": pairwise,
            }
            if args.embed:
                summary["diagnosis_embed_score"] = sum(scores) / n

            if root is not None:
                root.update(output=summary)

    # Short-lived CLI process: nothing else guarantees buffered events go out
    # before exit.
    if lf is not None:
        lf.flush()

    print(f"diagnosis_found_rate: {found_rate:.3f}  (a prediction existed at all)")
    for model_name, s in judges_summary.items():
        if "error" in s:
            print(f"[{model_name}] SUBMISSION FAILED -- scores below are the "
                  f"judge-unreachable fallback, not real judgments: {s['error']}")
        print(f"[{model_name}] t_reward={s['t_reward']:.3f} "
              f"jaccard_count={s['jaccard_count']:.3f} "
              f"jaccard_weighted={s['jaccard_weighted']:.3f} "
              f"acc_exact={s['diagnosis_accuracy_exact']:.3f} "
              f"acc_strict={s['diagnosis_accuracy_strict']:.3f} "
              f"acc_lenient={s['diagnosis_accuracy_lenient']:.3f}")
    if args.embed:
        print(f"diagnosis_embed_score: {summary['diagnosis_embed_score']:.3f}  (MedEmbed cosine)")
    for pair_key, c in pairwise.items():
        print(f"[{pair_key}] reward_pearson_r={c['reward_pearson_r']:.3f} "
              f"strict_agreement={c['accuracy_strict_agreement']:.3f} (kappa={c['accuracy_strict_kappa']:.3f}) "
              f"lenient_agreement={c['accuracy_lenient_agreement']:.3f} (kappa={c['accuracy_lenient_kappa']:.3f})")

    # Mirrors the input's own name (preds_... -> eval_preds_...), with an
    # _n{limit} suffix when --limit is set, so a run over a subset is never
    # confused for (or silently overwrites) a full run's output.
    suffix = f"_n{args.limit}" if args.limit else ""
    default_out = args.input.parent / f"eval_{args.input.stem}{suffix}.json"
    out = args.out or default_out
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
