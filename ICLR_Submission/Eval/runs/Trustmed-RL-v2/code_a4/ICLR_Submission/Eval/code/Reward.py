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


def compute_diagnosis_reward(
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

    jaccard_reward = safe_divide(
        soft_tp,
        soft_tp + soft_fp + soft_fn,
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

        # Other metrics
        "jaccard_reward": jaccard_reward,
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

    def mean_metric(name: str) -> float:
        """Average a metric across all judges."""
        values = [
            float(result[name])
            for result in judge_scores
        ]
        return sum(values) / J

    def majority_metric(name: str) -> int:
        """Aggregate a binary metric using majority vote."""
        values = [
            int(result[name])
            for result in judge_scores
        ]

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
    jaccard_reward = mean_metric(
        "jaccard_reward"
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
        "jaccard_reward": jaccard_reward,
        "dice_f1": dice_f1,
        "graded_acc": graded_acc,
        "acc": acc,
        "acc_exact": acc_exact,
        "acc_strict": acc_strict,
        "acc_lenient": acc_lenient,

        # Per-judge values for auditing
        "per_judge": {
            "t_reward": [
                s["t_reward"] for s in judge_scores
            ],
            "tversky_balanced_0.5_0.5": [
                s["tversky_balanced_0.5_0.5"]
                for s in judge_scores
            ],
            "tversky_fn_heavy_0.3_0.7": [
                s["tversky_fn_heavy_0.3_0.7"]
                for s in judge_scores
            ],
            "tversky_fp_heavy_0.7_0.3": [
                s["tversky_fp_heavy_0.7_0.3"]
                for s in judge_scores
            ],
            "jaccard_reward": [
                s["jaccard_reward"]
                for s in judge_scores
            ],
            "dice_f1": [
                s["dice_f1"]
                for s in judge_scores
            ],
            "graded_acc": [
                s["graded_acc"]
                for s in judge_scores
            ],
            "acc": [
                s["acc"]
                for s in judge_scores
            ],
            "acc_exact": [
                s["acc_exact"]
                for s in judge_scores
            ],
            "acc_strict": [
                s["acc_strict"]
                for s in judge_scores
            ],
            "acc_lenient": [
                s["acc_lenient"]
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