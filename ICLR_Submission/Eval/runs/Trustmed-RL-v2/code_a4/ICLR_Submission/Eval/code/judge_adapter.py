"""The diagnosis judge behind `score_records.py --mode judge`.

    python -u score_records.py --records results/rl_v3/trajectories.jsonl \
        --profiles <profiles.jsonl> --mode judge --judge-module judge_adapter

A bridge, not a reimplementation. The rubric (`_JUDGE_INSTRUCTIONS`) and the
Tversky arithmetic (`compute_diagnosis_reward`, alpha=0.3 / beta=0.7 over
FULL=1.0 / CORE=0.85 / PARTIAL=0.5) both live in `code\\eval\\Reward.py` and are
imported from there unmodified — this file must never fork them, because the
number it produces has to be the same number the offline eval reports.

Three samples, not one. A single judge call on a borderline diagnosis is a coin
flip, and RL turns judge variance into policy variance; averaging three
t_rewards keeps the terminal scalar in [0,1] while cutting the per-episode
noise. Samples that never parse are dropped rather than scored 0.0 — a judge
that failed to answer is missing evidence, not evidence of a wrong diagnosis —
and `samples` reports how many actually landed.

ONTOLOGY. Every FULL/CORE pair the judge claimed (from the first parsed sample)
is looked up in MedGen/MONDO/ORDO via `ontology_check.check_pair` and its
verdict is RECORDED. Nothing is downgraded automatically: the judge stays
authoritative for now, and the ontology column exists so a human can audit
whether it should stay that way. The lookups hit NCBI/OLS over the network, so
every one is wrapped — an unreachable ontology records "unavailable" and never
takes the episode's reward down with it.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from statistics import fmean
from typing import Callable

# appended, not prepended: code\eval is a sibling project with its own module
# namespace, and a name it happens to share with one of ours must not shadow
# ours just because this adapter was imported
EVAL_DIR = Path(os.environ.get("TRUSTMED_EVAL_DIR", r"D:\TrustMed-RL\code\eval"))
if str(EVAL_DIR) not in sys.path:
    sys.path.append(str(EVAL_DIR))

from Reward import _JUDGE_INSTRUCTIONS, compute_diagnosis_reward  # noqa: E402

# NOT the online reward judge. This is the offline three-sample bridge behind
# `score_records.py --mode judge`; the RL reward and the val runs use
# live_panel.LivePanel, whose judge is DEFAULT_JUDGES / the JUDGES launcher knob
# (gpt-4.1-mini). Two knobs, two defaults, on purpose -- setting JUDGE_MODEL does
# NOT change what training is paid (2026-09-12).
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-5-mini")
JUDGE_SAMPLES = 3
JUDGE_TEMPERATURE = 1.0        # gpt-5* accepts only its default; sent for the
JUDGE_MAX_TOKENS = 4096        # record, so a model swap keeps the same panel
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


def _client():
    """Built per call, not at import: score_records imports this module to read
    score/score_full, and a missing OPENAI_API_KEY must not break that import."""
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("judge_adapter needs OPENAI_API_KEY in the "
                           "environment to reach the gpt-5-mini judge")
    return OpenAI(api_key=key, timeout=600.0, max_retries=3)


def _default_sample(prompt: str) -> str:
    rsp = _client().chat.completions.create(
        model=JUDGE_MODEL, temperature=JUDGE_TEMPERATURE,
        max_completion_tokens=JUDGE_MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}])
    return rsp.choices[0].message.content or ""


# Rubric v2 (2026-09-07, eval side). The strict-entity addendum the RL reward has
# used since 2026-09-02 (GRPO/core/judge_adapter.py::RL_RUBRIC_ADDENDUM, v1.1);
# this copy must stay BYTE-IDENTICAL to it — tests/test_judge_adapter_rubric.py
# compares the two whenever the core file is reachable. v1 = the frozen rubric
# alone (every published number so far); v2 = v1 + this addendum, composed in
# exactly the order the reward path composes it. Validation (2026-09-03,
# GRPO/docs/reports/rubric_v2_test/): gpt-5-mini under v2 is the best single
# judge against physician consensus and is the primary test-set judge.
RUBRIC_V2_ADDENDUM = """

### 4. Strict entity rule (RL addendum v1.1, 2026-09-02)

Include a pair in "matches" only when the prediction and the ground truth name
the SAME disease entity. Two DIFFERENT diseases of the same organ, system, or
histologic category are NOT a match at any level -- leave such a pair out of
"matches" entirely.

Still the same entity -- match it normally under the rubric above:
* synonyms and abbreviations (pancreatic neuroendocrine tumor = neuroendocrine
  neoplasm of the pancreas), spelling variants
* a site, form, or qualifier variant of one disease (ocular tuberculosis vs
  tuberculosis = core; ectopic thyroid vs congenital thyroid malformation = core)
* a specific disease against a generic ground-truth category it belongs to by
  disease classification, not merely by location (primary cardiac angiosarcoma
  vs rare cardiac tumor = core)

Different entities -- never a match, at any level:
* glioma, astrocytoma, medulloblastoma, or ependymoma vs meningioma
* leukemias of a different lineage or tempo: AML vs ALL, AML vs CML, AML vs CMML
* gastrointestinal stromal tumor (GIST) vs leiomyosarcoma, or vs a
  neuroendocrine tumor
* Best vitelliform macular dystrophy vs Stargardt disease
* cholangiocarcinoma vs biliary cystadenocarcinoma
* Kaposi sarcoma vs Castleman disease

Sharing anatomy, imaging appearance, or a differential-diagnosis list does not
make two different diseases a match.
"""

RUBRICS = ("v1", "v2")


def rubric_template(rubric: str = "v1") -> str:
    """The unfilled judge prompt for a rubric version (the {ground_truth} /
    {predicted} slots still open)."""
    if rubric == "v1":
        return _JUDGE_INSTRUCTIONS
    if rubric == "v2":
        return _JUDGE_INSTRUCTIONS + RUBRIC_V2_ADDENDUM
    raise ValueError(f"unknown rubric {rubric!r}; known: {RUBRICS}")


def rubric_sha(rubric: str = "v1") -> str:
    """sha256 (16 hex) of the composed, unfilled template — the provenance
    stamp a judged verdict carries so a v1 and a v2 verdict can never be
    mistaken for each other after the fact."""
    import hashlib
    return hashlib.sha256(rubric_template(rubric).encode("utf-8")).hexdigest()[:16]


def judge_prompt(gt: str, pred: str, rubric: str = "v1") -> str:
    """The rubric with its two slots filled.

    `_JUDGE_INSTRUCTIONS.format(...)` cannot be called directly: the rubric
    embeds literal JSON examples, and str.format raises on their braces long
    before it reaches the real placeholders. So every brace is escaped, the two
    placeholders are un-escaped, and THEN it is formatted — same result as the
    naive call, and it keeps working however the examples are edited upstream.
    Substituted text is never re-scanned, so a diagnosis containing braces is
    safe too. `rubric` selects the template (RUBRICS); the default keeps every
    existing caller on the frozen v1 bytes."""
    t = rubric_template(rubric).replace("{", "{{").replace("}", "}}")
    t = t.replace("{{ground_truth}}", "{ground_truth}") \
         .replace("{{predicted}}", "{predicted}")
    return t.format(ground_truth=gt, predicted=pred)


def extract_json(text: str) -> dict:
    """The judge is told to return only JSON and mostly does; a fence or a
    sentence of preamble is not worth a retry, so both are stripped before the
    outermost object is parsed. Raises ValueError when nothing parses."""
    t = _FENCE.sub("", (text or "").strip())
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
    obj = json.loads(t[i:j + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"judge returned {type(obj).__name__}, not an object")
    return obj


def _one_sample(prompt: str, sample: Callable[[str], str]) -> dict | None:
    """One judge verdict, with ONE retry: a truncated or chatty reply is a
    sampling accident and re-asking usually fixes it, but a judge that fails
    twice is failing systematically and burning more calls on it just delays
    the report."""
    for _ in range(2):
        try:
            return extract_json(sample(prompt))
        except (ValueError, json.JSONDecodeError):
            continue
    return None


def _ontology_rows(judge_result: dict,
                   check: Callable[[str, str], dict] | None) -> list[dict]:
    """Audit column: what the ontologies say about the pairs the judge called
    FULL or CORE. PARTIAL pairs are skipped — the rubric defines them as
    "a component of", which is not a relation MedGen/MONDO can confirm or
    deny, so a lookup there would only manufacture disagreement."""
    rows: list[dict] = []
    for mt in judge_result.get("matches") or []:
        level = str(mt.get("level", "")).lower()
        if level not in ("full", "core"):
            continue
        a, b = str(mt.get("ground_truth", "")), str(mt.get("predicted", ""))
        row = {"ground_truth": a, "predicted": b, "judge_level": level}
        try:
            if check is None:
                raise RuntimeError("ontology_check unavailable")
            v = check(a, b)
            row.update(ontology=v.get("verdict"),
                       confidence=v.get("confidence"),
                       flags=v.get("flags") or [])
        except Exception as e:                                   # noqa: BLE001
            # network, rate limit, or no ontology_check at all — the judge is
            # still authoritative, so the episode keeps its reward and the
            # audit column says plainly that it has nothing to say
            row.update(ontology="unavailable", error=str(e)[:200])
        rows.append(row)
    return rows


def _default_check() -> Callable[[str, str], dict] | None:
    # local ontology_local.db when built (offline, microseconds — RL-loop
    # safe), the network legs otherwise; TRUSTMED_ONTOLOGY_BACKEND overrides
    try:
        from ontology_check import default_check_pair
        return default_check_pair()
    except Exception:                                            # noqa: BLE001
        return None


def score_full(gt: str, pred: str,
               _sample: Callable[[str], str] | None = None,
               _check: Callable[[str, str], dict] | None = None) -> dict:
    """{"t_reward", "samples", "ontology"} for one (ground truth, prediction).

    `_sample` and `_check` exist so the composition can be tested without a
    network: pass a callable returning canned judge JSON, and one returning a
    canned relation verdict. Left None they are the real gpt-5-mini call and
    the real MedGen/MONDO/ORDO lookup."""
    sample = _sample or _default_sample
    check = _check if _check is not None else _default_check()
    prompt = judge_prompt(gt, pred)

    results = [r for r in (_one_sample(prompt, sample)
                           for _ in range(JUDGE_SAMPLES)) if r is not None]
    if not results:
        raise RuntimeError(
            f"judge produced no parseable verdict in {JUDGE_SAMPLES} samples "
            f"(x2 attempts each) for {pred!r} vs {gt!r}")
    # compute_diagnosis_reward raises on a self-contradictory verdict (more
    # matches than conditions). That sample is unusable, not the episode.
    t: list[float] = []
    for r in results:
        try:
            t.append(float(compute_diagnosis_reward(r, return_details=True)
                           ["t_reward"]))
        except (KeyError, TypeError, ValueError):
            continue
    if not t:
        raise RuntimeError(f"every judge verdict was self-inconsistent for "
                           f"{pred!r} vs {gt!r}")
    return {"t_reward": fmean(t), "samples": t,
            "ontology": _ontology_rows(results[0], check)}


def score(gt: str, pred: str) -> float:
    """score_records' `--judge-module` contract: the panel mean, in [0, 1]."""
    return float(score_full(gt, pred)["t_reward"])
