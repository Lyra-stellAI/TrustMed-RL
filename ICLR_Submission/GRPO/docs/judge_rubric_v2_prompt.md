# Judge prompt v2 (RL reward) -- reference copy
Scorer identity: panel_live_v4 | rubric_sha: 849cbec5b4f7268e
SOURCE OF TRUTH is code, not this file: the prompt is composed at call time as
  Reward._JUDGE_INSTRUCTIONS  (frozen eval rubric -- NEVER edit)
+ core/judge_adapter.py::RL_RUBRIC_ADDENDUM  (strict-entity addendum v1.1)
by judge_adapter.judge_prompt(). live_panel.rubric_sha() hashes this composed text.
The EVAL testset panel uses the frozen rubric ALONE (v1) -- by design: v2 guards the
reward against optimizer gaming; v1 stays the frozen measuring stick for all arms.
Validation (2026-09-03, docs/reports/rubric_v2_test/): with v2, gpt-4.1-mini pay-agreement
with physicians 0.805/0.750 (v1: 0.425/0.540); consensus-138 subset 124/138.

---- FULL COMPOSED PROMPT (verbatim, {ground_truth}/{predicted} are the slots) ----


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

