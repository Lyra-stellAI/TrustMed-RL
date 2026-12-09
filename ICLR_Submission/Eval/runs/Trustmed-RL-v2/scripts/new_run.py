#!/usr/bin/env python
"""new_run.py NAME [--data test_2706] -- a run folder runs/NAME, ready for scripts/run_shards.sh NAME.

    runs/NAME/run.env                 the settings (written once; edit it before the start, never while the run goes)
    runs/NAME/prompts/first_turn.txt, turn2_onward.txt     copies of ../../prompts/doctor_workup.* : the run reads these
    runs/NAME/data/score_split.parquet, score_profiles.parquet    what the judge and the scorer read (from data/<set>)
    runs/NAME/model_matrix.json       the one arm of the run, for the judge and the scorer
The scoring scripts of Eval/runs/staged_hospital_1023/nogate_cov_20261204 read a run under their own runs/ by default;
run_shards.sh hands them this folder as TS_DIR (drive D: takes no junction, so the folder cannot be linked in there).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

V2 = Path(__file__).resolve().parents[1]
SUBMISSION = V2.parents[2]
OLD = SUBMISSION / "Eval" / "runs" / "staged_hospital_1023" / "nogate_cov_20261204"
CODE = SUBMISSION / "Eval" / "code"
ARM_ID = "trustmed-rl-qwen3-vl-8b-nocheck-search"
HF_REPO = "Trustmed-RL/TrustMed-RL-Qwen3-VL-8B"
HF_REV = "c5f29ccd0a876edd484dfb8b936f7debe1433135"
# the decision model's weights: the copy in code/ (scripts/snapshot_code.py), the same bytes as the repository's file
CKPT = V2 / "code" / "analysis" / "order_tools_action_skip_rsi_ab_20261206" / "medium_full_explicit_skip_rsi_off_cap3.pt"

RUN_ENV = """\
# Trustmed-RL-v2: the settings of this run (VAR=value lines; scripts/run_shards.sh and scripts/run_nogate.sh read them).
# Amber 2026-12-07 10:31 EST: "decision model should only be used when action is order tests or physical exams." /
#   "现有 82＋21 版的显式 Skip、关闭 RSI 权重 (...medium_full_explicit_skip_rsi_off_cap3.pt)已经核实" /
#   "run the entire 2500K test cases.use gpt-6-luna"
# 10:55 EST: "AT most 3 categroies, 连续两次有skip或者全部order的tests或者exams显示not available就用更严格的prompt和更长的
#   reasoning，要求模型carefully reevluate + deep thinking， + thorough clinical assessment and reasoning."
# 12:58 EST: "医生收到的prompt里面不应该有L3。 L3是指给decision model"
# 13:02 EST: all phase trees are in ICLR_Submission/standardized/profiles_per_patient.jsonl -> the whole test set
# 13:18 EST: "rent a faster gpu to finish the experiment in two hour, use multiple openai api key to increase the parallelism"
#
# the cases: every patient of the 2,500 test articles (2,706), the 1,023 of the earlier runs first
PROFILES={data}/staged_profiles.jsonl
CATALOG={data}/hospital_catalog_coarse.json
# the doctor: the GiGPO checkpoint with coverage served on the box; its orders and examinations go through the
# decision model (82 test categories + 21 examination systems, explicit Skip, RSI off, at most 3 items an action)
RUN_ARM=decision
DECISION_CKPT={ckpt}
MAX_CATEGORIES=3
EXAM_CAP=3
# strict mode: from 2 orders or examinations in a row that were answered Skip or returned nothing
STRICT_AFTER=2
REEVALUATE_MAX_TOKENS=8000
DOCTOR_MAX_TOKENS=5000
# every stage of a test or examination is returned at its first order
ALL_STAGES=all
PROMPT={run}/prompts/first_turn.txt
PROMPT_LATER={run}/prompts/turn2_onward.txt
# the doctor's address: the balancer over the box's GPUs (scripts/box_lb.sh start); one GPU alone: http://127.0.0.1:18100/v1
VLLM_URL=http://127.0.0.1:18101/v1
# how it is run: launcher processes side by side, episodes at a time in each, the OpenAI keys of the patient in turn
SHARDS=6
WORKERS=40
KEY_NAMES=OPENAI_API_KEY2,OPENAI_API_KEY4,OPENAI_API_KEY5
SMOKE_N=8
MAX_MIN=240
# scoring beside the run: a round every STEP episodes, gpt-5-mini rubric v2 asked live
STEP=300
JUDGE_MODE=live
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--data", default="test_2706", help="a folder under data/ (scripts/build_testset_data.py)")
    ap.add_argument("--set", action="append", default=[], metavar="VAR=value",
                    help="a setting of run.env other than the default, e.g. --set SHARDS=2 (repeatable)")
    ap.add_argument("--no-link", action="store_true", help="a rehearsal that is never scored: no junction is made")
    a = ap.parse_args()
    run, data = V2 / "runs" / a.name, V2 / "data" / a.data
    if not (data / "staged_profiles.jsonl").is_file():
        raise SystemExit(f"no cases in {data}: python -B scripts/build_testset_data.py")
    (run / "prompts").mkdir(parents=True, exist_ok=True)
    (run / "data").mkdir(exist_ok=True)
    for src, dst in (("doctor_workup.first_turn.txt", "first_turn.txt"), ("doctor_workup.turn2_onward.txt", "turn2_onward.txt")):
        if not (run / "prompts" / dst).is_file():
            shutil.copyfile(V2 / "prompts" / src, run / "prompts" / dst)
    for name in ("score_split.parquet", "score_profiles.parquet"):
        shutil.copyfile(data / name, run / "data" / name)
    n = sum(1 for line in (data / "staged_profiles.jsonl").open(encoding="utf-8") if line.strip())
    if not (run / "run.env").is_file():
        text = RUN_ENV.format(data=data.as_posix(), run=run.as_posix(), ckpt=CKPT.as_posix())
        for pair in a.set:
            key, _, value = pair.partition("=")
            lines = text.split("\n")
            hit = [i for i, line in enumerate(lines) if line.startswith(key + "=")]
            if hit:
                lines[hit[0]] = f"{key}={value}"
            else:
                lines.insert(len(lines) - 1, f"{key}={value}")
            text = "\n".join(lines)
        (run / "run.env").write_text(text, encoding="utf-8", newline="\n")
    base = json.loads((CODE / "baselines" / "model_matrix.json").read_text(encoding="utf-8"))
    arm = next(x for x in base["arms"] if x["arm_id"] == "trustmed-rl-qwen3-vl-8b")
    arm = dict(arm, arm_id=ARM_ID, enabled=True, hf_repo=HF_REPO, revision=HF_REV,
               display="TrustMed-RL v2: Qwen3-VL-8B doctor + order decision model, staged hospital environment, no integrity check, search on",
               notes=f"Trustmed-RL-v2/runs/{a.name}: {n} cases of data/{a.data}; settings in run.env. Weights: {HF_REPO}@{HF_REV[:12]}, "
                     "served as qwen3-vl-8b-gigpo-seed2-v7-s256; decision model " + CKPT.name + "; patient gpt-6-luna live; "
                     "decode temperature 0.7 seed 20260814.")
    (run / "model_matrix.json").write_text(json.dumps({"schema": base.get("schema"), "notes": f"Trustmed-RL-v2/runs/{a.name}",
                                                       "defaults": base.get("defaults"), "arms": [arm]}, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(f"{run}: {n} cases; settings in run.env")
    return 0


if __name__ == "__main__":
    sys.exit(main())
