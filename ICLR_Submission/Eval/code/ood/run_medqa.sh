#!/usr/bin/env bash
# MedQA only: one arm x N passes on AgentClinic MedQA (214 cases, text only).
#
#   bash ood/run_medqa.sh <arm-id> <doctor-base-url|''> [passes] [workers]
#
#   SEARCH_URL=http://127.0.0.1:8130 bash ood/run_medqa.sh qwen3-vl-8b-instruct http://127.0.0.1:8000/v1 3
#   SEARCH_URL=http://127.0.0.1:8130 bash ood/run_medqa.sh gpt-4.1-mini "" 3 4     # API arm, base-url empty
#
# MedQA's menu (run_ood.py sets ood_env.install(consult=False) for this
# dataset): ask / begin_workup / physical_examination / order_tests / search /
# final_diagnosis. consult_specialist is OFF: the corpus has no image study,
# so a specialist would have nothing to read (every consult in the 2026-09-07
# runs was refused). Examination and orders are the main table's, unchanged.
#
# Everything else is run_arm.sh -- the same contract pins, seeds, .env
# handling and resumable output under runs_ood/medqa/<arm>/passN/. This file
# only fixes the dataset, so the two runners cannot drift apart.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../code/ood
CODE="$(dirname "$HERE")"                              # .../code

OOD_DATASETS=medqa bash "$HERE/run_arm.sh" "$@"
RC=$?
echo
echo "score (protocol v2-41mini = gpt-4.1-mini-v2 + ontology floor; --dry-run first):"
echo "  cd $CODE && python ood/score_ood.py --runs ../runs_ood --dry-run"
echo "  cd $CODE && TRUSTMED_ONTOLOGY_DB=\$PWD/../ontology_local.db python ood/score_ood.py --runs ../runs_ood"
exit $RC
