#!/usr/bin/env bash
# MTMedDialog only: one arm x N passes on MTMedDialog (1,750 cases, text only).
#
#   bash ood/run_mtmeddialog.sh <arm-id> <doctor-base-url|''> [passes] [workers]
#
#   SEARCH_URL=http://127.0.0.1:8130 bash ood/run_mtmeddialog.sh qwen3-vl-8b-instruct http://127.0.0.1:8000/v1 3
#
# MTMedDialog's menu (run_ood.py sets ood_env.install(evidence_surface=False)
# for this dataset): the interview only -- ask / begin_workup / search /
# final_diagnosis. The corpus records no examination, no study and no figure,
# so physical_examination, order_tests and consult_specialist are off the
# menu, refused as uncharged no-ops, and absent from every prompt. Its number
# is its own row; never average it with the AgentClinic corpora.
#
# Everything else is run_arm.sh -- the same contract pins, seeds, .env
# handling and resumable output under runs_ood/mtmeddialog/<arm>/passN/.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../code/ood
CODE="$(dirname "$HERE")"                              # .../code

OOD_DATASETS=mtmeddialog bash "$HERE/run_arm.sh" "$@"
RC=$?
echo
echo "score (protocol v2-41mini; the summary reports entity / phrase golds apart, by_gold_form):"
echo "  cd $CODE && python ood/score_ood.py --runs ../runs_ood --dry-run"
echo "  cd $CODE && TRUSTMED_ONTOLOGY_DB=\$PWD/../ontology_local.db python ood/score_ood.py --runs ../runs_ood"
exit $RC
