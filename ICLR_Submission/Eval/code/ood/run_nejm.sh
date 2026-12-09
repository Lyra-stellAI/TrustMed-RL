#!/usr/bin/env bash
# NEJM only: one arm x N passes on AgentClinic NEJM (101 cases, one figure each).
#
#   bash ood/run_nejm.sh <arm-id> <doctor-base-url|''> [passes] [workers]
#
#   SEARCH_URL=http://127.0.0.1:8130 bash ood/run_nejm.sh qwen3-vl-8b-instruct http://127.0.0.1:8000/v1 3
#   SEARCH_URL=http://127.0.0.1:8130 bash ood/run_nejm.sh gpt-4.1-mini "" 3 4     # API arm, base-url empty
#
# NEJM's menu (run_ood.py sets ood_env.install(evidence_surface=True,
# consult=True) for this dataset): the full main-table surface -- ask /
# begin_workup / physical_examination / order_tests / consult_specialist /
# search / final_diagnosis. The case's figure is delivered when the study it
# hangs off is ordered (data/ood/nejm_profiles.jsonl, 2026-09-12 binding:
# photographs under Imaging/External-Camera Photography, CT under
# Imaging/Computed Tomography, ...); the consult returns the study's written
# report, or "No written report accompanies this study; the image itself is
# the evidence." on the 75 cases NEJM ships no legend for. Figure seen % in
# the summaries says how often the picture actually reached the doctor.
#
# Needs the 101 figures on disk (OOD_IMAGES, default <bundle>/images_ood/nejm):
#   cd code && python ood/fetch_nejm_images.py --profiles ../data/ood/nejm_profiles.jsonl --images-dir ../images_ood/nejm
# run_ood.py refuses to start on an incomplete tree; this script checks first.
#
# Everything else is run_arm.sh -- the same contract pins, seeds, .env
# handling and resumable output under runs_ood/nejm/<arm>/passN/. This file
# only fixes the dataset, so the runners cannot drift apart.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../code/ood
CODE="$(dirname "$HERE")"                              # .../code
ROOT="$(dirname "$CODE")"                              # bundle root

IMAGES="${OOD_IMAGES:-$ROOT/images_ood/nejm}"
N=$(find "$IMAGES" -type f 2>/dev/null | wc -l)
if [ "$N" -lt 101 ]; then
  echo "NEJM figures: $N under $IMAGES (need 101). Fetch first:" >&2
  echo "  cd $CODE && python ood/fetch_nejm_images.py --profiles ../data/ood/nejm_profiles.jsonl --images-dir $IMAGES" >&2
  exit 2
fi

OOD_DATASETS=nejm bash "$HERE/run_arm.sh" "$@"
RC=$?
echo
echo "score (protocol v2-41mini = gpt-4.1-mini-v2 + ontology floor; --dry-run first):"
echo "  cd $CODE && python ood/score_ood.py --runs ../runs_ood --dry-run"
echo "  cd $CODE && TRUSTMED_ONTOLOGY_DB=\$PWD/../ontology_local.db python ood/score_ood.py --runs ../runs_ood"
exit $RC
