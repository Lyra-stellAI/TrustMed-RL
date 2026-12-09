#!/usr/bin/env bash
# Publish the tracked GRPO/ and Eval/ trees of this repo (ICLR_Submission) into the collaboration repo
# github.com/Trustmed-RL/TrustMed-RL as the top-level folders GRPO/ and Eval/, as ONE snapshot commit per sync.
#
#   bash GRPO/tools/sync_grpo_to_github.sh [branch]              (run from the ICLR_Submission root; default branch main)
#   SYNC_DIRS=GRPO bash GRPO/tools/sync_grpo_to_github.sh        (a subset of the folders; default "GRPO Eval")
#
# GRPO/ is the RL arm (the training boxes sparse-checkout it, launch/bootstrap_box.sh re-syncs it every run);
# Eval/ is the frozen test-set evaluation harness -- the environment mirror, the judge panel + ontology floor and
# the multi-model baseline experiment (Eval/code/baselines) every arm, RL or not, is scored with. Both folders keep
# the names they have here.
#
# Why a snapshot and not a subtree/merge: the ICLR_Submission history is a separate repo (no remote) and once carried a
# credential in a box script; collaborators need the CURRENT tracked files -- exactly what `git archive HEAD <dir>`
# ships to the training boxes -- not that history. Every snapshot commit names the source commit, so any GRPO/ or Eval/
# state on GitHub maps back to one ICLR_Submission commit. Heavy assets (image packs, corpus, ontology_local.db, SFT
# checkpoints, eval runs) are NOT tracked here and stay on HF; GRPO/launch/TEAMMATE_README.md and Eval/README.md list them.
#
# Requires: a clone of the GitHub repo (default D:/TrustMed-RL/repo, override with GH_CLONE) and a clean source tree for
# every synced folder (uncommitted changes to tracked files are refused: commit first, so the snapshot is reproducible
# from a sha). Never edit GRPO/ or Eval/ directly in the GitHub repo.
set -euo pipefail
SRC=$(git rev-parse --show-toplevel)
BRANCH="${1:-main}"
DIRS="${SYNC_DIRS:-GRPO Eval}"
GH_CLONE="${GH_CLONE:-/d/TrustMed-RL/repo}"
WT="${GH_CLONE}-grpo-sync"
for d in $DIRS; do
  [[ -d "$SRC/$d" ]] || { echo "$d/ is not a directory in $SRC" >&2; exit 2; }
  if [[ -n "$(git -C "$SRC" status --porcelain --untracked-files=no -- "$d")" ]]; then   # tracked files only: the archive ships tracked files
    echo "$d/ has uncommitted changes to tracked files in $SRC; commit them first" >&2; exit 2
  fi
done
SHA=$(git -C "$SRC" rev-parse --short HEAD)
LABEL=$(echo $DIRS | tr ' ' '+')          # "GRPO+Eval" -- the commit subject names what the snapshot covers
git -C "$GH_CLONE" fetch -q origin
BASE="origin/$BRANCH"                       # a branch that does not exist yet starts from main
git -C "$GH_CLONE" rev-parse -q --verify "$BASE" >/dev/null 2>&1 || BASE="origin/main"
if [[ ! -d "$WT" ]]; then
  git -C "$GH_CLONE" worktree add -q --detach "$WT" "$BASE"
fi
git -C "$WT" checkout -q --detach "$BASE"
for d in $DIRS; do
  rm -rf "${WT:?}/$d"
  git -C "$SRC" archive --format=tar HEAD "$d" | tar -x -C "$WT"
  git -C "$WT" add -f "$d"                  # stages additions, modifications and deletions under $d
done
if git -C "$WT" diff --cached --quiet; then
  echo "$LABEL on origin/$BRANCH already equals ICLR_Submission $SHA; nothing to sync"; exit 0
fi
N=$(git -C "$WT" diff --cached --name-only | wc -l | tr -d ' ')
git -C "$WT" commit -q -m "$LABEL: sync from ICLR_Submission $SHA ($N files changed)" -m "Snapshot of the tracked $LABEL tree(s) at ICLR_Submission commit $SHA (git archive HEAD <dir>); see GRPO/tools/sync_grpo_to_github.sh."
git -C "$WT" push -q origin "HEAD:refs/heads/$BRANCH"     # full refname: works for a branch that does not exist yet
echo "pushed $LABEL snapshot of $SHA to origin/$BRANCH ($N files changed)"
