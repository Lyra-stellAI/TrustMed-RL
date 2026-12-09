#!/usr/bin/env bash
# =============================================================================
# bootstrap_box.sh -- ONE command turns a fresh box into a complete RL run environment
# from GitHub + Hugging Face only. No Google Drive, no tarballs shipped by hand.
#
#   git clone --filter=blob:none --sparse https://github.com/Lyra-stellAI/TrustMed-RL.git /workspace/TrustMed-RL
#   git -C /workspace/TrustMed-RL sparse-checkout set ICLR_Submission
#   SEED_IDX=2 bash /workspace/TrustMed-RL/ICLR_Submission/GRPO/launch/bootstrap_box.sh
#   # afterwards:   bash /workspace/GRPO/launch/bootstrap_box.sh
#
# Rerun it BEFORE EVERY EXPERIMENT: the code checkout is re-synced to origin/$GH_BRANCH on every
# invocation (that is how a collaborator always trains on the latest code), everything else is
# marker-guarded and costs seconds the second time. CODE_ONLY=1 does just the code resync.
#
# Layout it produces (matches every /workspace/GRPO/... line in the docs):
#   $WORKSPACE/TrustMed-RL/              sparse git checkout of the training source   GH_REPO, GH_BRANCH, CODE_DIR
#   $WORKSPACE/GRPO -> the checkout's GRPO directory
#   $WORKSPACE/pack/                     HF dataset PACK_REPO: full_images_v4.tar + ontology_local.db + manifests
#   $WORKSPACE/images/                   the image tar extracted once (IMAGES_DIR = PANEL_ASSETS_DIR)
#   $WORKSPACE/GRPO/reward/ontology_local.db   copied from the pack (sha256-verified)
#   $WORKSPACE/ckpts/sft8b_seed2         SFT policy when SEED_IDX=2 (SKIP_SFT=1)
#   $WORKSPACE/corpus/local_corpus       prebuilt search corpus from HF via search/pull_prebuilt.sh (SKIP_CORPUS=1)
#   verl-agent fork + env                core/verl_integration/setup_rl_box.sh, rerun only when it changes (SKIP_SETUP=1, FORCE_SETUP=1)
#
# Knobs (env): WORKSPACE GH_REPO GH_BRANCH CODE_DIR PACK_REPO PACK_DIR IMAGES_DIR SFT_REPO SFT_CKPT
#   MEDICAL_SEARCH_LOCAL_ROOT CORPUS_SOURCES HF_TOKEN (or HF_TOKEN_RL) CODE_ONLY DISCARD_LOCAL MIGRATE_OLD
#   SKIP_SFT SKIP_CORPUS SKIP_SETUP FORCE_SETUP HF_TRANSFER (=0 to disable the Rust downloader)
# Exit codes: 2 = refused (dirty checkout / existing directory in the way), 3 = HF access, 1 = anything else.
# =============================================================================
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
GH_REPO="${GH_REPO:-https://github.com/Lyra-stellAI/TrustMed-RL.git}"
GH_BRANCH="${GH_BRANCH:-main}"
CODE_DIR="${CODE_DIR:-$WORKSPACE/TrustMed-RL}"
GRPO_LINK="$WORKSPACE/GRPO"
PACK_REPO="${PACK_REPO:-Lyra-stellAI/trustmed-full-pack-v4}"
PACK_DIR="${PACK_DIR:-$WORKSPACE/pack}"
IMAGES_DIR="${IMAGES_DIR:-$WORKSPACE/images}"
case "${SEED_IDX:-1}" in
  1) sft_dir=sft8b ;;
  2|3) sft_dir="sft8b_seed${SEED_IDX}" ;;
  *) echo "SEED_IDX must be 1, 2 or 3" >&2; exit 2 ;;
esac
SFT_REPO="${SFT_REPO:-andyjoecn/TrustMed-SFT-seed${SEED_IDX:-1}-Qwen3VL-8B}"
SFT_CKPT="${SFT_CKPT:-$WORKSPACE/ckpts/$sft_dir}"
if [[ "$SFT_REPO" == andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B ]]; then
  SFT_REVISION="${SFT_REVISION:-80ca62b2e5470baaa7d911710c36989424e5003d}"
fi
MEDICAL_SEARCH_LOCAL_ROOT="${MEDICAL_SEARCH_LOCAL_ROOT:-$WORKSPACE/corpus/local_corpus}"
CORPUS_SOURCES="${CORPUS_SOURCES:-pubmed,statpearls,textbooks}"
IMAGE_TAR="full_images_v4.tar"
DB_NAME="ontology_local.db"
PY="${PYTHON:-$(command -v python3 || command -v python)}"

log()   { echo "[bootstrap $(date -u +%H:%M:%S)] $*"; }
fatal() { echo "FATAL $*" >&2; exit "${2:-1}"; }
utc()   { date -u +%Y%m%dT%H%M%SZ; }

command -v git >/dev/null || fatal "git is not installed"
mkdir -p "$WORKSPACE"
# a mounted /workspace can be owned by another uid -> git refuses with "dubious ownership"; whitelist our checkout
git config --global --get-all safe.directory 2>/dev/null | grep -qxF "$CODE_DIR" || git config --global --add safe.directory "$CODE_DIR"

# ---- 1. code: shared trainer and GiGPO 2.0 environment ---------------------------------------
log "1. code  $GH_REPO  branch $GH_BRANCH  ->  $CODE_DIR"
set_source_layout() {
  if git -C "$CODE_DIR" cat-file -e "$1:ICLR_Submission/GRPO" 2>/dev/null; then
    git -C "$CODE_DIR" sparse-checkout set ICLR_Submission
    source_root="$CODE_DIR/ICLR_Submission"
  else
    git -C "$CODE_DIR" sparse-checkout set GRPO GiGPO_v2
    source_root="$CODE_DIR"
  fi
}
if [[ ! -d "$CODE_DIR/.git" ]]; then
  if [[ -e "$CODE_DIR" ]] && [[ -n "$(ls -A "$CODE_DIR" 2>/dev/null)" ]]; then
    fatal "$CODE_DIR exists and is not a git checkout; move it first:  mv $CODE_DIR $CODE_DIR.pre-bootstrap-$(utc)" 2
  fi
  git clone -q --filter=blob:none --no-checkout --branch "$GH_BRANCH" "$GH_REPO" "$CODE_DIR"
  set_source_layout "origin/$GH_BRANCH"
  git -C "$CODE_DIR" checkout -q "$GH_BRANCH"
else
  git -C "$CODE_DIR" fetch -q origin "$GH_BRANCH"
  DIRTY="$(git -C "$CODE_DIR" status --porcelain --untracked-files=no)"     # tracked files only
  if [[ -n "$DIRTY" ]]; then
    if [[ "${DISCARD_LOCAL:-0}" == "1" ]]; then
      log "DISCARD_LOCAL=1: dropping local modifications to tracked files:"; echo "$DIRTY"
      git -C "$CODE_DIR" reset -q --hard
    else
      echo "$DIRTY" >&2
      fatal "$CODE_DIR has local modifications to tracked files (above). Commit/stash them, or rerun with DISCARD_LOCAL=1 to drop them." 2
    fi
  fi
  set_source_layout "origin/$GH_BRANCH"
  git -C "$CODE_DIR" checkout -q -B "$GH_BRANCH" "origin/$GH_BRANCH"
fi
[[ -d "$source_root/GRPO" ]] || fatal "checkout has no GRPO/ folder (branch $GH_BRANCH of $GH_REPO)"

# /workspace/GRPO -> checkout: keeps every documented /workspace/GRPO/... path valid
if [[ -L "$GRPO_LINK" ]]; then
  ln -sfn "$source_root/GRPO" "$GRPO_LINK"
elif [[ -d "$GRPO_LINK" ]]; then
  if [[ "${MIGRATE_OLD:-0}" == "1" ]]; then
    OLD="$GRPO_LINK.pre-bootstrap-$(utc)"; mv "$GRPO_LINK" "$OLD"; log "moved the old GRPO folder to $OLD"
    ln -s "$source_root/GRPO" "$GRPO_LINK"
  else
    fatal "$GRPO_LINK is a real directory (a tarball-era copy?). Rerun with MIGRATE_OLD=1 to rename it aside, or mv it yourself." 2
  fi
elif [[ -e "$GRPO_LINK" ]]; then
  fatal "$GRPO_LINK exists and is neither a directory nor a symlink" 2
else
  ln -s "$source_root/GRPO" "$GRPO_LINK"
fi

SHA="$(git -C "$CODE_DIR" rev-parse HEAD)"
printf '%s\n' "$SHA" > "$source_root/GRPO/CODE_SHA"                         # bare sha: read by launch/run_rl.sh
printf 'sha %s\nbranch %s\nremote %s\nsynced %s\n' "$SHA" "$GH_BRANCH" "$GH_REPO" "$(date -u +%FT%TZ)" > "$source_root/GRPO/CODE_SYNC.txt"
log "code at $SHA ($(git -C "$CODE_DIR" log -1 --format=%cd --date=short) $GH_BRANCH); $GRPO_LINK -> $source_root/GRPO"
if [[ "${CODE_ONLY:-0}" == "1" ]]; then log "CODE_ONLY=1: done"; exit 0; fi

# ---- 2. pack: images tar + ontology db from HF -----------------------------------------------
# hf_transfer (2026-09-11): huggingface_hub's default python downloader tops out well below a rented
# box's NIC; the Rust one saturates it, and the corpus alone is 49.5 GB (the image pack is 3.3 GB).
# Best-effort by design: if the wheel will not install or will not import, the download still runs on
# the python path. HF_TRANSFER=0 opts out.
enable_hf_transfer() {
  [[ "${HF_TRANSFER:-1}" == "0" ]] && { log "hf_transfer disabled (HF_TRANSFER=0)"; return 0; }
  "$PY" -c "import hf_transfer" 2>/dev/null || "$PY" -m pip install -q -U hf_transfer 2>/dev/null || true
  if "$PY" -c "import hf_transfer" 2>/dev/null; then
    export HF_HUB_ENABLE_HF_TRANSFER=1
    log "hf_transfer on"
  else
    export HF_HUB_ENABLE_HF_TRANSFER=0
    log "hf_transfer unavailable -- falling back to the python downloader"
  fi
}

log "2. pack  $PACK_REPO  ->  $PACK_DIR"
"$PY" -c "import huggingface_hub" 2>/dev/null || "$PY" -m pip install -q -U huggingface_hub
enable_hf_transfer
if [[ -z "${HF_TOKEN:-}" && -n "${HF_TOKEN_RL:-}" ]]; then export HF_TOKEN="$HF_TOKEN_RL"; fi
mkdir -p "$PACK_DIR"
need_pack=0
for f in "$IMAGE_TAR" "$DB_NAME"; do
  [[ -f "$PACK_DIR/$f" && -f "$PACK_DIR/$f.sha256" && -f "$PACK_DIR/.verified.$f" ]] || need_pack=1
done
if [[ "$need_pack" == "1" ]]; then
  PACK_REPO="$PACK_REPO" PACK_DIR="$PACK_DIR" "$PY" - <<'PYEOF' || exit 3
import os, sys
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, HfHubHTTPError
repo, out = os.environ["PACK_REPO"], os.environ["PACK_DIR"]
try:
    snapshot_download(repo, repo_type="dataset", local_dir=out, max_workers=8,
                      allow_patterns=["*.tar", "*.db", "*.sha256", "*.json", "README.md"])
except (GatedRepoError, RepositoryNotFoundError) as e:
    sys.exit(f"FATAL no read access to https://huggingface.co/datasets/{repo} -- the pack is private: "
             f"ask the owner (Lyra-stellAI) to add your HF account, then export HF_TOKEN=hf_... and rerun. ({e.__class__.__name__})")
except HfHubHTTPError as e:
    sys.exit(f"FATAL HF download failed for {repo}: {e}")
print("pack downloaded to", out)
PYEOF
  for f in "$IMAGE_TAR" "$DB_NAME"; do
    [[ -f "$PACK_DIR/$f.sha256" ]] || fatal "$PACK_DIR/$f.sha256 missing from the pack"
    log "sha256 $f ..."
    EXP="$(tr -d '\r' < "$PACK_DIR/$f.sha256" | awk 'NF{print $1; exit}')"      # tolerate CRLF / "*name" / "  name"
    GOT="$(sha256sum "$PACK_DIR/$f" | cut -d' ' -f1)"
    [[ "$GOT" == "$EXP" ]] || fatal "sha256 mismatch for $PACK_DIR/$f (got $GOT, expected $EXP) -- delete it and rerun"
    touch "$PACK_DIR/.verified.$f"
  done
else
  log "pack already verified (markers present)"
fi
TAR_SHA="$(tr -d '\r' < "$PACK_DIR/$IMAGE_TAR.sha256" | awk 'NF{print $1; exit}')"

# ---- 3. images: extract once ------------------------------------------------------------------
log "3. images  ->  $IMAGES_DIR"
mkdir -p "$IMAGES_DIR"
if [[ -f "$IMAGES_DIR/.extracted.$TAR_SHA" ]]; then
  log "images already extracted ($TAR_SHA)"
else
  # -m: do not restore mtimes (irrelevant for images; utime fails on some mounted filesystems and would fail the whole extract)
  tar -xmf "$PACK_DIR/$IMAGE_TAR" -C "$IMAGES_DIR" || fatal "tar extraction of $PACK_DIR/$IMAGE_TAR into $IMAGES_DIR failed"
  touch "$IMAGES_DIR/.extracted.$TAR_SHA"
  log "extracted $(find "$IMAGES_DIR" -type f | wc -l | tr -d ' ') files"
fi

# ---- 4. ontology db into the checkout (git-ignored there) ------------------------------------
DB_DST="$source_root/GRPO/reward/$DB_NAME"
if [[ -f "$DB_DST" && "$(stat -c %s "$DB_DST" 2>/dev/null || stat -f %z "$DB_DST")" == "$(stat -c %s "$PACK_DIR/$DB_NAME" 2>/dev/null || stat -f %z "$PACK_DIR/$DB_NAME")" ]]; then
  log "4. ontology db present at $DB_DST"
else
  log "4. ontology db  ->  $DB_DST"
  cp -f "$PACK_DIR/$DB_NAME" "$DB_DST"
fi

# ---- 5. SFT policy ----------------------------------------------------------------------------
if [[ "${SKIP_SFT:-0}" == "1" ]]; then
  log "5. SFT skipped (SKIP_SFT=1)"
elif [[ -f "$SFT_CKPT/.download_complete" ]]; then
  log "5. SFT present at $SFT_CKPT"
else
  log "5. SFT  $SFT_REPO  ->  $SFT_CKPT"
  SFT_REPO="$SFT_REPO" SFT_REVISION="${SFT_REVISION:-}" SFT_CKPT="$SFT_CKPT" "$PY" - <<'PYEOF'
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["SFT_REPO"], revision=os.environ["SFT_REVISION"] or None,
                  local_dir=os.environ["SFT_CKPT"], max_workers=16)
PYEOF
  touch "$SFT_CKPT/.download_complete"
fi

# ---- 6. search corpus (mandatory for training; pull_prebuilt.sh is itself idempotent) ---------
if [[ "${SKIP_CORPUS:-0}" == "1" ]]; then
  log "6. corpus skipped (SKIP_CORPUS=1)"
else
  log "6. corpus  ->  $MEDICAL_SEARCH_LOCAL_ROOT ($CORPUS_SOURCES)"
  SOURCES="$CORPUS_SOURCES" MEDICAL_SEARCH_LOCAL_ROOT="$MEDICAL_SEARCH_LOCAL_ROOT" bash "$source_root/GRPO/search/pull_prebuilt.sh"
fi

# ---- 7. env + verl-agent fork + patches; rerun only when the setup scripts change --------------
SETUP_DIR="$source_root/GRPO/core/verl_integration"
SETUP_ID="$(cat "$SETUP_DIR/setup_rl_box.sh" "$SETUP_DIR/patch_fork.py" "$SETUP_DIR/patch_fork_extra.py" \
  "$SETUP_DIR"/env_package/sp_consult/*.py "$SETUP_DIR"/{curriculum_sampler,schedulers,val_rows,plan_store}.py | sha256sum | cut -c1-12)"
SETUP_MARK="$WORKSPACE/.setup_rl_box.$SETUP_ID.done"
if [[ "${SKIP_SETUP:-0}" == "1" ]]; then
  log "7. setup skipped (SKIP_SETUP=1)"
elif [[ -f "$SETUP_MARK" && "${FORCE_SETUP:-0}" != "1" ]]; then
  log "7. setup already done for setup-scripts id $SETUP_ID ($SETUP_MARK)"
else
  log "7. setup_rl_box.sh (setup-scripts id $SETUP_ID; the corpus step is owned by this script)"
  SKIP_CORPUS_PULL=1 TRUSTMED_ONTOLOGY_DB="$DB_DST" bash "$SETUP_DIR/setup_rl_box.sh"
  touch "$SETUP_MARK"
fi

# ---- 8. what to export for the launch lines ---------------------------------------------------
cat <<EOF

bootstrap complete. code $SHA ($GH_BRANCH). Launch settings:
  export SEED_IDX=${SEED_IDX:-1} SFT_CKPT=$SFT_CKPT
  # A4 uses the media in A4_SOURCE and the prepared a4_training directory inside it.
  # Legacy runs use IMAGES_DIR=$IMAGES_DIR PANEL_ASSETS_DIR=$IMAGES_DIR.
  export TRUSTMED_ONTOLOGY_DB=$DB_DST SEARCH_URL=http://127.0.0.1:8130
next:
  cd $source_root/GRPO/search && MEDICAL_SEARCH_LOCAL_ROOT=$MEDICAL_SEARCH_LOCAL_ROOT \\
    SOURCES=pubmed_local,statpearls_local,textbooks_local bash serve_search.sh &
  curl -s http://127.0.0.1:8130/health
  Follow $source_root/GiGPO_v2/README.md for the A4 pack, budget and seed-2 matrix.
before EVERY experiment:  CODE_ONLY=1 bash $GRPO_LINK/launch/bootstrap_box.sh   (re-syncs to origin/$GH_BRANCH)
EOF
