#!/usr/bin/env bash
# =============================================================================
# box_setup_cov.sh -- rented-box setup for the GiGPO doctor WITH coverage (nogate_cov_20261204).
# Made by make_box_scripts.py from runs/ablation_nocov_nopb/scripts/box_setup.sh: only the checkpoint, its
# folder on the box and its served name differ.
# Runs ON the box. The host drives the episodes through ssh tunnels; no OpenAI key
# ever reaches this machine.
#
#   bash box_setup_cov.sh base       apt (gcc, venv), IPv4 precedence, download venv
#   bash box_setup_cov.sh corpus     pull + md5-verify pubmed, statpearls, textbooks, wikipedia
#                                (reads the HF read token from /root/.hf_tok, then deletes it)
#   bash box_setup_cov.sh weights    global_step_256 of the with-coverage checkpoint, sha256 vs HF LFS metadata
#   bash box_setup_cov.sh venvs      /workspace/vllm027 (vllm 0.27.1), then /workspace/searchenv (pinned)
#   bash box_setup_cov.sh search     start the search server on :8130 (all four corpora: contract trio + wikipedia)
#   bash box_setup_cov.sh vllm       start vLLM on :8000 (reads /root/.vllm_key)
#   bash box_setup_cov.sh status     one-screen state
# =============================================================================
set -euo pipefail
W=/workspace
LOG=$W/logs
mkdir -p "$LOG" "$W/hf" "$W/ckpts" "$W/corpus"
stage="${1:?stage: base|corpus|weights|venvs|search|vllm|status}"
log() { echo "[box $(date -u +%FT%TZ)] $*"; }

REPO=andyjoecn/TrustMed-RL-gigpo-seed2-v7-Qwen3VL-8B
REV=e820cc8c15c6d07d704386b5951396d89e61bf37
STEP=global_step_256
CKPT=$W/ckpts/gigpo_seed2_v7_cov
ARM=qwen3-vl-8b-gigpo-seed2-v7-s256
export HF_HOME=$W/hf
export HF_XET_HIGH_PERFORMANCE=1
export HF_HUB_ENABLE_HF_TRANSFER=1

# One request to files.pythonhosted.org that did not answer within uv's 30 s ended the whole setup of box 64633971
# (2026-12-07 14:31 EST: "pip-26.3-py3-none-any.whl.metadata ... cause: timed out", in `uv venv --seed`): a request
# may take 3 minutes, and a venv or an install that fails is tried three times.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"
thrice() { local i; for i in 1 2 3; do "$@" && return 0; log "try $i of 3 failed: ${*:0:3} ..."; sleep 5; done; return 1; }
mkvenv() {   # mkvenv <dir>
  # system Python 3.12 explicitly: a bare `python3` request makes uv pick its managed 3.11, and
  # flashinfer (imported by vllm 0.27.1) needs 3.12 (`array.array[int]`); the reference venv was 3.12 too
  if command -v uv >/dev/null 2>&1; then thrice uv venv -q --clear --python "${PYBIN:-/usr/bin/python3}" --seed "$1"; else "${PYBIN:-/usr/bin/python3}" -m venv "$1"; fi
}
pipi() {     # pipi <venv> <pkgs...>
  local v="$1"; shift
  if command -v uv >/dev/null 2>&1; then thrice uv pip install -q --python "$v/bin/python" "$@"; else "$v/bin/pip" install -q "$@"; fi
}

case "$stage" in
base)
  export DEBIAN_FRONTEND=noninteractive
  grep -q '^precedence ::ffff:0:0/96  100' /etc/gai.conf 2>/dev/null || echo 'precedence ::ffff:0:0/96  100' >> /etc/gai.conf
  need=""
  command -v gcc >/dev/null 2>&1 || need="$need gcc g++"
  command -v uv >/dev/null 2>&1 || python3 -c "import ensurepip" 2>/dev/null || need="$need python3-venv"
  if [ -n "$need" ]; then log "apt install$need"; apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq $need >/dev/null 2>&1; fi
  log "python3 $(python3 --version 2>&1) | uv $(command -v uv || echo none) | gcc $(gcc --version | head -1)"
  [ -x "$W/dlenv/bin/python" ] || { mkvenv "$W/dlenv"; pipi "$W/dlenv" -U huggingface_hub hf_transfer; }
  "$W/dlenv/bin/python" -c "import huggingface_hub; print('huggingface_hub', huggingface_hub.__version__)"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  echo "cores $(nproc) | ram $(free -g | awk '/Mem:/{print $2}') GB | disk $(df -BG --output=avail $W | tail -1)"
  log "BASE_OK"
  ;;
corpus)
  [ -s /root/.hf_tok ] || { echo "FATAL /root/.hf_tok missing (HF read token for the private statpearls/textbooks repo)"; exit 1; }
  HF_TOKEN="$(tr -d '\r\n' < /root/.hf_tok)"; export HF_TOKEN
  trap 'rm -f /root/.hf_tok' EXIT
  MEDICAL_SEARCH_LOCAL_ROOT=$W/corpus/local_corpus SOURCES=pubmed,statpearls,textbooks,wikipedia \
    PUBLIC_REPO=Trustmed-RL/trustmed-medical-retrieval PYTHON=$W/dlenv/bin/python HF_WORKERS=16 bash $W/search/pull_prebuilt.sh
  du -sh $W/corpus/local_corpus/* | sed 's/^/   /'
  log "CORPUS_STAGE_DONE"
  ;;
weights)
  REPO=$REPO REV=$REV STEP=$STEP CKPT=$CKPT "$W/dlenv/bin/python" - <<'PY'
import hashlib, os, sys, time
from huggingface_hub import HfApi, snapshot_download
repo, rev, step, dst = (os.environ[k] for k in ("REPO", "REV", "STEP", "CKPT"))
t = time.time()
snapshot_download(repo, revision=rev, allow_patterns=[step + "/*"], local_dir=dst, max_workers=16)
print("downloaded in %.0fs" % (time.time() - t), flush=True)
info = HfApi().model_info(repo, revision=rev, files_metadata=True)
bad = n = tot = 0
for s in info.siblings:
    if not s.rfilename.startswith(step + "/"):
        continue
    n += 1
    p = os.path.join(dst, s.rfilename)
    if not os.path.isfile(p):
        print("MISSING", s.rfilename); bad += 1; continue
    size = os.path.getsize(p); tot += size
    if s.size is not None and size != s.size:
        print("SIZE MISMATCH", s.rfilename, size, s.size); bad += 1; continue
    lfs = s.lfs
    if lfs:
        want = lfs["sha256"] if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        if want and h.hexdigest() != want:
            print("SHA256 MISMATCH", s.rfilename); bad += 1
print("%s %d files %.2f GB rev %s" % ("WEIGHTS_OK" if not bad and n else "WEIGHTS_BAD", n, tot / 1e9, rev))
sys.exit(1 if bad or not n else 0)
PY
  ls -la "$CKPT/$STEP" | sed 's/^/   /'
  ;;
venvs)
  if [ ! -x "$W/vllm027/bin/vllm" ]; then
    log "venv vllm027 (vllm 0.27.1)"
    mkvenv "$W/vllm027"
    pipi "$W/vllm027" "vllm==0.27.1" hf_transfer "huggingface_hub[cli]"
  fi
  "$W/vllm027/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
  if [ ! -x "$W/searchenv/bin/uvicorn" ]; then
    log "venv searchenv (pinned to the reference search servers)"
    mkvenv "$W/searchenv"
    pipi "$W/searchenv" "torch==2.8.0" "transformers==4.57.3" "bm25s==0.3.11" "numba==0.61.2" "numpy==2.2.6" \
      fastapi uvicorn pydantic pyarrow pandas defusedxml openai huggingface_hub
    pipi "$W/searchenv" "faiss-cpu==1.15.1" || pipi "$W/searchenv" "faiss-cpu==1.15.0" || pipi "$W/searchenv" "faiss-cpu>=1.15,<1.16"
  fi
  "$W/searchenv/bin/python" -c "
import sys, bm25s, faiss, numba, torch, transformers, numpy
print('search env: python', sys.version.split()[0], '| bm25s', bm25s.__version__, '| faiss', faiss.__version__, '| numba', numba.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| numpy', numpy.__version__)"
  "$W/vllm027/bin/pip" freeze > "$LOG/pip_freeze_vllm027.txt" 2>/dev/null || uv pip freeze --python "$W/vllm027/bin/python" > "$LOG/pip_freeze_vllm027.txt"
  "$W/searchenv/bin/pip" freeze > "$LOG/pip_freeze_searchenv.txt" 2>/dev/null || uv pip freeze --python "$W/searchenv/bin/python" > "$LOG/pip_freeze_searchenv.txt"
  log "VENVS_OK"
  ;;
search)
  cd "$W/search"
  export PATH="$W/searchenv/bin:$PATH"
  export MEDICAL_SEARCH_LOCAL_ROOT=$W/corpus/local_corpus
  # Amber 2026-11-15 02:02 / 02:20 EST: "必须要用所有的search retrieval corpus" / "not only pubmed but also wiki
  # articles and statsperal" -> ALL FOUR corpora are served for this run. The frozen contract
  # (search_contract.json, 2026-08-27) serves three (no Wikipedia); every other setting is the contract's.
  export SOURCES="${SEARCH_SOURCES:-pubmed_local,statpearls_local,textbooks_local,wikipedia_local}"
  export HF_HUB_ENABLE_HF_TRANSFER=0   # searchenv has no hf_transfer; the MedCPT encoder is a small download
  setsid nohup bash serve_search.sh > "$LOG/serve_search.log" 2>&1 < /dev/null &
  echo $! > "$LOG/search.pid"
  log "search server starting (pid $(cat "$LOG/search.pid")), log $LOG/serve_search.log"
  ;;
vllm)
  [ -s /root/.vllm_key ] || { echo "FATAL /root/.vllm_key missing"; exit 1; }
  VLLM_API_KEY="$(tr -d '\r\n' < /root/.vllm_key)"; export VLLM_API_KEY
  # the image ships a CUDA 12.8 toolkit at /usr/local/cuda (too old for SM 12.x); the reference boxes had
  # none, so their launcher fell through to the venv's bundled CUDA 13 -- point CUDA_HOME there explicitly
  if [ -z "${CUDA_HOME:-}" ]; then
    c=$(ls -d "$W"/vllm027/lib/python3*/site-packages/nvidia/cu13 2>/dev/null | head -1)
    if [ -n "$c" ]; then export CUDA_HOME="$c"; export PATH="$c/bin:$PATH"; fi
  fi
  log "CUDA_HOME=${CUDA_HOME:-unset}"
  cd "$LOG"
  setsid nohup bash "$W/scripts/serve_cov.sh" > "$LOG/serve_cov.out" 2>&1 < /dev/null &
  echo $! > "$LOG/vllm.pid"
  log "vLLM starting (pid $(cat "$LOG/vllm.pid")), log $LOG/vllm_$ARM.log"
  ;;
status)
  echo "--- disk";    df -BG --output=avail,used "$W" | tail -1
  echo "--- corpus";  du -sh "$W"/corpus/local_corpus/* 2>/dev/null || true; tail -n 3 "$LOG/corpus.log" 2>/dev/null || true
  echo "--- weights"; du -sh "$CKPT/$STEP" 2>/dev/null || true; tail -n 2 "$LOG/weights.log" 2>/dev/null || true
  echo "--- venvs";   tail -n 3 "$LOG/venvs.log" 2>/dev/null || true
  echo "--- search";  tail -n 3 "$LOG/serve_search.log" 2>/dev/null || true
  echo "--- vllm";    tail -n 3 "$LOG/vllm_$ARM.log" 2>/dev/null || true
  echo "--- gpu";     nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
  ;;
*) echo "unknown stage $stage"; exit 2 ;;
esac
