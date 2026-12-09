#!/usr/bin/env bash
# Fresh Vast box (pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime image, 2x H100) -> the OOD legacy-pass chain.
# Builds /workspace/vllm027 (uv venv, python 3.12, vLLM 0.27.1 + runner + search deps), unpacks the host bundle from
# /workspace/upload (eval_code.tgz search_pkg.tgz search_local_corpus.tgz nejm_images.tgz *_profiles.jsonl env.txt
# hf_token.txt run_arms.sh bigarms.sh), then hands over to bigarms.sh (corpus pull, search server, RL pair, big arms).
#   nohup bash /workspace/upload/bootstrap_new.sh > /workspace/bootstrap.log 2>&1 &
set -uo pipefail
CODE=/workspace/gate_replay/TrustMed-RL
UP=/workspace/upload
VENV="${VENV:-/workspace/vllm027}"          # box 52540164: VENV=/workspace/vllm312 (its vllm027 is python 3.11, vLLM fails there)
export HF_HOME=/workspace/hf
log(){ echo "[$(date +%T)] $*"; }
mkdir -p $CODE/Eval $CODE/GRPO /workspace/replay_logs $HF_HOME
apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq curl git tar >/dev/null 2>&1 || true

log "1. venv (uv, python 3.12, vLLM 0.27.1)"
if [ ! -x $VENV/bin/vllm ]; then
  command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; export PATH=$HOME/.local/bin:$PATH; }
  export PATH=$HOME/.local/bin:$PATH
  uv venv $VENV --python 3.12 >/dev/null 2>&1
  uv pip install --python $VENV/bin/python "vllm==0.27.1" hf_transfer "huggingface_hub[cli]" python-dotenv pandas openai requests tqdm \
      faiss-cpu bm25s numba fastapi uvicorn sentence-transformers > /workspace/replay_logs/venv_setup.log 2>&1 \
    || { log "venv install FAILED"; tail -5 /workspace/replay_logs/venv_setup.log; exit 1; }
fi
$VENV/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda)"

log "2. code + data"
tar -xzf $UP/eval_code.tgz -C $CODE/Eval/
[ -f $UP/eval_code_extra.tgz ] && tar -xzf $UP/eval_code_extra.tgz -C $CODE/Eval/   # osce_taxonomy (lexicons, ontology_map), search, notation_probe, physician_review
tar -xzf $UP/search_pkg.tgz -C $CODE/
tar -xzf $UP/search_local_corpus.tgz -C $CODE/
mkdir -p $CODE/Eval/data/ood $CODE/Eval/images_ood
cp $UP/medqa_profiles.jsonl $UP/nejm_profiles.jsonl $CODE/Eval/data/ood/
tar -xzf $UP/nejm_images.tgz -C $CODE/Eval/images_ood/
grep -rl $'\r' $CODE/Eval/code $CODE/GRPO/search --include='*.sh' --include='*.py' 2>/dev/null | xargs -r sed -i 's/\r$//'
sed -i 's/\r$//' $UP/*.sh $UP/env.txt $UP/hf_token.txt 2>/dev/null
cp $UP/env.txt $CODE/Eval/.env
mkdir -p ~/.cache/huggingface && cp $UP/hf_token.txt ~/.cache/huggingface/token && chmod 600 ~/.cache/huggingface/token
cp $UP/hf_token.txt $HF_HOME/token && chmod 600 $HF_HOME/token
cp $UP/run_arms.sh $UP/run_arms2.sh
log "   nejm figures: $(find $CODE/Eval/images_ood/nejm -type f | wc -l)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
df -h /workspace | tail -1

[ "${NO_HANDOVER:-0}" = 1 ] && { log "bootstrap done (no handover)"; exit 0; }
log "3. handing over to bigarms.sh"
cd $UP && exec bash bigarms.sh
