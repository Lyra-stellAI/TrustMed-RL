#!/usr/bin/env bash
# SFT of Qwen/Qwen3-VL-8B-Instruct on the QC-kept teacher pairs, via verl's
# engine-based SFT trainer (upstream verl >= 0.9; SFT_i checkpoints feed RL_i
# later — the RL stage uses the verl-agent fork, the SFT stage does not).
#
# LOSS: token-level causal cross-entropy on ASSISTANT tokens only. That is
# what verl's MultiTurnSFTDataset builds (loss_mask = 1 on assistant turns,
# 0 elsewhere, generation-prompt prefix masked) and the engine reduces. No
# auxiliary terms. Each parquet row is one (state -> action) pair, so every
# patient reply / observation / search result / gate output sits on the
# prompt side of the mask BY CONSTRUCTION (Search-R1 / ReTool discipline).
#
# k = 3 pipeline seeds (master plan): SEED_IDX in {1,2,3} -> 20260814/15/16.
# Seed varies data order + init RNG; data/hparams identical across seeds
# (hparams selected once on seed 1, frozen for 2 and 3).
#
# ========================== TRAINER COMPAT ================================
# Written against verl v0.9.0 (verl.trainer.sft_trainer + MultiTurnSFTDataset
# + hf_model config). THE OLD MODULE IS GONE: verl.trainer.fsdp_sft_trainer
# and its keys (data.multiturn.enable, model.partial_pretrain) do not exist
# in v0.8+ — this script was rewritten 2026-08-19 accordingly. VLM SFT is
# CI-covered upstream (e2e_sft_vlm.yml runs Qwen3-VL via this exact
# trainer). Canary before a real run:
#   bash run_sft_qwen3vl.sh --canary        # 10 steps + val
# then assert in the log: (a) nonzero image tokens / pixel_values in batches,
# (b) train/loss finite and falling, (c) no truncation error, (d) a
# checkpoint lands under $OUT.
# ==========================================================================
set -euo pipefail

SEED_IDX="${SEED_IDX:-1}"
case "$SEED_IDX" in
  1) SEED=20260814 ;; 2) SEED=20260815 ;; 3) SEED=20260816 ;;
  *) echo "SEED_IDX must be 1..3"; exit 1 ;;
esac

DATA="${DATA:-/workspace/TrustMed-RL/Long-Horizon/results/sft_full_v1/export/verl}"
MODEL="${MODEL:-Qwen/Qwen3-VL-8B-Instruct}"
OUT="${OUT:-/workspace/ckpts/sft_qwen3vl_seed${SEED_IDX}}"
NGPU="${NGPU:-8}"

# Sequence budget. PER SAMPLE = one policy call: each pair's prompt already
# CONTAINS the accumulated episode, so the budget fits the worst single
# round, never a sum over rounds. The builder's dataset_manifest.json reports
# approx_tokens_max_with_images (text/3.5 + n_images * ~980 tok at the 1M-px
# cap; the corpus has pairs carrying up to 11 images ~ 17k tok total), and
# data.truncation=error makes an overflow fatal ON PURPOSE — a truncating
# pair is a data problem (menus + reasoning must survive intact). 24576
# clears the measured max with headroom. Image-token caps ride INSIDE the
# parquet (per-image max_pixels — qwen_vl_utils has no working env cap), so
# the data, not the launcher, owns them.
MAX_LEN="${MAX_LEN:-24576}"

STEPS_ARGS=()
if [[ "${1:-}" == "--canary" ]]; then
  STEPS_ARGS+=("trainer.total_training_steps=10" "trainer.test_freq=5")
fi

mkdir -p "$OUT"
# ---- provenance snapshot for the paper (reproducibility appendix) ----------
{ echo "date: $(date -u +%FT%TZ)"; echo "host: $(hostname)";
  echo "seed_idx: $SEED_IDX seed: $SEED epochs: ${EPOCHS:-3} lr: ${LR:-1e-4}"
  echo "lora_rank: ${LORA_RANK:-16} max_len: $MAX_LEN"
  echo "max_token_len: ${MAX_TOKEN_LEN:-25600} ngpu: $NGPU"
  nvidia-smi --query-gpu=name,memory.total,driver_version \
    --format=csv,noheader 2>/dev/null
  pip list 2>/dev/null | grep -Ei 'verl|transformers|^torch |flash|peft|qwen'
  sha1sum "$DATA/sft_train.parquet" "$DATA/sft_val.parquet" 2>/dev/null
} > "$OUT/run_env.txt" || true
# The tee'd log below is the PLOT SOURCE for the ICLR training-curve figure:
#   python parse_sft_log.py "$OUT.log" --out-dir "$OUT" --label seed$SEED_IDX
#   python plot_sft_training.py --run seed$SEED_IDX="$OUT" ...
torchrun --standalone --nnodes=1 --nproc_per_node="$NGPU" \
  -m verl.trainer.sft_trainer \
  data.train_files="$DATA/sft_train.parquet" \
  data.val_files="$DATA/sft_val.parquet" \
  data.messages_key=messages \
  data.max_length="$MAX_LEN" \
  data.truncation=error \
  data.pad_mode=no_padding \
  data.use_dynamic_bsz=true \
  data.max_token_len_per_gpu="${MAX_TOKEN_LEN:-25600}" \
  data.train_batch_size="${GLOBAL_BS:-64}" \
  data.micro_batch_size_per_gpu="${MICRO_BS:-1}" \
  model.path="$MODEL" \
  model.trust_remote_code=true \
  model.enable_gradient_checkpointing=true \
  model.use_remove_padding="${USE_RMPAD:-true}" \
  model.lora_rank="${LORA_RANK:-16}" \
  model.lora_alpha="${LORA_ALPHA:-32}" \
  model.target_modules=all-linear \
  engine.model_dtype="${MODEL_DTYPE:-fp32}" \
  optim.lr="${LR:-1e-4}" \
  optim.lr_warmup_steps_ratio=0.03 \
  optim.clip_grad=1.0 \
  optim.lr_scheduler_type=cosine \
  trainer.total_epochs="${EPOCHS:-3}" \
  trainer.seed=$SEED \
  trainer.save_freq="${SAVE_FREQ:-250}" \
  trainer.test_freq="${TEST_FREQ:-50}" \
  trainer.default_local_dir="$OUT" \
  trainer.project_name=trustmed_sft \
  trainer.experiment_name="sft_qwen3vl_seed${SEED_IDX}" \
  trainer.logger='["console"]' \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node="$NGPU" \
  "${STEPS_ARGS[@]}" \
  2>&1 | tee -a "$OUT.log"

# Hyperparam anchors (fetched 2026-08-18):
# - DoctorAgent-RL (2505.19630): SFT 3 epochs, batch 64, 1k dialogues —
#   LoRA rank 8 @ lr 1e-4 (not comparable to full-FT lr).
# - ReTool (2504.11536): cold-start SFT 2 epochs, lr 1e-6 FULL-FT on 32B,
#   batch 512, max_length 16384.
# - HuatuoGPT-Vision (2406.19280): 1 epoch, lr 2e-5, LLaVA-1.5 recipe (8B VL).
# LoRA lane (default): r=16, alpha=32, lr 1e-4, all-linear. Full-FT lane:
# LORA_RANK=0 LR=1e-5 (mid-range for 8B; needs >= 8x80GB or offload).
# 3 epochs is the ceiling — per-epoch checkpoints + val-loss selection sweep
# 1/2/3 epochs for free (pick on seed 1, freeze for 2 and 3).
#
# Notes:
# - pad_mode=no_padding + use_dynamic_bsz + use_remove_padding=true is the
#   ONLY lane to use for this mixed image/text corpus: it is what upstream's
#   VLM SFT CI runs, and the alternative (pad_mode=right) batches through
#   torch default_collate, which cannot collate rows whose
#   multi_modal_inputs differ in shape or existence — a micro-batch mixing
#   an image pair with a text-only pair crashes it. Requires flash-attn 2
#   on the box (rmpad packs sequences via varlen attention).
# - trainer.seed exists in sft_trainer_engine.yaml (default 1); recorded per
#   run by the tee'd log + checkpoint config dump.
# - engine.model_dtype: fp32 (default) keeps fp32 MASTER weights — the right
#   call on the 8-GPU run (they shard to ~4GB/GPU) and an instant OOM on one
#   32GB card (8B fp32 = 32GB before a single activation). Single-GPU canary
#   or LoRA-on-small-VRAM: MODEL_DTYPE=bf16. Compute dtype is engine.dtype
#   (bf16) either way; with LoRA the adapters are what the optimizer states
#   cover, so bf16 base weights lose nothing the adapter could have kept.
# - Vision tower: LoRA all-linear targets language + merger linears; the ViT
#   stays frozen unless model.lora.type=vlm_lora says otherwise. Record the
#   trainable-parameter printout from the log in the run notes.
# - MERGE BEFORE RL: verl-agent's actor is full-param FSDP — after epoch
#   selection merge the adapter into full weights and hand RL_i the MERGED
#   dir via run_sp_consult_gigpo_scalinginter.sh SFT_CKPT (merge_lora.py;
#   verify the checkpoint layout the first time — engine checkpoints are
#   sharded under $OUT/global_step_*/).
