# SFT training — Qwen3-VL-8B-Instruct on the QC-kept teacher pairs (verl)

Consumes the SFT pipeline's own artifacts, adds nothing to them:

```
qc + manual drops ─> ICLR_Submission/split/sft_v1/sft_train.jsonl / sft_val.jsonl
        │                (the LANDED split — already filtered; qc_manifest.json
        │                 beside it is provenance, not an input here)
        ▼
build_verl_sft_dataset.py                  (this dir)
        -> sft_train.parquet / sft_val.parquet / dataset_manifest.json
           schema verl_sft_dataset/v2: messages content are STRINGS with one
           leading <image> placeholder per image; the images COLUMN carries
           {"bytes", "max_pixels"} dicts (self-contained parquet — nothing to
           rsync, no path translation). This is the shape verl >= 0.8's
           MultiTurnSFTDataset consumes; Qwen part-lists are NOT accepted.
        ▼
run_sft_qwen3vl.sh                         torchrun -m verl.trainer.sft_trainer
        -> SFT_i checkpoint per pipeline seed (k=3: 20260814/15/16)
        ▼
python -m verl.model_merger merge ...      (sharded ckpt -> HF + lora_adapter/)
merge_lora.py --adapter .../lora_adapter   (ACTUALLY merges; see its docstring —
        -> merged full dir for RL_i         the model_merger "full model" is
                                            base-only for LoRA runs)
```

**Loss:** token-level causal cross-entropy (next-token NLL), computed on
ASSISTANT tokens only — prompt text and image tokens carry loss-mask 0
(MultiTurnSFTDataset builds the mask per role and masks the generation
prompt). No auxiliary terms. The field's key concern — keeping
ENVIRONMENT-generated tokens out of the loss (Search-R1, ReTool) — is
satisfied BY CONSTRUCTION: each sample is one (state → action) pair, so every
patient reply, observation, search result and gate output sits on the prompt
side. The RL stage inherits the same property structurally.

**verl compat:** written against UPSTREAM verl v0.9.0 (`verl.trainer.
sft_trainer`, engine-based). `verl.trainer.fsdp_sft_trainer` and its config
keys are GONE from v0.8+ — do not resurrect them. One upstream bug needs the
in-place patch in `../verl_integration/PATCHES.md` (§Patch S1): the SFT
collator crashes on micro-batches mixing image and text-only rows, and 93% of
our pairs are text-only. flash-attn 2 is REQUIRED (the mixed-modal lane packs
sequences via varlen attention); the 2.8.3 cu12/torch2.8 wheel runs on
sm_120 (RTX 5090 / RTX PRO Blackwell) — verified, no source build.

**GPU-verified 2026-08-19** (RTX PRO 4500 32GB, $0.31/h vast.ai, verl v0.9.0,
transformers 4.57.1, canary = 48 train / 8 val real pairs including the
11-image and longest-text pairs):

- dataset probe: image-pad tokens == image_grid_thw exactly; loss-masked
  span decodes to the assistant reply alone; max real seq 6,275 tok
- 10 LoRA steps (r16 α32 all-linear, bf16 base): train/loss 1.99 → 1.22,
  val/loss 1.391 → 1.314, peak 29.6/32 GB at MAX_TOKEN_LEN=12800
- checkpoint → model_merger → adapter merge → weight-diff vs base ≠ 0

Single-GPU / small-VRAM runs need `MODEL_DTYPE=bf16` (the fp32-master
default is 32 GB of weights before the first activation; on the 8-GPU run
the masters shard and the default is correct).

**Hyperparams** (frozen across seeds after seed-1 selection): LoRA lane
(default) r=16 α=32 lr 1e-4 all-linear; full-FT lane LORA_RANK=0 LR=1e-5.
3 epochs ceiling, global batch 64, max_length 24576 with `truncation=error`
(a truncating pair is a data problem), grad ckpt on. Per-image token cap
rides INSIDE the parquet (`max_pixels` ≈ 1M px ≈ ~1k tokens/image on
Qwen3-VL); there is no working env-var image cap — do not rely on
`QWEN_VL_MAX_PIXELS`.

**CROP STATUS (2026-08-19): the current teacher pairs serve WHOLE figures.**
All 2,200 collected episodes ran with no `panel_assets` in budgets, so every
RareArena image in sft_v1 is the composite plate — while the eval harness now
pins `--panel-policy crops_only`. The builder prints this census on every
build and `--require-crops` turns it fatal. Training on crops needs a
RE-COLLECTION under panel serving (the response text and gate turns are
conditioned on what the teacher saw; swapping pixels under a whole-figure
transcript is not faithful data). Until then this trains a
whole-figure student graded on cropped evidence — a known, deliberate
mismatch to be resolved by re-collection, not by path rewriting.

**ICLR figure pipeline (2026-08-21):** the tee'd console log is the plot
source — nothing extra to install on the training box. The launcher also
drops `$OUT/run_env.txt` (GPU, package pins, parquet sha1s, hyperparams) for
the reproducibility appendix. The figure code lives OUTSIDE this training
dir (Amber 2026-08-21) at `ICLR_Submission/script/figures/`:

```
python ICLR_Submission/script/figures/parse_sft_log.py <OUT>.log \
    --out-dir <OUT> --label seed1
python ICLR_Submission/script/figures/plot_sft_training.py \
    --run seed1=<OUT1> --run seed2=<OUT2> --run seed3=<OUT3> [--with-lr] \
    --out figures/sft_training_curves      # .pdf (paper) + .png (300dpi)
```

Fixture-tested end-to-end 2026-08-21 (3 synthetic seed logs in the exact
console format -> CSVs -> figure).

Test: `python tests/test_sft_training_build.py` (from Long-Horizon).
