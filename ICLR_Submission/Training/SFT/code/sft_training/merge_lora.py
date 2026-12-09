"""Merge the selected LoRA SFT adapter into full weights for the RL handoff.

    python sft_training/merge_lora.py \
        --base Qwen/Qwen3-VL-8B-Instruct \
        --adapter /workspace/ckpts/sft_qwen3vl_seed1/global_step_XXX \
        --out /workspace/ckpts/sft_qwen3vl_seed1_merged

verl-agent's RL actor is full-param FSDP, so RL_i consumes a MERGED full
checkpoint dir (run_sp_consult_gigpo_scalinginter.sh SFT_CKPT), never an
adapter. Saves model + processor + tokenizer so vLLM can serve it directly.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = getattr(torch, a.dtype)
    model = AutoModelForImageTextToText.from_pretrained(
        a.base, torch_dtype=dtype, trust_remote_code=True)
    model = PeftModel.from_pretrained(model, str(a.adapter))
    model = model.merge_and_unload()
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True)
    AutoProcessor.from_pretrained(
        a.base, trust_remote_code=True).save_pretrained(a.out)
    print(f"merged -> {a.out}")


if __name__ == "__main__":
    main()
