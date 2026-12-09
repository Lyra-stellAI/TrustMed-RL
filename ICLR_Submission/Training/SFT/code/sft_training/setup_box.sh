#!/usr/bin/env bash
# One-shot environment setup for the SFT box (verified 2026-08-21, RTX PRO
# 4500 / vast.ai, image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel).
#
#   bash setup_box.sh          # installs deps + applies Patch S1 + probes
#
# INSTALL ORDER IS LOAD-BEARING: verl 0.9.0's metadata pins transformers
# >=5.5.3, but the VERIFIED stack is transformers 4.57.1 — install verl
# first, then force the downgrade (pip prints a resolver warning; that is
# expected and correct). uvicorn/fastapi/ray are undeclared verl runtime
# imports — without them the trainer dies at startup.
set -euo pipefail

pip install verl==0.9.0
pip install transformers==4.57.1 qwen-vl-utils peft uvicorn fastapi ray

# flash-attn is REQUIRED (the rmpad/varlen packing lane). The prebuilt wheel
# covers cu12/torch2.8/py311 up to consumer Blackwell (sm_120, verified). On
# B300 (sm_103) try the wheel first; if the import probe below fails, build:
#   FLASH_ATTN_CUDA_ARCHS=103 pip install flash-attn==2.8.3 --no-build-isolation
pip install \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl" \
  || pip install flash-attn==2.8.3 --no-build-isolation

# ---- Patch S1 (verl_integration/PATCHES.md §S1): the SFT collator probes
# batch[0] for every key, so a micro-batch whose FIRST row is text-only
# crashes on the union's multi_modal keys. Only the probe is wrong.
python - <<'EOF'
import pathlib, verl
p = pathlib.Path(verl.__file__).parent / "utils" / "dataset" / "dataset_utils.py"
t = p.read_text()
old = """        for key in tensor_keys:
            if isinstance(batch[0][key], torch.Tensor):"""
new = """        for key in tensor_keys:
            probe = next(item[key] for item in batch if key in item)
            if isinstance(probe, torch.Tensor):"""
if "probe = next(" in t:
    print("Patch S1: already applied")
elif old in t:
    p.write_text(t.replace(old, new))
    print("Patch S1: applied ->", p)
else:
    raise SystemExit("Patch S1 ANCHOR MISS — verl version drifted; see "
                     "verl_integration/PATCHES.md §S1 and apply by hand")
EOF

# ---- probes: fail HERE, not 10 minutes into a run --------------------------
python - <<'EOF'
import flash_attn, torch, transformers, verl
print("torch", torch.__version__, "| cuda ok:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0))
print("verl 0.9.0 | transformers", transformers.__version__,
      "| flash-attn", flash_attn.__version__)
assert transformers.__version__ == "4.57.1", "transformers pin lost"
EOF

echo "setup complete. Canary next:"
echo "  DATA=<dir with sft_train.parquet/sft_val.parquet> OUT=/workspace/ckpts/canary \\"
echo "  NGPU=1 MODEL_DTYPE=bf16 MAX_TOKEN_LEN=8192 bash run_sft_qwen3vl.sh --canary"
echo "assert in the log: train/loss falling, val/loss printed, checkpoint under \$OUT."
