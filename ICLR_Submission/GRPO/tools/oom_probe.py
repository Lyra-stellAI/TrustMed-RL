"""Synthetic worst-case PPO update on the FSDP actor -- the hard OOM bound for PPO_MICRO.

Runs the fork's own ``DataParallelPPOActor.update_policy`` (same FSDP wrap, mixed precision,
gradient checkpointing, remove-padding path and loss as ``run_rl.sh``) on ``rows_per_gpu`` rows
that are ALL padded to ``max_prompt + max_response`` tokens with ``images`` images each -- the
longest micro-batch the trainer can ever build.  Two updates are timed so Adam states are
resident on the second one.  Exit code 2 = CUDA OOM (the losing rank prints it).

    torchrun --nproc_per_node 8 tools/oom_probe.py --model /workspace/ckpts/sft8b --micro 6

rows_per_gpu = ppo_mini_batch_size / world (144 / 8 = 18 for the full run); ``micro`` must divide it.
``--reserve-gb`` pre-allocates a dummy block to stand in for anything else resident on the card.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf


def log(rank: int, msg: str) -> None:
    if rank == 0:
        print(f"[probe] {msg}", flush=True)


def build_actor(a, rank: int, world: int, dev: int):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
    from transformers import AutoConfig, AutoModelForVision2Seq

    from verl.models.transformers.monkey_patch import apply_monkey_patch
    from verl.utils.fsdp_utils import get_fsdp_wrap_policy, get_init_weight_context_manager, init_fn
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    mesh = init_device_mesh("cuda", mesh_shape=(world,), mesh_dim_names=["fsdp"])
    cfg = AutoConfig.from_pretrained(a.model, attn_implementation="flash_attention_2")
    init_ctx = get_init_weight_context_manager(use_meta_tensor=not cfg.tie_word_embeddings, mesh=mesh)
    t0 = time.time()
    with init_ctx():
        model = AutoModelForVision2Seq.from_pretrained(a.model, torch_dtype=torch.float32, config=cfg)
        try:
            apply_monkey_patch(model=model, use_remove_padding=True, ulysses_sp_size=1,
                               use_fused_kernels=False, fused_kernels_backend=None)
        except TypeError:  # older signature
            apply_monkey_patch(model=model, use_remove_padding=True, ulysses_sp_size=1)
        model.to(torch.float32)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    log(rank, f"model built on {'meta' if rank else 'cpu'} in {time.time() - t0:.0f}s")
    wrap = get_fsdp_wrap_policy(module=model, config=OmegaConf.create({"min_num_params": 0}), is_lora=False)
    fsdp = FSDP(
        model,
        cpu_offload=None,
        param_init_fn=init_fn,
        use_orig_params=False,
        auto_wrap_policy=wrap,
        device_id=dev,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32),
        sync_module_states=True,
        device_mesh=mesh,
        forward_prefetch=False,
    )
    opt = torch.optim.AdamW(fsdp.parameters(), lr=1e-6, betas=(0.9, 0.999), weight_decay=0.01)
    actor_cfg = OmegaConf.create({
        "strategy": "fsdp",
        "ppo_mini_batch_size": a.rows_per_gpu,          # already normalised per GPU (144 / world)
        "ppo_micro_batch_size": None,
        "ppo_micro_batch_size_per_gpu": a.micro,
        "use_dynamic_bsz": False,
        "ppo_max_token_len_per_gpu": 16384,
        "grad_clip": 1.0,
        "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.28, "clip_ratio_c": 3.0,
        "loss_agg_mode": "token-mean",
        "entropy_coeff": a.entropy_coeff,
        "use_invalid_action_penalty": False, "invalid_action_penalty_coef": 0.1,
        "use_kl_loss": True, "kl_loss_coef": 0.01, "kl_loss_type": "low_var_kl",
        "use_torch_compile": True,
        "ppo_epochs": 1, "shuffle": False,
        "ulysses_sequence_parallel_size": 1,
        "policy_loss": {"loss_mode": "vanilla"},
        "use_remove_padding": True, "use_fused_kernels": False,
        "optim": {"lr": 1e-6, "weight_decay": 0.01},
        "fsdp_config": {"param_offload": False, "optimizer_offload": False, "fsdp_size": -1, "wrap_policy": {"min_num_params": 0}},
        "checkpoint": {"contents": ["model", "optimizer", "extra"]},
    })
    return DataParallelPPOActor(config=actor_cfg, actor_module=fsdp, actor_optimizer=opt), cfg


def build_batch(a, cfg, rank: int, mm_device: str):
    """One synthetic row (prompt = text + images + text, response = text), repeated rows_per_gpu times."""
    from PIL import Image
    from tensordict import TensorDict
    from transformers import AutoProcessor

    from verl import DataProto

    processor = AutoProcessor.from_pretrained(a.model)
    tok = processor.tokenizer
    rng = np.random.default_rng(1234 + rank)

    def tid(name, attr):
        v = getattr(cfg, attr, None)
        return int(v) if v is not None else int(tok.convert_tokens_to_ids(name))

    vs, ve, ipad = tid("<|vision_start|>", "vision_start_token_id"), tid("<|vision_end|>", "vision_end_token_id"), tid("<|image_pad|>", "image_token_id")

    image_inputs, grid, img_tok = None, None, []
    if a.images > 0:
        ip = processor.image_processor
        imgs = [Image.fromarray(rng.integers(0, 255, (a.image_side, a.image_side, 3), dtype=np.uint8)) for _ in range(a.images)]
        image_inputs = ip(imgs, return_tensors="pt")
        grid = image_inputs["image_grid_thw"]
        merge = int(ip.merge_size) ** 2
        img_tok = [int(g.prod().item() // merge) for g in grid]

    vis = []
    for n in img_tok:
        vis += [vs] + [ipad] * n + [ve]
    n_text = a.prompt_len - len(vis)
    if n_text < 16:
        raise SystemExit(f"{a.images} images x {img_tok[0] if img_tok else 0} tokens do not fit in prompt_len {a.prompt_len}")
    lo, hi = 1000, 20000  # plain text ids, away from the special tokens
    seq = rng.integers(lo, hi, n_text // 2).tolist() + vis + rng.integers(lo, hi, n_text - n_text // 2).tolist()
    resp = rng.integers(lo, hi, a.resp_len).tolist()
    ids = torch.tensor(seq + resp, dtype=torch.long)
    L = ids.numel()
    attn = torch.ones(L, dtype=torch.long)

    if a.images > 0:
        try:
            from verl.models.transformers.qwen3_vl import get_rope_index
        except ImportError:
            from verl.models.transformers.qwen2_vl import get_rope_index
        vis_pos = get_rope_index(processor, input_ids=ids, image_grid_thw=grid, attention_mask=attn)  # (3, L)
        text_pos = torch.arange(L, dtype=torch.long).unsqueeze(0)
        pos = torch.cat((text_pos, vis_pos), dim=0)  # (4, L) -- the fork's mrope layout
    else:
        pos = torch.arange(L, dtype=torch.long).unsqueeze(0).repeat(4, 1)

    B = a.rows_per_gpu
    td = TensorDict({
        "input_ids": ids.unsqueeze(0).repeat(B, 1),
        "attention_mask": attn.unsqueeze(0).repeat(B, 1),
        "position_ids": pos.unsqueeze(0).repeat(B, 1, 1),
        "responses": ids[-a.resp_len:].unsqueeze(0).repeat(B, 1),
        "old_log_probs": torch.full((B, a.resp_len), -1.0),
        "ref_log_prob": torch.full((B, a.resp_len), -1.2),
        "advantages": torch.randn(B, a.resp_len),
    }, batch_size=[B])
    mm = np.empty(B, dtype=object)
    for i in range(B):
        mm[i] = ({k: v.clone().to(mm_device) for k, v in image_inputs.items()} if image_inputs is not None else {})
    data = DataProto(batch=td, non_tensor_batch={"multi_modal_inputs": mm}, meta_info={"temperature": 1.0, "multi_turn": False})
    info = {"seq_len": int(L), "image_tokens_per_row": int(sum(img_tok)), "images": a.images, "image_side": a.image_side,
            "tokens_per_micro_batch": int(L * a.micro), "pixel_values_mb_per_row": (float(image_inputs["pixel_values"].numel() * image_inputs["pixel_values"].element_size()) / 2**20 if image_inputs is not None else 0.0)}
    return data, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--micro", type=int, required=True)
    ap.add_argument("--rows-per-gpu", type=int, default=18)
    ap.add_argument("--prompt-len", type=int, default=12288)
    ap.add_argument("--resp-len", type=int, default=1024)
    ap.add_argument("--images", type=int, default=8)
    ap.add_argument("--image-side", type=int, default=1024)
    ap.add_argument("--entropy-coeff", type=float, default=0.0)
    ap.add_argument("--updates", type=int, default=2)
    ap.add_argument("--reserve-gb", type=float, default=0.0)
    ap.add_argument("--mm-device", default="cpu", choices=["cpu", "cuda"], help="where the per-row pixel tensors live before the forward (the fork keeps them where the dataset left them)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.rows_per_gpu % a.micro:
        raise SystemExit(f"micro {a.micro} must divide rows_per_gpu {a.rows_per_gpu}")

    dist.init_process_group("nccl", timeout=timedelta(seconds=900))
    rank, world = dist.get_rank(), dist.get_world_size()
    dev = rank % torch.cuda.device_count()
    torch.cuda.set_device(dev)
    reserve = None
    if a.reserve_gb > 0:
        reserve = torch.empty(int(a.reserve_gb * 2**30), dtype=torch.uint8, device="cuda")
    total_gb = torch.cuda.get_device_properties(dev).total_memory / 2**30
    log(rank, f"world {world} | micro {a.micro} | rows/GPU {a.rows_per_gpu} | prompt {a.prompt_len} + resp {a.resp_len} | images {a.images}@{a.image_side}px | card {total_gb:.0f} GB | reserve {a.reserve_gb} GB")

    actor, cfg = build_actor(a, rank, world, dev)
    torch.cuda.synchronize()
    after_model = torch.cuda.memory_allocated() / 2**30
    log(rank, f"FSDP actor resident: {after_model:.1f} GB/rank (fp32 shard)")
    data, info = build_batch(a, cfg, rank, a.mm_device)
    log(rank, f"batch: {info}")

    results = []
    try:
        for i in range(a.updates):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.time()
            metrics = actor.update_policy(data)
            torch.cuda.synchronize()
            dt = time.time() - t0
            m = {k: (float(np.mean(v)) if isinstance(v, list) else float(v)) for k, v in metrics.items()}
            results.append({"update": i, "seconds": dt, "peak_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
                            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2**30, "pg_loss": m.get("actor/pg_loss"),
                            "kl_loss": m.get("actor/kl_loss"), "grad_norm": m.get("actor/grad_norm")})
            log(rank, f"update {i}: {dt:.1f}s | peak alloc {results[-1]['peak_alloc_gb']:.1f} GB | reserved {results[-1]['peak_reserved_gb']:.1f} GB | pg {m.get('actor/pg_loss')} kl {m.get('actor/kl_loss')} gn {m.get('actor/grad_norm')}")
    except torch.cuda.OutOfMemoryError as e:  # noqa: PERF203
        print(f"[probe] rank {rank} OOM at micro {a.micro}: {str(e)[:400]}", flush=True)
        os._exit(2)

    gathered = [None] * world
    dist.all_gather_object(gathered, {"rank": rank, "results": results, "resident_gb": after_model})
    if rank == 0:
        peak = max(r["peak_alloc_gb"] for g in gathered for r in g["results"])
        peak_res = max(r["peak_reserved_gb"] for g in gathered for r in g["results"])
        secs = [r["seconds"] for g in gathered for r in g["results"] if r["update"] == a.updates - 1]
        nan = any((r["grad_norm"] is None or not np.isfinite(r["grad_norm"])) for g in gathered for r in g["results"])
        summary = {"micro": a.micro, "rows_per_gpu": a.rows_per_gpu, "world": world, "card_gb": total_gb, "reserve_gb": a.reserve_gb,
                   "batch": info, "peak_alloc_gb_max_rank": peak, "peak_reserved_gb_max_rank": peak_res,
                   "headroom_gb": total_gb - peak_res, "seconds_per_update_last": max(secs), "nonfinite_grad": nan, "ranks": gathered}
        print("[probe] SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "ranks"}), flush=True)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=1)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
