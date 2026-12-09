# B200 / B300 (Blackwell, sm_100 / sm_103) — launch notes

2026-09-01. ADDITIVE ONLY: nothing here changes A100/H100/H200 behavior. Existing launchers
run Blackwell with LAUNCH-TIME ENV ONLY — no script edits.

## What already works
- torch 2.8.0+cu128: ships sm_100 kernels.
- vLLM 0.11.0 (fork-pinned): Blackwell-supported; auto-selects its attention backend.
- setup_rl_box.sh: arch-dispatched flash-attn (2026-09-01) — on cc >= 10 it source-builds
  flash-attn 2.8.3 for sm100/120 only (TORCH_CUDA_ARCH_LIST="10.0;12.0", MAX_JOBS=nproc,
  ~12-18 min on 100+-core hosts). On failure it WARNs and the run falls back (below).

## Launch env (on top of the normal recipe)
    NGPU=8
    PPO_MICRO=3            # 192GB: micro 3 safe start; try 9 after a 1-step smoke
                           # (mini 72 on 8 GPUs = 9/rank: divisors {1,3,9})
    GPU_MEM_UTIL=0.50      # 192GB -> ~96G vLLM envelope, ample KV + fp32 shards
    MAX_PROMPT_LEN=15360   # same as Hopper round-2
    # ONLY if setup WARNed that the sm100 flash-attn build failed:
    REMOVE_PADDING=False   # run_rl.sh:399 forwards it; padded PPO path -- validated by the
                           # 2-step smoke, NOT assumed (P14a evidence covers the unpadded path)

## Validation gate before any paid run (codex-corrected 2026-09-01)
1. `python3 -c "import flash_attn"` MUST succeed either way (the fork imports
   flash_attn.bert_padding at actor import regardless of use_remove_padding); if setup
   WARNed that the sm100 build failed, the sm80/90 wheel is installed for importability --
   launch with REMOVE_PADDING=False.
2. `python3 tools/oom_probe.py` at PPO_MICRO=9, MAX_PROMPT_LEN=15360 -- the hard-bound
   probe (max-length rows, two updates, resident Adam state). GPU_MEM_UTIL only sizes
   vLLM; the probe is what bounds FSDP activations + fp32 shards at micro 9.
3. 2-step live smoke with the SMOKE pair (tasks_smoke_v1 + schedule_smoke_search_v2:
   16 tasks x 9 = mini 144 -> 18/rank on 8 GPUs; micro 9 divides 18): TOTAL_STEPS=2,
   assert both steps complete, actor/kl_loss finite, a mixed text/image batch updates.
   (The canary schedule has 4-step chunks and rejects TOTAL_STEPS=1/2 -- do not use it
   for the smoke; canary mini is 72 -> 9/rank.)
4. Record compute_cap + step timing. B300 (sm_103): runs the generic sm100 cubins via
   NVIDIA same-major compatibility -- cu128 nvcc has NO sm_103 target, so do NOT extend
   the arch list on this image; native sm_103 needs a cu129+ image (new bring-up).

## Expected economics (est., unvalidated until the smoke)
- ~5.5-6 min/step (vs 12.5 on 8xH100, ~9 on 8xH200) -> 20-step canary ~4 h.
- 256-step full run: ~26-28 h of steps vs ~55 h on 8xH200-class — recheck $/h at rent time.

## Consolidation — 2026-09-01, gpt-5.6-sol @ xhigh. Verdict: CRITICAL (8 findings, all folded)

| # | Finding | Resolution |
|---|---------|-----------|
| 1 | TORCH_CUDA_ARCH_LIST is not flash-attn's build knob; cached-wheel hook can skip the sm100 build | fixed: FLASH_ATTENTION_FORCE_BUILD=TRUE + FLASH_ATTN_CUDA_ARCHS="100;120" in setup_rl_box.sh |
| 2 | REMOVE_PADDING=False cannot survive an ABSENT flash-attn (fork imports bert_padding unconditionally, dp_actor.py:39) | fixed: Blackwell build-failure fallback installs the sm80/90 wheel for importability + WARN to launch REMOVE_PADDING=False |
| 3 | 1-step gate recipe invalid (canary schedule rejects TOTAL_STEPS=1; smoke schedule is mini-144) | fixed: gate rewritten -- oom_probe + 2-step smoke on the smoke pair (18/rank, micro 9 divides) |
| 4 | B300 via arch-list 10.3 impossible on cu128 (nvcc has no sm_103) | fixed: B300 documented as same-major sm100 cubin compatibility; native 103 = cu129+ image |
| 5 | Stochastic 1-step canary cannot establish micro-9 memory feasibility | fixed: tools/oom_probe.py (hard-bound) mandated before launch |
| 6 | --only-binary silently changed legacy sm80/90 resolution | fixed: original 2.7.4.post1/cp311 lines restored VERBATIM; cp-matched 2.8.3 wheel appended as last fallback only; nvcc-kill ops note |
| 7 | P22 timing silently lost on forks already carrying old P10 (marker-only idempotence) | fixed: P22d optional retrofit edit (applies on old-P10 forks, skips on fresh; tested both) |
| 8 | "correctness-identical" padded-path claim unsupported by P14a evidence | fixed: language softened; padded path validated by the 2-step smoke |

Unverified (carried, gated by the box smoke): sm100 wheel cubin contents; vLLM/torch backend
selection on the exact driver; B300 extension coverage; micro-9 fit + step economics; build time.

Status: CONSOLIDATED
