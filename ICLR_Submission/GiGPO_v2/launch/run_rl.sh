#!/usr/bin/env bash
# =============================================================================
# TrustMed-RL — unified RL launcher: GRPO(+KL) and GiGPO on sp_consult
# =============================================================================
# One script, two arms (ALGO=grpo|gigpo). Both train from the SAME SFT checkpoint
# with IDENTICAL hyperparameters. The ONLY difference is the advantage-estimator
# block in section 9: GRPO == GiGPO with the step-level (anchor) term removed
# (adv_estimator=grpo <=> gigpo with step_advantage_w -> 0; arXiv:2505.10978,
# "A^S = 0 naturally degrades to GRPO").
#
# Diagnosis reward (both arms): an LLM judge plus a guarded ontology floor, under
# the frozen rubric and its strict-entity addendum, binary at fused median >= 0.85
# against the Orphanet gold name. In v6 the diagnosis score is scaled by 0.90 + 0.10*C.
# When both tiers are obtainable, C = 0.75*D + 0.25*sqrt(M), where D and M are
# the acquired fractions of the defining and major evidence. A sole tier gets full weight.
# Cases without obtainable key evidence receive the base diagnosis score.
# Out-of-knowledge abstentions use the scheduled r_ook. Forfeits use FORFEIT_PENALTY.
# INTEGRITY_CHECK=0 (section 1b; the default of a fresh launch since 2026-12-07) runs
# the consultation WITHOUT the integrity check: no gate turn, no swapped study, no
# mismatch abstention, and neither the mismatch prices nor the blind cap on the matrix.
#
# KL: low_var_kl against the frozen SFT reference, coefficient KL_COEF, with
# use_kl_in_reward=False -- KL is an actor-loss term, never folded into the reward.
#
# Run from the verl-agent clone root after applying the fork patches (see
# PATCHES.md and core/verl_integration/); section 8 asserts the patch markers.
# =============================================================================
set -euo pipefail
# Config precedence: explicit env > TRAIN_CONFIG > script defaults below.
[[ -n "${TRAIN_CONFIG:-}" ]] && source "$TRAIN_CONFIG"

# ---- 0. arm ----------------------------------------------------------------
ALGO="${ALGO:-gigpo}"                          # gigpo | grpo
case "$ALGO" in gigpo|grpo) ;; *) echo "ALGO must be gigpo|grpo (got '$ALGO')"; exit 2 ;; esac

# ---- 1. pipeline seed (k=3: SFT_i -> RL_i) ---------------------------------
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/seed.sh"

# ---- 1b. integrity check ---------------------------------------------------
# 0 = the consultation WITHOUT the integrity check (Amber 2026-12-07: "drop integrity
# check, so it will be removed from reward function, RL environment, and anchor key"):
# returned figures ride the next workup prompt and a specialist may read them at once --
# no gate turn, no swapped study, no `abstention: mismatch`; the reward matrix carries no
# mismatch / blind-cap / waved-dx price; the default GiGPO step anchor is v8_nocheck; the pools
# hold no corrupt row (tools/pool_no_check.py). core/sp_consult.py Config.integrity_check
# and core/prompts_no_check.py are the env side.
# 1 = with the check: the contract of every run before 2026-12-07.
# A fresh launch defaults to 0. A RUN_DIR recorded with the check cannot be continued
# without it (the contract guard in section 10 says so before it compares anything
# else): pass INTEGRITY_CHECK=1 to resume one. A held-out evaluation inherits the run's
# value (launch/inherit_knobs.py; absent in launch_knobs.json = 1).
INTEGRITY_CHECK="${INTEGRITY_CHECK:-0}"
case "$INTEGRITY_CHECK" in 0|1) ;; *) echo "FATAL INTEGRITY_CHECK must be 0|1, got $INTEGRITY_CHECK"; exit 1 ;; esac
INTEGRITY_ARG=""                               # +env.sp_consult.integrity_check=false when off (section 6)

# ---- 2. policy + tree paths ------------------------------------------------
SFT_CKPT="${SFT_CKPT:?set SFT_CKPT to the seed-${SEED_IDX} SFT checkpoint dir (never the raw base)}"
# Every default resolves inside the GRPO folder; env vars still override. The only
# external mounts are ontology_local.db (place at GRPO/reward/) and the image trees
# IMAGES_DIR / PANEL_ASSETS_DIR.
GRPO_HOME="${GRPO_HOME:-$(dirname "$HERE")}"
LH="${SP_CONSULT_HOME:-$GRPO_HOME/core}"
RL_DIR="${RL_DIR:-$GRPO_HOME/data}"
RUN_TAG="${RUN_TAG:-${ALGO}_seed${SEED_IDX}}"
RUN_DIR="${RUN_DIR:-/workspace/runs/$RUN_TAG}"
source "$HERE/case_environment.sh"
PROFILES="${PROFILES:-$GRPO_HOME/data/profiles.parquet}"
IMAGES_DIR="${IMAGES_DIR:-/workspace/TrustMed-RL/Dataset/RareArena_images}"
export SP_CONSULT_HOME="$LH"
export TRUSTMED_EVAL_DIR="${TRUSTMED_EVAL_DIR:-$GRPO_HOME/reward}"
export TRUSTMED_ONTOLOGY_DB="${TRUSTMED_ONTOLOGY_DB:-$TRUSTMED_EVAL_DIR/ontology_local.db}"

# ---- 3. schedule / pool / curriculum ---------------------------------------
# No defaults: the pool and the schedule are the run's identity, so they are
# required. launch/run_full256.sh sources launch/configs/full256.env, which pins
# both (and their sha256 is stamped into launch_knobs.json).
POOL="${POOL:?set POOL (launch/configs/full256.env pins the run's pool)}"
SCHEDULE="${SCHEDULE:?set SCHEDULE (launch/configs/full256.env pins the run's schedule)}"
TOTAL_STEPS="${TOTAL_STEPS:-640}"              # MUST be a multiple of the schedule's chunk_steps
GROUP_N="${GROUP_N:-9}"                        # GiGPO/GRPO group = env.rollout.n (actor rollout.n stays 1)
BATCH_TASKS="${BATCH_TASKS:-16}"               # tasks/step = data.train_batch_size
VAL_TASKS_SET="${VAL_TASKS:-}"                  # remember whether the caller pinned the val batch size
VAL_TASKS="${VAL_TASKS:-64}"                   # data.val_batch_size
VAL_POOL="${VAL_POOL:-}"                        # PMCID-disjoint validation pool (tools/build_rl_pool.py).
                                                # VAL_ROWS = its row count; VAL_TASKS = rows per val batch
                                                # = concurrent val envs. envs.py asserts every batch is
                                                # full, so VAL_ROWS % VAL_TASKS must be 0.
if [[ -n "$VAL_POOL" ]]; then
  VAL_ROWS="$(grep -c . "$VAL_POOL")"
  if [[ -z "${VAL_TASKS_SET:-}" ]]; then
    if [[ "$INTEGRITY_CHECK" == "1" ]]; then
      # Not pinned, with the check: the rule every gated launch used -- 96 rows when that
      # divides the pool, else ONE batch of all its rows.
      (( VAL_ROWS % 96 == 0 )) && VAL_TASKS=96 || VAL_TASKS="$VAL_ROWS"
    else
      # Not pinned, without the check: the largest batch of at most 96 rows that divides
      # the pool (val_rows.val_batch_size: 120 rows -> 60, 310 -> 62; a pool of at most 96
      # rows is one batch). A pool that no batch of 32..96 rows divides stops the launch:
      # one batch of all its rows would be that many concurrent validation envs.
      VAL_TASKS="$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from val_rows import val_batch_size; print(val_batch_size(int(sys.argv[2])))' "$LH/verl_integration" "$VAL_ROWS")" \
        || { echo "FATAL $VAL_POOL: no validation batch for its $VAL_ROWS rows (error above); trim the pool (tools/pool_no_check.py --val) or pin VAL_TASKS"; exit 1; }
    fi
  fi
  (( VAL_ROWS % VAL_TASKS == 0 )) || { echo "FATAL VAL_ROWS=$VAL_ROWS not a multiple of VAL_TASKS=$VAL_TASKS"; exit 1; }
fi
# Validation every TEST_FREQ steps is a diagnostic (learning curves, collapse
# detection). RETAIN=1 keeps every saved checkpoint as merged bf16 weights under
# $RUN_DIR/retained/ (launch/retain_checkpoints.py) so a fallback always exists.
RETAIN="${RETAIN:-0}"
VAL_POOL_B="${VAL_POOL_B:-}"                    # provenance only: the confirmation pool used by VAL_ONLY launches
# VAL_ONLY=1: validate $SFT_CKPT on VAL_POOL once and exit (the fork returns from
# fit() after the initial validation when trainer.val_only is set). This is the
# val-B confirmation pass for a candidate checkpoint, whose merged weights are
# passed as SFT_CKPT.
VAL_ONLY="${VAL_ONLY:-0}"; VAL_ONLY_ARG=""
if [[ "$VAL_ONLY" == "1" ]]; then
  [[ -n "$VAL_POOL" ]] || { echo "FATAL VAL_ONLY needs VAL_POOL"; exit 1; }
  TOTAL_STEPS=4; SAVE_FREQ=9999; TEST_FREQ=9999; VAL_BEFORE_TRAIN=True; RESUME_MODE=disable; RETAIN=0
  VAL_ONLY_ARG="trainer.val_only=True"
fi
if [[ -n "$VAL_POOL_B" && -n "$VAL_POOL" ]]; then
  [[ -f "$VAL_POOL_B" ]] || { echo "FATAL VAL_POOL_B not found: $VAL_POOL_B"; exit 1; }
  python3 - "$VAL_POOL" "$VAL_POOL_B" "$POOL" <<'PY' || exit 1
import json, sys
def ids(p): return {json.loads(l)["pmcid"] for l in open(p, encoding="utf-8") if l.strip()}
a, b, t = ids(sys.argv[1]), ids(sys.argv[2]), ids(sys.argv[3])
bad = {"valA&valB": len(a & b), "valB&train": len(b & t), "valA&train": len(a & t)}
if any(bad.values()): sys.exit(f"FATAL validation pools overlap: {bad}")
print(f"val pools disjoint: valA {len(a)} cases, valB {len(b)} cases, train {len(t)} cases")
PY
fi
if [[ -n "$VAL_POOL_B" && "$INTEGRITY_CHECK" != "1" ]]; then
  # Without the check the held-out evaluation (eval_candidate.sh) sizes its batch from THIS
  # pool's own row count and stops when it finds none -- which would be found out at the
  # first confirmation pass, after the training steps before it were paid for. Find out now,
  # by the rule that evaluation applies: a VAL_TASKS the caller pinned is kept when it divides
  # the pool (the supervisor's environment carries it to eval_candidate.sh); anything else
  # needs a batch of 32..96 rows that does (val_rows.val_batch_size). A block of its own: a
  # launch that names a confirmation pool and no val-A pool is checked as well.
  [[ -f "$VAL_POOL_B" ]] || { echo "FATAL VAL_POOL_B not found: $VAL_POOL_B"; exit 1; }
  VAL_B_ROWS="$(grep -c . "$VAL_POOL_B")"
  python3 - "$VAL_POOL_B" "$VAL_B_ROWS" "${VAL_TASKS_SET:-}" "$LH/verl_integration" <<'PY' || exit 1
import sys
pool, rows, pinned, lib = sys.argv[1], int(sys.argv[2]), sys.argv[3].strip(), sys.argv[4]
if pinned and int(pinned) > 0 and rows % int(pinned) == 0:
    sys.exit(0)             # eval_candidate.sh keeps a pinned VAL_TASKS that divides the pool
sys.path.insert(0, lib)
from val_rows import val_batch_size
try:
    val_batch_size(rows)
except ValueError as e:
    sys.exit(f"FATAL {pool}: eval_candidate.sh would have no validation batch for its {rows} rows ({e}); trim the "
             f"pool (tools/pool_no_check.py --val) or pin a VAL_TASKS that divides it")
PY
fi

# ---- 4. optimisation (IDENTICAL across arms) -------------------------------
GAMMA="${GAMMA:-0.99}"                          # discounts GiGPO step returns only (no-op for GRPO)
KL_COEF="${KL_COEF:-0.01}"                      # low_var_kl to the frozen SFT ref
LR="${LR:-1e-6}"
CLIP_LOW="${CLIP_LOW:-0.2}"; CLIP_HIGH="${CLIP_HIGH:-0.28}"
# Dynamic sampling (filter_groups) is off by default: a retried batch re-rolls the
# same task rows and the curriculum counts them as ONE visit, which would defeat
# sampler.max_visits. envs.py stamps meta.attempt so a retry, when enabled, forms
# its own GiGPO group (export_gigpo keys the group uid on it).
FILTER_GROUPS="${FILTER_GROUPS:-False}"; MAX_GEN_BATCHES="${MAX_GEN_BATCHES:-1}"
# F_norm choice (paper ablation axis); BOTH arms follow this one knob.
#   mean_std_norm  F_norm = 1/std -- divide by the group std, paired with GIGPO_STD_FLOOR
#   mean_norm      F_norm = 1     -- mean-subtract only; the floor is inert by construction
GIGPO_MODE="${GIGPO_MODE:-mean_std_norm}"
case "$GIGPO_MODE" in mean_std_norm) GRPO_NORM_STD=True ;; mean_norm) GRPO_NORM_STD=False ;;
  *) echo "GIGPO_MODE must be mean_std_norm|mean_norm (got '$GIGPO_MODE')"; exit 2 ;; esac
DX_ADV_SCALE="${DX_ADV_SCALE:-1.0}"            # post-normalisation multiplier on the A^E of rows whose trajectory
                                               # ended in a FULL-credit correct diagnosis (env flag dx_boost, OR-ed
                                               # over traj_uid). Forfeit rows, pad duplicates and rows with A^E <= 0
                                               # or joint advantage <= 0 are never scaled; A^S is untouched.
                                               # 1.0 = off. Recorded and resume-guarded.
STEP_ADV_W="${STEP_ADV_W:-1.0}"                # omega in A = A^E + omega * A^S (paper ablation axis)
GIGPO_STD_FLOOR="${GIGPO_STD_FLOOR:-0.125}"    # lower bound on the group std wherever it is a divisor, in both GiGPO
                                               # estimators (A^E, A^S) and the GRPO arm. Without it a degenerate group
                                               # -- one where every rollout scores alike, so mean = std = 0 -- turns a
                                               # single penalised row into -FORFEIT_PENALTY/epsilon = -10000.
                                               # 0 disables the clamp and reproduces the unfloored math.
export GIGPO_STD_FLOOR      # read again at the advantage block in section 9
PPO_MICRO="${PPO_MICRO:-1}"                     # must divide PPO_MINI/NGPU (mini 144: 4 GPUs 1 2 3 4 6 9 12 18 36; 8 GPUs 1 2 3 6 9 18); largest that passes the one-step smoke
ENTROPY_COEFF="${ENTROPY_COEFF:-0.001}"         # fork default; the wrappers set 0.0 (actor/entropy_loss is logged either way)
REF_DTYPE="${REF_DTYPE:-}"                      # bf16 = frozen reference in bf16; empty = fork default (fp32)
PPO_MINI="${PPO_MINI:-$((BATCH_TASKS * GROUP_N))}"
NGPU="${NGPU:-1}"; NNODES="${NNODES:-1}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-12288}"       # SFT p95 4210 tokens, max with images 7301
MAX_RESP_LEN="${MAX_RESP_LEN:-1024}"            # <reasoning> + <action> replies are short
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.45}"            # policy + FSDP actor + reference share one card
ENFORCE_EAGER="${ENFORCE_EAGER:-True}"          # the fork asserts enforce_eager with free_cache_engine; False = trainer exit 1
FORFEIT_PENALTY="${FORFEIT_PENALTY:--0.01}"    # per-row penalty for an invalid action in rl_mode. Only the action
                                                # forfeit moves with this knob: FALSE_MISMATCH, FALSE_OOK and the
                                                # out-of-knowledge / mismatch terminal prices are independent of it.
                                                # PEN_COEF, the trainer-side deduction, is DERIVED from it below so
                                                # the record and the trainer can never charge different magnitudes.
# A forfeit stays on its own row. PEN_LOCAL=1 -> the env emits NO penalty in the
# trainer-facing step reward, flags the row invalid, and the fork's
# apply_invalid_action_penalty deducts PEN_COEF from that row alone (its A^E score,
# and its A^S return after discounting); nothing reaches earlier rows or the episode
# return. PEN_LOCAL=0 charges the penalty inside the return stream instead.
PEN_LOCAL="${PEN_LOCAL:-1}"
case "$PEN_LOCAL" in 0|1) ;; *) echo "FATAL PEN_LOCAL must be 0|1, got $PEN_LOCAL"; exit 1 ;; esac
PEN_COEF="$(python3 -c "import sys; v=float(sys.argv[1]); sys.exit('FATAL FORFEIT_PENALTY must be < 0 (got %s)' % v) if v >= 0 else print(-v)" "$FORFEIT_PENALTY")" || exit 1
if [[ "$PEN_LOCAL" == "1" ]]; then USE_INVALID_PENALTY=True; else USE_INVALID_PENALTY=False; fi
PATIENT_TEMP="${PATIENT_TEMP:-0.0}"            # for patient models that accept temperature
# Budget forcing. The CONCLUDE phase is MANDATORY, not a mode: once the workup budget
# is spent the next prompt is ALWAYS a conclude turn offering only final_diagnosis or
# abstention, so the menu never advertises an action the validator would reject. No
# setting keeps the workup menu open at zero budget, and the guard below refuses any
# RUN_DIR recorded before the rule. CONCLUDE_MODE selects one thing only: what happens
# when the policy forfeits ON that turn. conclude_retry takes one more sample under the
# same prompt before the env synthesizes "undetermined"; conclude synthesizes at once.
# An env contract: guarded and stamped below, and inherited by val-B.
CONCLUDE_MODE="${CONCLUDE_MODE:-conclude_retry}"
case "$CONCLUDE_MODE" in conclude|conclude_retry) ;; *) echo "FATAL CONCLUDE_MODE must be conclude|conclude_retry, got $CONCLUDE_MODE"; exit 1 ;; esac
# A final_diagnosis naming no disease ("Unknown - further evaluation required",
# "Insufficient information ...") is refused at emission: forfeit row, turn consumed,
# episode continues. There is no alternative behaviour; the key is stamped and guarded
# so a RUN_DIR from before the rule cannot be continued under one contract.
NO_DX_FINAL=reject

# ---- 5. reward: judge + guarded ontology floor -----------------------------
JUDGE="${JUDGE:-panel}"                         # panel | ontology | strict
JUDGES="${JUDGES:-gpt-4.1-mini}"               # THE diagnosis reward, and the single source of this default.
                                               # It must equal the test-set eval judge: a mixed pair optimises
                                               # one number and reports another. gpt-5-mini-v2 stays registered
                                               # (panel_judge.PANEL_V2) and is the stronger scorer under the same
                                               # rubric (100-pair ontology set: 89 vs 81 correct, 1 vs 0 false
                                               # hits, 10 vs 19 false misses of 60 expected), so switch both
                                               # sides together or not at all.
JUDGE_PARSE_RETRIES="${JUDGE_PARSE_RETRIES:-1}"   # second try on an unparseable reply before the fallback
FLAG_HALT_SHARE="${FLAG_HALT_SHARE:-0.02}"        # per-step flagged-answer share that halts the run
export MISSING_TEST_PENALTY="${MISSING_TEST_PENALTY:-0.25}"
export LOCAL_REDUNDANT_ORDERS="${LOCAL_REDUNDANT_ORDERS:-0}"
case "$LOCAL_REDUNDANT_ORDERS" in 0|1) ;; *) echo "LOCAL_REDUNDANT_ORDERS must be 0 or 1"; exit 1 ;; esac
COVERAGE_FLOOR="${COVERAGE_FLOOR:-0.10}"       # image-report floor; the key-evidence curve sets its parameters below
COVERAGE_POWER="${COVERAGE_POWER:-0.5}"        # image-report exponent
MEDGEMMA_URL="${MEDGEMMA_URL:-http://127.0.0.1:8001/v1}"
MEDGEMMA_MODEL="${MEDGEMMA_MODEL:-google/medgemma-27b-text-it}"
JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-48}"

# ---- 6. evidence surface + corruption + search -----------------------------
PANEL_POLICY="${PANEL_POLICY:-crops_only}"     # match the frozen eval contract
# Deterministic corruption donors and pack verification (tools/build_pack.py). An
# empty DONOR_LIST falls back to the profile-derived pool, and the env then refuses to
# boot when a main category has fewer than DONOR_MIN_PER_CATEGORY servable donors.
DONOR_LIST="${DONOR_LIST:-}"
[[ -z "$DONOR_LIST" && -f "$RL_DIR/donors_v3.jsonl" ]] && DONOR_LIST="$RL_DIR/donors_v3.jsonl"
# Validation envs bind swaps from a HELD-OUT donor file, case-disjoint from the train
# donors, so a val swap image is never one the policy trained on as a swap.
DONOR_LIST_VAL="${DONOR_LIST_VAL:-}"
[[ -z "$DONOR_LIST_VAL" && -f "$RL_DIR/donors_val_v3.jsonl" ]] && DONOR_LIST_VAL="$RL_DIR/donors_val_v3.jsonl"
DONOR_MIN_PER_CATEGORY="${DONOR_MIN_PER_CATEGORY:-10}"
PACK_MANIFEST="${PACK_MANIFEST:-}"
[[ -z "$PACK_MANIFEST" && -f "$RL_DIR/pack_manifest.json" ]] && PACK_MANIFEST="$RL_DIR/pack_manifest.json"
# A pack that declares any serving_rule is built for manifest-driven serving under
# crops_only; any other policy would fall back to the whole figure for unbound panels
# and serve outside the pack's contract. Checked here, before the crops_only-only
# preflight below, so it also fires for PANEL_POLICY=whole_figure.
if [[ -n "$PACK_MANIFEST" ]]; then
  RULED_PACK="$(python3 -c 'import json,sys; m=json.load(open(sys.argv[1],encoding="utf-8")); print(1 if m.get("serving_rule") else 0)' "$PACK_MANIFEST")" \
    || { echo "FATAL cannot read PACK_MANIFEST $PACK_MANIFEST"; exit 1; }      # fail closed: an unreadable pack never launches
  if [[ "$RULED_PACK" == "1" && "$PANEL_POLICY" != "crops_only" ]]; then
    echo "FATAL pack $PACK_MANIFEST declares a serving_rule; PANEL_POLICY=$PANEL_POLICY would serve outside the pack contract -- use crops_only"; exit 1
  fi
fi
# Image delivery. A single order can return more figures than one prompt may
# carry (max_images_per_turn 6 = vLLM --limit-mm-per-prompt). chunked = the first
# DELIVER_CHUNK figures ride the order's gate turn and the rest arrive as further gate
# turns of at most DELIVER_CHUNK figures, with no doctor action between and no workup
# budget spent; a study still waiting shows "[image pending ...]" with NO findings text
# (a consult after its gate is the only release), and an order delivers at most
# MAX_BATCHES_PER_ORDER batches (the remainder reads "[image not delivered this order]").
# legacy releases overflow findings text inline. Both are env contracts, guarded below.
DELIVER_MODE="${DELIVER_MODE:-chunked}"
case "$DELIVER_MODE" in chunked|legacy) ;; *) echo "FATAL DELIVER_MODE must be chunked|legacy, got $DELIVER_MODE"; exit 1 ;; esac
DELIVER_CHUNK="${DELIVER_CHUNK:-6}"
MAX_BATCHES_PER_ORDER="${MAX_BATCHES_PER_ORDER:-3}"
if [[ "$DELIVER_MODE" == "legacy" ]]; then MAX_BATCHES_PER_ORDER=1; fi   # legacy = one batch (loop-guard math below)
# blind_cap predicate: every live run prices armed-unbound dx with the full-coverage
# exemption; the offline export stays legacy unless flagged. Changing this mid-run
# changes the reward contract, so it is guarded below.
BLIND_CAP_MODE="${BLIND_CAP_MODE:-incomplete_coverage}"
# Checkpoint selection metric. composite = terminal plus the per-turn penalties, i.e.
# what the trainer optimises; terminal = the terminal reward alone. The supervisor sets
# it and retention below ranks by the same key (retain_checkpoints spells the terminal
# choice `terminal_mean`).
METRIC="${METRIC:-composite}"
case "$METRIC" in composite|terminal) ;; *) echo "FATAL METRIC must be composite|terminal, got $METRIC"; exit 1 ;; esac
if [[ "$METRIC" == "terminal" ]]; then RETAIN_METRIC="terminal_mean"; else RETAIN_METRIC="$METRIC"; fi
POST_BASELINE="${POST_BASELINE:-true}"
IDENTITY_ANCHOR="${IDENTITY_ANCHOR:-false}"    # MUST equal the SFT family's value
ANCHOR_MODE="${ANCHOR_MODE:-v7_phase_batch}"   # GiGPO step-anchor scheme: v5_coarse | v6_phase | v7_phase_batch.
                                               # The v5-vs-v6 A/B canary arms differ ONLY on this knob.
# Chunked delivery produces several gate turns per order that look alike to a v6 key
# (same order, same verdict history); v7 adds the batch position and pending count so
# they hash apart. A chunked run under v5/v6 is an ablation, not a launch default.
if [[ "$INTEGRITY_CHECK" == "1" && "$DELIVER_MODE" == "chunked" && "$ANCHOR_MODE" != "v7_phase_batch" && "${ALLOW_ANCHOR_MISMATCH:-0}" != "1" ]]; then
  echo "FATAL DELIVER_MODE=chunked needs ANCHOR_MODE=v7_phase_batch (got $ANCHOR_MODE); ALLOW_ANCHOR_MISMATCH=1 to override"; exit 1
fi
# The reward board. Each price rides the recorded matrix (metrics.reward_matrix and the
# reward_contract string fm<..>_fo<..>_zw<..>_ff<..>_wv<..>); all are recorded and
# resume-guarded, and 0 disables any one of them.
FALSE_MISMATCH="${FALSE_MISMATCH:-${FALSE_EXIT:-}}"   # gate mismatch on clean evidence / unfounded claim;
                                                      # empty = the board (-0.10). FALSE_EXIT is the old spelling
FALSE_OOK="${FALSE_OOK:-}"                            # abstained on an answerable or corrupt task;
                                                      # empty = the board (-0.05)
ZERO_WORKUP_WRONG="${ZERO_WORKUP_WRONG:--0.05}"       # a wrong dx made with NO workup action: a blind guess,
                                                      # priced like a false exit
FORMAT_FAILURE="${FORMAT_FAILURE:--0.10}"             # an episode whose terminal the env synthesized because no
                                                      # action ever parsed, priced like the worst well-formed exit
                                                      # and charged on top of its per-turn forfeits
WAVED_DX="${WAVED_DX:--0.10}"                         # a diagnosis after the gate PASSED the batch carrying the
                                                      # swapped study: corruption exposed and waved through.
                                                      # Symmetric with FALSE_MISMATCH. Armed-but-unbound cases
                                                      # are untouched (still graded clean / blind_cap)
# Without the integrity check (section 1b) the knobs that only exist because of it have
# ONE admissible value each, and the switch sets them -- whatever a config file or the
# calling shell pinned (configs/full256.env and train_config.env pin the gated values):
# v8 is the default workup anchor; an explicit v9 uses the cumulative result IDs.
# Neither anchor has a gate turn. Chunked delivery IS a train
# of gate turns, so delivery is one batch on the next workup prompt; and the matrix has
# no false-mismatch / waved-dx price and no blind cap (the env refuses any of them next
# to integrity_check=false). The donor lists stay resolved for the pack verification
# below; the env builds no donor pool.
if [[ "$INTEGRITY_CHECK" == "0" ]]; then
  if [[ "$ANCHOR_MODE" == v9_evidence_set && "$ALGO" == gigpo && "$VAL_ONLY" != 1 && -z "${RESUME_FROM:-}" && ! -f "${case_knobs:-}" ]]; then
    ANCHOR_MODE=v9_history_exact_only
  fi
  if [[ "$ANCHOR_MODE" == v[89]_history_* ]]; then
    python3 "$LH/history_anchor_ablation.py" --check-fork "$PWD" || exit 1
  elif [[ "$ANCHOR_MODE" != "v9_evidence_set" ]]; then
    ANCHOR_MODE=v8_nocheck
  fi
  echo "integrity check OFF (INTEGRITY_CHECK=0): ANCHOR_MODE=$ANCHOR_MODE, DELIVER_MODE $DELIVER_MODE -> legacy;" \
       "FALSE_MISMATCH / WAVED_DX / BLIND_CAP_MODE and the donor lists are not used"
  DELIVER_MODE=legacy; MAX_BATCHES_PER_ORDER=1
  FALSE_MISMATCH=""; WAVED_DX=""; BLIND_CAP_MODE=""
  # The picture budget of one prompt, in vision tokens (core/sp_consult.py
  # Config.image_token_budget). Without a gate turn an order's pictures ride the next WORKUP
  # prompt, which also carries the whole workup history, and verl refuses a prompt over
  # MAX_PROMPT_LEN (truncation=error: Patch 28 drops that episode, and more than three in one
  # turn stop the run). So the pictures get what the limit leaves after the text:
  # PROMPT_TEXT_RESERVE tokens are kept for it (the longest workup prompt of the stored gated
  # rollouts is 5,348 text tokens; 9,066 prompts of 457 episodes), and a picture that does not
  # fit comes back as its written findings, like a picture past the sixth. With the full-run
  # limit of 15360 that is 8360 tokens, which five pool cases can exceed with six figures.
  PROMPT_TEXT_RESERVE="${PROMPT_TEXT_RESERVE:-7000}"
  IMAGE_TOKEN_BUDGET="${IMAGE_TOKEN_BUDGET:-$((MAX_PROMPT_LEN - PROMPT_TEXT_RESERVE))}"
  (( IMAGE_TOKEN_BUDGET >= 1024 )) || { echo "FATAL IMAGE_TOKEN_BUDGET=$IMAGE_TOKEN_BUDGET: MAX_PROMPT_LEN=$MAX_PROMPT_LEN leaves the pictures of a prompt no room after PROMPT_TEXT_RESERVE=$PROMPT_TEXT_RESERVE tokens of text (launch/configs/full256.env runs MAX_PROMPT_LEN=15360)"; exit 1; }
  # A budget that is HANDED IN -- by hand, by a resume that passes the recorded one back, by a
  # held-out evaluation that inherits it -- skips that subtraction, so it is held to the same
  # room here: over MAX_PROMPT_LEN - PROMPT_TEXT_RESERVE the pictures eat the text's reserve
  # and the first long prompt is refused. And the model's context (vLLM max_model_len) must
  # hold the longest prompt this launch admits plus a full reply.
  python3 - "$IMAGE_TOKEN_BUDGET" "$MAX_PROMPT_LEN" "$PROMPT_TEXT_RESERVE" "$MAX_MODEL_LEN" "$MAX_RESP_LEN" <<'PY' || exit 1
import sys
budget, prompt, reserve, model, reply = map(int, sys.argv[1:6])
if reserve < 0:
    sys.exit(f"FATAL PROMPT_TEXT_RESERVE={reserve}: the room kept for the text of a prompt cannot be negative -- the "
             f"picture budget it leaves ({prompt - reserve}) is more than MAX_PROMPT_LEN={prompt} holds")
if budget > prompt - reserve:
    sys.exit(f"FATAL IMAGE_TOKEN_BUDGET={budget} is more than MAX_PROMPT_LEN={prompt} leaves the pictures of a prompt "
             f"after PROMPT_TEXT_RESERVE={reserve} tokens of text ({prompt - reserve}): a prompt with that many picture "
             f"tokens and a long workup history is over the limit, and verl refuses it. Run under the limit the budget "
             f"was taken from (launch/configs/full256.env: MAX_PROMPT_LEN=15360), or lower the budget")
if model < prompt + reply:
    sys.exit(f"FATAL MAX_MODEL_LEN={model} cannot hold a prompt of MAX_PROMPT_LEN={prompt} tokens and a reply of "
             f"MAX_RESP_LEN={reply}: the longest prompt this launch admits would leave the reply {model - prompt} tokens")
PY
  echo "picture budget of one prompt: $IMAGE_TOKEN_BUDGET vision tokens (room: MAX_PROMPT_LEN $MAX_PROMPT_LEN - PROMPT_TEXT_RESERVE $PROMPT_TEXT_RESERVE = $((MAX_PROMPT_LEN - PROMPT_TEXT_RESERVE)))"
  # The budget is spent in the tokens core/sp_consult.py `picture_tokens` counts: the rule of
  # the image processor of the Qwen3-VL checkpoint these runs start from (one token per 32 px
  # square after the processor's resize; a picture under 65,536 px is enlarged to that area).
  # A checkpoint whose image processor serves a picture by other numbers would make every
  # count wrong, so the two are compared before anything is loaded. The numbers sit in
  # preprocessor_config.json, or in processor_config.json under `image_processor` (a
  # checkpoint saved by a newer transformers). The library reads ONE of the two -- which one
  # has changed between its versions (4.57: the first file that exists; 5.x: the nested
  # object when there is one) -- unwraps an `image_processor` object in either, and fills
  # what that file leaves unsaid from the defaults of its processor class. So each file is
  # read on its own, the way the library would read it: a number it states is held to the
  # budget's, and the rule is confirmed only when no file that speaks of pictures leaves
  # one of the numbers unsaid.
  python3 - "$SFT_CKPT" "$LH/sp_consult.py" <<'PY' || exit 1
import json, os, re, sys
ckpt, env = sys.argv[1], sys.argv[2]
src = open(env, encoding="utf-8").read()
NAMES = ("PICTURE_PATCH_PX", "PICTURE_MIN_PIXELS", "PICTURE_MAX_PIXELS")
found = {n: re.search(rf"^{n} = (\d+)\s*$", src, re.M) for n in NAMES}
if not all(found.values()):
    sys.exit(f"FATAL {env} does not state {[n for n in NAMES if not found[n]]}: the picture budget cannot be "
             f"compared with the checkpoint's image processor")
want = {n: int(found[n].group(1)) for n in NAMES}
rule = (f"patch {want['PICTURE_PATCH_PX']} px, {want['PICTURE_MIN_PIXELS']}..{want['PICTURE_MAX_PIXELS']} px a picture")
files = []                              # (file name, the dict in it that holds the image processor's numbers)
for name in ("preprocessor_config.json", "processor_config.json"):
    path = os.path.join(ckpt, name)
    if os.path.isfile(path):
        c = json.load(open(path, encoding="utf-8"))
        nested = c.get("image_processor")       # the library unwraps it in either file, and then reads
        files.append((name, nested if isinstance(nested, dict) else c))    # nothing that stands beside it
if not files:
    print(f"WARN {ckpt} holds no preprocessor_config.json and no processor_config.json: the picture budget counts "
          f"vision tokens by {rule} (core/sp_consult.py), which cannot be compared with the image processor of this "
          f"checkpoint")
    sys.exit(0)
bad, gaps, whole = [], [], []           # what disagrees; (file, the numbers it leaves unsaid); the files that say all
for name, c in files:
    size = c.get("size") if isinstance(c.get("size"), dict) else {}
    grid = [c.get("patch_size"), c.get("merge_size")]

    def explicit(key, edge):            # min_pixels / max_pixels override `size` whenever they are not null:
        return c[key] if c.get(key) is not None else size.get(edge)       # the library tests `is not None`

    got = {"PICTURE_PATCH_PX": grid[0] * grid[1] if all(type(v) in (int, float) for v in grid) else None,
           "PICTURE_MIN_PIXELS": explicit("min_pixels", "shortest_edge"),
           "PICTURE_MAX_PIXELS": explicit("max_pixels", "longest_edge")}
    bad += [f"{name} {n}: the checkpoint says {got[n]}, the budget counts by {want[n]}" for n in NAMES
            if got[n] is not None and got[n] != want[n]]       # as it stands: 65536.5 is not 65536
    if c.get("do_resize") is False:
        bad.append(f"{name}: do_resize is false: the processor serves a picture at its own size")
    unsaid = [n for n in NAMES if got[n] is None]
    if len(unsaid) < len(NAMES) or any(v is not None for v in grid):      # a file that speaks of pictures at all
        (gaps if unsaid else whole).append((name, unsaid))                # (a class name alone says nothing)
if bad:
    sys.exit(f"FATAL {ckpt}: the checkpoint's image processor does not serve a picture the way the picture "
             f"budget counts it (core/sp_consult.py picture_tokens) -- {'; '.join(bad)}. A count that is off lets a "
             f"prompt over MAX_PROMPT_LEN, or sends pictures back written that would have fitted. Change the PICTURE_* "
             f"numbers there with the processor's, or play a checkpoint of the model family the budget was built for")
for name, unsaid in gaps:
    print(f"WARN {name} of {ckpt} states no value for {', '.join(unsaid)}: the library reads one of the two files "
          f"and fills what that file leaves unsaid from the defaults of its processor class, so in that part the "
          f"picture budget, which counts by {rule} (core/sp_consult.py), cannot be compared with this checkpoint")
if not gaps and not whole:
    print(f"WARN {' and '.join(name for name, _c in files)} of {ckpt} state no value for {', '.join(NAMES)}: the "
          f"picture budget counts by {rule} (core/sp_consult.py), which cannot be compared with this checkpoint")
elif not gaps:
    print(f"picture tokens are counted as {' and '.join(sorted(name for name, _u in whole))} of {ckpt} serve a "
          f"picture: {rule}")
PY
  INTEGRITY_ARG="+env.sp_consult.integrity_check=false +env.sp_consult.image_token_budget=$IMAGE_TOKEN_BUDGET"
elif [[ "$ANCHOR_MODE" == "v8_nocheck" || "$ANCHOR_MODE" == "v9_evidence_set" || "$ANCHOR_MODE" == v[89]_history_* ]]; then
  echo "FATAL ANCHOR_MODE=$ANCHOR_MODE requires INTEGRITY_CHECK=0"; exit 1
fi
[[ "$INTEGRITY_CHECK" == "1" ]] && IMAGE_TOKEN_BUDGET="" PROMPT_TEXT_RESERVE=""     # with the check a figure arrives on a gate prompt: no such budget, and no text reserve beside it
SEARCH_URL="${SEARCH_URL:-http://127.0.0.1:8130}"   # the local medical_search server. MANDATORY — search must
                                                    # never be off; bring up ../search/serve_search.sh first

# ---- 7. run identity (the arm is in the name so arms never share a resume dir) ---
# Per-step group telemetry for the paper plots: per-group returns, A^E, A^S and
# collision counts. On for every launch; an empty string disables it.
export GIGPO_TELEMETRY="${GIGPO_TELEMETRY-$RUN_DIR/gigpo_groups.jsonl}"
RESUME_MODE="${RESUME_MODE:-auto}"             # disable for a fresh smoke; auto for a resumable long run
RESUME_FROM="${RESUME_FROM:-}"                 # <RUN_DIR>/ckpt/global_step_N -> trainer.resume_mode=resume_path
[[ -n "$RESUME_FROM" ]] && RESUME_MODE="resume_path"
RUN_GENERATION="${RUN_GENERATION:-0}"           # incremented by the supervisor per relaunch; stamped into every record
TEST_FREQ="${TEST_FREQ:-32}"
SAVE_FREQ="${SAVE_FREQ:-32}"
VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-True}"

# ---- 8. preflight ----------------------------------------------------------
# A continuation can inherit its objective from the checkpoint's parent run.
KNOBS_GUARD="$RUN_DIR/launch_knobs.json"
if [[ ! -f "$KNOBS_GUARD" && -n "${RESUME_FROM:-}" ]]; then
  PARENT_KNOBS="$(dirname "$(dirname "$RESUME_FROM")")/launch_knobs.json"
  if [[ ! -f "$PARENT_KNOBS" ]]; then
    # Not two levels above the checkpoint as it is spelled: look two levels above the directory
    # that spelling resolves to. A link under a name outside every run (an alias for "the best
    # checkpoint") has a parent all the same, and without it this launch would pass for a
    # fresh one.
    PARENT_KNOBS="$(python3 - "$RESUME_FROM" <<'PY'
import os, sys
for path in dict.fromkeys((os.path.abspath(sys.argv[1]), os.path.realpath(sys.argv[1]))):
    knobs = os.path.join(os.path.dirname(os.path.dirname(path)), "launch_knobs.json")
    if os.path.isfile(knobs):
        print(knobs)
        break
PY
)"
  fi
  [[ -f "$PARENT_KNOBS" ]] && { KNOBS_GUARD="$PARENT_KNOBS"; echo "contract guard: parent run $PARENT_KNOBS"; }
fi
# Fresh v8 runs execute admissible list items and charge malformed responses only.
# A continuation uses the recorded handling of rule refusals unless explicitly overridden.
if [[ -z "${RULE_VIOLATION:-}" ]]; then
  if [[ -f "$KNOBS_GUARD" ]]; then
    RULE_VIOLATION="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("RULE_VIOLATION") or "forfeit")' "$KNOBS_GUARD")" || exit 1
  elif [[ "$INTEGRITY_CHECK" == "0" && "$LOCAL_REDUNDANT_ORDERS" == "0" ]]; then
    RULE_VIOLATION=format_only
  else
    RULE_VIOLATION=noop
  fi
fi
case "$RULE_VIOLATION" in format_only|forfeit|noop|penalize_rejected) ;; *) echo "FATAL unknown RULE_VIOLATION=$RULE_VIOLATION (expected format_only, forfeit, noop or penalize_rejected)"; exit 1 ;; esac
if [[ "$RULE_VIOLATION" == format_only && "$LOCAL_REDUNDANT_ORDERS" == 1 ]]; then
  echo "RULE_VIOLATION=format_only disables the redundant-order ablation (LOCAL_REDUNDANT_ORDERS=0)"
  LOCAL_REDUNDANT_ORDERS=0
fi
if [[ "$LOCAL_REDUNDANT_ORDERS" == 1 && "$PEN_LOCAL" != 1 ]]; then
  echo "Redundant order penalties require the trainer's action-local penalty (PEN_LOCAL=1)"
  exit 1
fi
if [[ "$INTEGRITY_CHECK" == 1 && "$VAL_ONLY" != 1 && ! -f "$KNOBS_GUARD" ]]; then
  echo "FATAL fresh RL training uses INTEGRITY_CHECK=0. Mismatch scoring belongs to historical runs."
  exit 1
fi
[[ -f "$SCHEDULE" ]] || { echo "FATAL missing schedule: $SCHEDULE"; exit 1; }
# The trainer batch and the curriculum plan must agree: a batch of BATCH_TASKS rows
# consumes BATCH_TASKS/tasks_per_step plan steps per trainer step.
python3 - "$SCHEDULE" "$BATCH_TASKS" "$TOTAL_STEPS" <<'PY' || exit 1
import json, sys
s = json.load(open(sys.argv[1], encoding='utf-8')); bt, ts = int(sys.argv[2]), int(sys.argv[3])
if bt != int(s['tasks_per_step']):
    sys.exit(f"FATAL BATCH_TASKS={bt} != schedule tasks_per_step={s['tasks_per_step']}")
if ts % int(s['chunk_steps']):
    sys.exit(f"FATAL TOTAL_STEPS={ts} is not a multiple of schedule chunk_steps={s['chunk_steps']}")
PY
[[ -f "$POOL" ]]     || { echo "FATAL missing pool: $POOL"; exit 1; }
if [[ "$INTEGRITY_CHECK" != "1" ]]; then
  # A run without the check plays no corrupt task, and the curriculum and the validation
  # rows refuse a pool that still holds one (they never skip it: the checkpoint pickers
  # compare validation records against the pool FILE). Stop here, with the command.
  # The pools without the check are not listed in the pack manifest (its sha check below
  # passes them by with a WARN), so this is also where they are verified: each
  # <name>_nocheck.jsonl must be, row for row, what the tool writes from <name>.jsonl
  # beside it FOR THE PART IT PLAYS (a validation pool is trimmed to full batches, the
  # training pool is not), and that original must be the file the pack lists.
  python3 "$GRPO_HOME/tools/pool_no_check.py" --check "$POOL" ${VAL_POOL:+--check-val "$VAL_POOL"} ${VAL_POOL_B:+--check-val "$VAL_POOL_B"} ${PACK_MANIFEST:+--manifest "$PACK_MANIFEST"} || exit 1
fi
[[ -f "$TRUSTMED_ONTOLOGY_DB" ]] || { echo "FATAL missing ontology DB: $TRUSTMED_ONTOLOGY_DB"; exit 1; }
[[ -e "$SFT_CKPT" ]] || { echo "FATAL SFT_CKPT not found: $SFT_CKPT"; exit 1; }
if [[ "$JUDGE" == "panel" ]]; then
  [[ "$JUDGES" == *gpt-* ]]           && : "${OPENAI_API_KEY:?an OpenAI judge ($JUDGES) needs OPENAI_API_KEY}"
  [[ "$JUDGES" == *claude-sonnet-5* ]] && : "${ANTHROPIC_API_KEY:?judge claude-sonnet-5 needs ANTHROPIC_API_KEY}"
  if [[ "$JUDGES" == *medgemma* ]]; then
    for i in $(seq 1 60); do
      curl -sf "$MEDGEMMA_URL/models" 2>/dev/null | grep -q "\"$MEDGEMMA_MODEL\"" && break
      [[ $i -eq 60 ]] && { echo "FATAL MedGemma not serving $MEDGEMMA_MODEL at $MEDGEMMA_URL"; exit 1; }
      sleep 5
    done
  fi
fi
if [[ "$PANEL_POLICY" == "crops_only" ]]; then
  # the registry parquet ships in the package; only the crop TREE is a mount
  PANEL_ASSETS="${PANEL_ASSETS:-$GRPO_HOME/data/panel_assets.parquet}"
  : "${PANEL_ASSETS_DIR:?crops_only needs PANEL_ASSETS_DIR (crop root mount)}"
  [[ -f "$PANEL_ASSETS" ]] || { echo "FATAL panel registry missing: $PANEL_ASSETS"; exit 1; }
  if [[ "$CASE_ENVIRONMENT" != legacy ]]; then
    python3 "$GRPO_HOME/tools/prepare_a4_training.py" --verify-launch || exit 1
  elif [[ -n "$PACK_MANIFEST" ]]; then
    # the manifest / donor file must be the ones the pack was built from (sha256)
    PROFILES="$PROFILES" POOL="$POOL" VAL_POOL="$VAL_POOL" VAL_POOL_B="$VAL_POOL_B" SCHEDULE="$SCHEDULE" INTEGRITY_CHECK="$INTEGRITY_CHECK" python3 - "$PACK_MANIFEST" "$PANEL_ASSETS" "$DONOR_LIST" "$DONOR_LIST_VAL" <<'PY' || exit 1
import hashlib, json, os, sys
pack, panel, donors, donors_val = (sys.argv[1:] + [""])[:4]
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()
m = json.load(open(pack, encoding='utf-8'))
want, got = m['panel_assets']['sha256'], sha(panel)
if want != got:
    sys.exit(f'FATAL PANEL_ASSETS sha256 {got[:12]} != pack_manifest {want[:12]} ({panel})')
if donors:
    want, got = m['donors']['sha256'], sha(donors)
    if want != got:
        sys.exit(f'FATAL DONOR_LIST sha256 {got[:12]} != pack_manifest {want[:12]} ({donors})')
elif m.get('donors', {}).get('n', 0) > 0:
    sys.exit('FATAL pack ships a donor list but DONOR_LIST is empty')
if donors_val:
    want = m.get('donors_val', {}).get('sha256')
    if want is None:
        sys.exit(f'FATAL DONOR_LIST_VAL is set but the pack has no donors_val entry ({donors_val})')
    got = sha(donors_val)
    if want != got:
        sys.exit(f'FATAL DONOR_LIST_VAL sha256 {got[:12]} != pack_manifest {want[:12]} ({donors_val})')
elif m.get('donors_val', {}).get('n', 0) > 0:
    sys.exit('FATAL pack ships a held-out val donor list (donors_val) but DONOR_LIST_VAL is empty')
# pools / schedule: when the run uses a file the pack was built with, its bytes must match
import re as _re
def base(p): return _re.split(r'[\\/]', str(p))[-1]
def known(name):
    pools = m.get('pools', {})
    for k in ('train', 'val'):
        if base(pools.get(k, {}).get('path', '')) == name: return pools[k]['sha256']
    for e in m.get('extra_pools', []) + m.get('schedules', []):
        if base(e.get('path', '')) == name: return e['sha256']
    return None
for var in ('POOL', 'VAL_POOL', 'VAL_POOL_B', 'SCHEDULE'):
    p = os.environ.get(var)
    if p:
        want = known(base(p))
        if want is None:
            # A pool without the integrity check is not a pack file itself. tools/pool_no_check.py
            # --check (run above for such a launch) has compared it, row for row, with <name>.jsonl
            # beside it and that file with this manifest -- say that, and keep the WARN for a file
            # nothing has been compared with.
            src = (base(p)[:-len('_nocheck.jsonl')] + '.jsonl'
                   if os.environ.get('INTEGRITY_CHECK') == '0' and base(p).endswith('_nocheck.jsonl') else None)
            if src and known(src) and os.path.isfile(os.path.join(os.path.dirname(p), src)):
                print(f'{var} {base(p)} is not a pack file itself: checked above against {src}, which is')
            else:
                print(f'WARN {var} {base(p)} is not a pack file (no sha to check)')
        elif want != sha(p):
            sys.exit(f'FATAL {var} {p} differs from the pack_manifest copy (sha256 {sha(p)[:12]} != {want[:12]})')
prof = os.environ.get('PROFILES')
if prof and m.get('profiles', {}).get('sha256'):
    want, got = m['profiles']['sha256'], sha(prof)
    if want != got:
        sys.exit(f'FATAL PROFILES sha256 {got[:12]} != pack_manifest {want[:12]} ({prof}): the pack was built against other profile bytes')
print(f'pack verified: panel_assets {got[:12]} rows={m["panel_assets"]["rows"]} donors={m["donors"]["n"]} profiles ok')
PY
  fi
  # The fork must carry the patches this launcher relies on. A fork missing one would
  # record the knob in launch_knobs.json and then train without it.
  FORK_DIR="${FORK_DIR:-$PWD}"; [[ -f "$FORK_DIR/verl/trainer/ppo/ray_trainer.py" ]] || FORK_DIR=/workspace/verl-agent   # the clone root: cwd, else the box default
  for marker in 'verl/trainer/ppo/ray_trainer.py:Patch 17' 'verl/trainer/ppo/ray_trainer.py:Patch 18' 'verl/workers/fsdp_workers.py:Patch 20' 'verl/workers/actor/dp_actor.py:Patch 14a' 'verl/trainer/ppo/ray_trainer.py:Patch 13a' \
                'agent_system/multi_turn_rollout/rollout_loop.py:Patch 26' 'verl/trainer/ppo/ray_trainer.py:Patch 26b' 'verl/trainer/ppo/ray_trainer.py:Patch 26c' 'gigpo/core_gigpo.py:Patch 26' 'verl/trainer/ppo/core_algos.py:Patch 26' \
                'agent_system/multi_turn_rollout/rollout_loop.py:Patch 28' 'verl/trainer/ppo/ray_trainer.py:Patch 28'; do
    f="$FORK_DIR/${marker%%:*}"; m="${marker#*:}"
    [[ -f "$f" ]] || { echo "FATAL verl-agent clone not found at $FORK_DIR ($f missing) -- set FORK_DIR"; exit 1; }
    grep -q "$m" "$f" || { echo "FATAL fork lacks '$m' in $f -- run core/verl_integration/patch_fork_extra.py --fork <clone>"; exit 1; }
  done
  # Patch 28 is the abort path; the env package it calls into must be the copy that carries abort_one
  grep -q "def abort_one" "$FORK_DIR/agent_system/environments/env_package/sp_consult/envs.py" \
    || { echo "FATAL fork env package lacks abort_one (Patch 28) -- run core/verl_integration/patch_fork.py --fork <clone>"; exit 1; }
  # every image-bearing pool case must be served by the manifest, or its corrupt-kind
  # rows silently carry zero image records
  if [[ "$CASE_ENVIRONMENT" == legacy ]]; then
    python3 "$GRPO_HOME/tools/check_pool_coverage.py" --pool "$POOL" ${VAL_POOL:+--pool "$VAL_POOL"} \
      --panel-assets "$PANEL_ASSETS" ${PANEL_ASSETS_DIR:+--panel-dir "$PANEL_ASSETS_DIR"} || exit 1
  elif ! grep -q 'from a4_case_environment import load' "$FORK_DIR/agent_system/environments/env_package/sp_consult/envs.py"; then
    echo "FATAL fork env lacks A4 support. Install the current core/verl_integration env package." >&2; exit 1
  fi
  # no pool row may be a case whose six largest served figures exceed the one-gate
  # image-token budget: verl runs with truncation=error, so an over-long prompt is a crash
  if [[ -f "$GRPO_HOME/data/prompt_overflow_deny_v1.jsonl" ]]; then
    python3 "$GRPO_HOME/tools/prompt_budget_deny.py" --deny "$GRPO_HOME/data/prompt_overflow_deny_v1.jsonl" \
      --check "$POOL" ${VAL_POOL:+"$VAL_POOL"} ${VAL_POOL_B:+"$VAL_POOL_B"} || exit 1
  fi
fi
if [[ "$INTEGRITY_CHECK" != "1" ]]; then
  # The fork's COPIES of the env package and the curriculum adapters must know the switch
  # (bootstrap_box.sh does not re-copy them when only these files change). An older copy
  # ignores +env.sp_consult.integrity_check and builds a gated consultation, which the
  # v8_nocheck anchor refuses at the first reset -- after the model is loaded. Checked for
  # every launch without the check, whatever the panel policy: the patch-marker preflight
  # above runs for crops_only alone.
  FORK_DIR="${FORK_DIR:-$PWD}"; [[ -f "$FORK_DIR/verl/trainer/ppo/ray_trainer.py" ]] || FORK_DIR=/workspace/verl-agent   # the clone root: cwd, else the box default
  # ...and the copies checked must be the copies RUN: the trainer command below imports verl
  # and agent_system from the working directory when that is a clone.
  if [[ -f "$PWD/verl/trainer/ppo/ray_trainer.py" && ! "$PWD" -ef "$FORK_DIR" ]]; then
    echo "FATAL FORK_DIR=$FORK_DIR is not the clone this launch is started in ($PWD): the trainer imports the fork from the working directory, so the copies checked here would not be the copies run. Start the launch in $FORK_DIR, or leave FORK_DIR unset"; exit 1
  fi
  # The same question asked of python itself, the way the trainer command below will ask it
  # (from the directory the launch is started in): where does `agent_system` come from? A
  # clone on PYTHONPATH, or an installed one, is found here and not by the test above.
  RUN_FORK="$(python3 - <<'PY'
import importlib.util, os
try:
    spec = importlib.util.find_spec("agent_system")
except Exception:                       # noqa: BLE001 -- not importable from here: nothing to say
    spec = None
roots = list(getattr(spec, "submodule_search_locations", None) or [])
print(os.path.dirname(os.path.abspath(roots[0])) if roots else "")
PY
)"
  if [[ -n "$RUN_FORK" && ! "$RUN_FORK" -ef "$FORK_DIR" ]]; then
    echo "FATAL python imports agent_system from $RUN_FORK, not from FORK_DIR=$FORK_DIR: the copies checked here would not be the copies run. Start the launch in the clone the trainer should use, or set FORK_DIR to $RUN_FORK"; exit 1
  fi
  [[ -n "$RUN_FORK" ]] || echo "WARN python finds no agent_system from $PWD: the copies checked under $FORK_DIR may not be the ones the trainer imports"
  { grep -q "read_switch" "$FORK_DIR/agent_system/environments/env_package/sp_consult/envs.py" \
      && grep -q "integrity_check_from_env" "$FORK_DIR/agent_system/curriculum/curriculum_sampler.py" \
      && grep -q "integrity_check" "$FORK_DIR/agent_system/curriculum/val_rows.py"; } \
    || { echo "FATAL the fork's sp_consult copies under $FORK_DIR predate INTEGRITY_CHECK -- run core/verl_integration/patch_fork.py --fork <clone>"; exit 1; }
  # ...and they must be THIS tree's files, not only files that know the switch: a copy made
  # before a later edit of the env package (the picture budget, the step anchor) passes a
  # search for one word and plays another consultation than the one this tree tests. Every
  # file patch_fork.py copies is compared byte for byte. One file of the clone it EDITS is
  # read as well: the collector must hand a picture to the image processor at the size of
  # its file (Edit 6a), which is the size the picture budget counts its vision tokens by.
  python3 - "$LH/verl_integration" "$FORK_DIR" <<'PY' || exit 1
import filecmp, glob, os, sys
src, fork = sys.argv[1], sys.argv[2]
pairs = [(p, os.path.join(fork, "agent_system", "environments", "env_package", "sp_consult", os.path.basename(p)))
         for p in sorted(glob.glob(os.path.join(src, "env_package", "sp_consult", "*.py")))]
pairs += [(os.path.join(src, n), os.path.join(fork, "agent_system", "curriculum", n))
          for n in ("curriculum_sampler.py", "schedulers.py", "val_rows.py", "plan_store.py")]
bad = [f"{os.path.basename(a)} ({'differs' if os.path.isfile(b) else 'missing'}: {b})"
       for a, b in pairs if not (os.path.isfile(b) and filecmp.cmp(a, b, shallow=False))]
if bad or not pairs:
    sys.exit(f"FATAL the fork's copies of the sp_consult env package and the curriculum adapters are not this tree's "
             f"({src}): {'; '.join(bad) or 'nothing to compare'} -- run core/verl_integration/patch_fork.py --fork {fork}")
loop = os.path.join(fork, "agent_system", "multi_turn_rollout", "rollout_loop.py")
if not (os.path.isfile(loop) and "hasattr(_im, 'convert') else process_image(_im)" in open(loop, encoding="utf-8").read()):
    sys.exit(f"FATAL {loop} does not hand a PIL picture to the image processor as it is (patch_fork.py Edit 6a): the "
             f"fork's process_image resizes a picture above 2048 x 2048 px before the processor sees it, so the vision "
             f"tokens it is served with are not the ones the picture budget counts (core/sp_consult.py picture_tokens) "
             f"-- run core/verl_integration/patch_fork.py --fork {fork}")
print(f"fork copies: {len(pairs)} files identical to {src}; the collector passes a picture at the size of its file")
PY
fi
# >>> Patch 30 preflight (the consultation collector, core/verl_integration/consult_rollout.py)
# Every sp_consult collection runs through it, whatever the panel policy and the integrity
# switch: stage timing in $RUN_DIR/ckpt/rollout_timing.jsonl, ONE engine wake/release per
# collection, a reply requested only for consultations still in progress.
#   ROLLOUT_SCHEDULE=turns   (default) all consultations in progress take their turn together
#   ROLLOUT_SCHEDULE=ready   a consultation goes back to the engine as soon as its own patient
#                            or tool has answered: one batch per GPU worker at a time, never more
#                            than the worker's share; a free worker waits for consultations about
#                            to arrive at most one reply's time / workers, and at least
#                            ROLLOUT_LINGER_S seconds (default 0.25; 0 to 600). Per-worker calls
#                            need the engine session; without it the whole worker group is one lane.
#   ROLLOUT_SCHEDULE=legacy  the old turn loop, timed the same way
#   ROLLOUT_ENGINE_SESSION=0 the worker wakes the engine on every call (default under legacy)
#   ROLLOUT_TIMING=<path>|off  the timing file (default $RUN_DIR/ckpt/rollout_timing.jsonl); an
#                            absolute path of letters, digits and / . _ - : @ +
# The four go to the trainer as +env.rollout_* overrides as well: it runs in a Ray actor, which
# sees these exports only when Ray starts under this script. auto = the collector's default.
# A fork without the patch would run the old loop and write no timing file, silently; a
# misspelt schedule would stop the run at its first collection, after the model is loaded.
ROLLOUT_SCHEDULE="${ROLLOUT_SCHEDULE:-turns}"
ROLLOUT_ENGINE_SESSION="${ROLLOUT_ENGINE_SESSION:-auto}"
ROLLOUT_LINGER_S="${ROLLOUT_LINGER_S:-auto}"
ROLLOUT_TIMING="${ROLLOUT_TIMING:-auto}"
export ROLLOUT_SCHEDULE ROLLOUT_ENGINE_SESSION ROLLOUT_LINGER_S ROLLOUT_TIMING
FORK_DIR="${FORK_DIR:-$PWD}"; [[ -f "$FORK_DIR/verl/trainer/ppo/ray_trainer.py" ]] || FORK_DIR=/workspace/verl-agent   # the clone root: cwd, else the box default
python3 - "$LH/verl_integration" "$FORK_DIR" "$RUN_DIR" <<'PY' || exit 1
import filecmp, os, re, sys
src, fork, run_dir = sys.argv[1], sys.argv[2], sys.argv[3]
schedule = os.environ.get("ROLLOUT_SCHEDULE", "turns")
if schedule not in ("turns", "ready", "legacy"):
    sys.exit(f"FATAL ROLLOUT_SCHEDULE={schedule!r}: one of turns | ready | legacy")
session = os.environ.get("ROLLOUT_ENGINE_SESSION", "")
if session not in ("", "auto", "0", "1"):
    sys.exit(f"FATAL ROLLOUT_ENGINE_SESSION={session!r}: 0, 1 or unset")
linger = os.environ.get("ROLLOUT_LINGER_S", "")
try:
    if linger not in ("", "auto") and not 0.0 <= float(linger) <= 600.0:   # nan and inf fail it too
        raise ValueError(linger)
except ValueError:
    sys.exit(f"FATAL ROLLOUT_LINGER_S={linger!r}: seconds, from 0 to 600")
timing = os.environ.get("ROLLOUT_TIMING", "")
if timing.lower() not in ("", "auto", "off", "0", "none", "false") and not re.fullmatch(r"/[A-Za-z0-9_./:@+-]*", timing):
    sys.exit(f"FATAL ROLLOUT_TIMING={timing!r}: off, or an absolute path made of letters, digits and / . _ - : @ + "
             f"(it goes to the trainer as a config override, which reads other characters as syntax and a bare "
             f"word such as null or true as a value, not a file name)")
if not os.path.isfile(os.path.join(fork, "verl", "trainer", "ppo", "ray_trainer.py")):
    sys.exit(f"FATAL verl-agent clone not found at {fork} -- set FORK_DIR")
for rel, markers in (("agent_system/multi_turn_rollout/rollout_loop.py", ("Patch 30a", "Patch 30b", "Patch 31: acquisition costs")),
                     ("verl/workers/fsdp_workers.py", ("Patch 30c", "Patch 30d", "Patch 30e"))):
    path = os.path.join(fork, *rel.split("/"))
    text = open(path, encoding="utf-8").read() if os.path.isfile(path) else ""
    lacking = [m for m in markers if m not in text]
    if lacking:
        sys.exit(f"FATAL fork lacks {', '.join(lacking)} in {path} (Patch 30, the consultation collector) "
                 f"-- run core/verl_integration/patch_fork_extra.py --fork {fork}")
mine, theirs = os.path.join(src, "consult_rollout.py"), os.path.join(fork, "agent_system", "multi_turn_rollout", "consult_rollout.py")
if not (os.path.isfile(theirs) and filecmp.cmp(mine, theirs, shallow=False)):
    sys.exit(f"FATAL the fork's copy of consult_rollout.py (Patch 30) is {'not this tree file' if os.path.isfile(theirs) else 'missing'}: "
             f"{theirs} -- run core/verl_integration/patch_fork.py --fork {fork}")
held = {"0": "off", "1": "on"}.get(session, "off" if schedule == "legacy" else "on")
where = ("off" if timing.lower() in ("off", "0", "none", "false") else
         timing if timing not in ("", "auto") else os.path.join(run_dir, "ckpt", "rollout_timing.jsonl"))
print(f"rollout: schedule={schedule}, one engine session per collection {held}; "
      f"timing -> {where} (tools/rollout_timing.py)")
if schedule == "ready" and held == "off":
    print("rollout: schedule=ready without the engine session: the whole worker group is one lane "
          "(a GPU worker is called alone only inside a session)")
PY
# <<< Patch 30 preflight
# >>> search databases preflight
# Search is mandatory: refuse to launch without a live local corpus server.
[[ -n "$SEARCH_URL" ]] || { echo "FATAL SEARCH_URL is empty — search must never be off (serve_search.sh)"; exit 1; }
for i in $(seq 1 60); do
  curl -sf "$SEARCH_URL/health" >/dev/null 2>&1 && break
  [[ $i -eq 60 ]] && { echo "FATAL search server not ready at $SEARCH_URL (stage_corpus.sh + serve_search.sh first)"; exit 1; }
  sleep 5
done
echo "search ON: $SEARCH_URL"
# The databases the doctor searches belong to the run. case_environment.sh names their contract: for a run without
# the integrity check, PubMed, StatPearls, the textbooks and Wikipedia (search/search_contract_4src.json). The
# server at SEARCH_URL has to answer exactly that contract, so a server that holds the public dataset alone, or the
# paper's three corpora, does not start a run. A run recorded with the check names no contract and starts as before.
SEARCH_CONTRACT="${SEARCH_CONTRACT:-}"
SEARCH_SOURCES=""
if [[ -n "$SEARCH_CONTRACT" ]]; then
  [[ -f "$SEARCH_CONTRACT" ]] || { echo "FATAL SEARCH_CONTRACT=$SEARCH_CONTRACT: no such file"; exit 1; }
  python3 "$GRPO_HOME/search/search_contract.py" check --url "$SEARCH_URL" --contract "$SEARCH_CONTRACT" || {
    echo "FATAL the search server at $SEARCH_URL does not serve the databases of this run ($SEARCH_CONTRACT)."
    echo "      Pull every database and serve them, then launch again. HF_TOKEN must read the private dataset"
    echo "      Lyra-stellAI/trustmed-local-corpus-2026-07, the only place that holds StatPearls and the textbooks:"
    echo "        export HF_TOKEN=hf_... MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus"
    echo "        bash $GRPO_HOME/search/pull_prebuilt.sh && bash $GRPO_HOME/search/serve_search.sh &"
    exit 1; }
  SEARCH_SOURCES="$(python3 -c 'import json, sys; print(",".join(json.load(open(sys.argv[1], encoding="utf-8"))["sources"]))' "$SEARCH_CONTRACT")" || exit 1
else
  echo "search databases: not checked (CASE_ENVIRONMENT=${CASE_ENVIRONMENT:-legacy} names no search contract)"
fi
export SEARCH_URL SEARCH_CONTRACT SEARCH_SOURCES   # stamped into launch_knobs.json
# <<< search databases preflight
if [[ "$RESUME_MODE" != "auto" && -e "$RUN_DIR/episodes" && "${ALLOW_USED_RUN_DIR:-0}" != "1" ]]; then
  echo "FATAL $RUN_DIR already has episodes and RESUME_MODE=$RESUME_MODE; use a fresh RUN_DIR (or ALLOW_USED_RUN_DIR=1 for a supervised relaunch)"; exit 1
fi
mkdir -p "$RUN_DIR"
# What this launch searched, in the server's own words: corpora, rows, code digest, library versions.
curl -sf "$SEARCH_URL/health" > "$RUN_DIR/search_health.gen${RUN_GENERATION}.json" 2>/dev/null || true

# ---- 9. advantage estimator (THE ONLY per-arm difference) ------------------
if [[ "$ALGO" == "grpo" ]]; then
  ADV=( algorithm.adv_estimator=grpo
        algorithm.norm_adv_by_std_in_grpo="$GRPO_NORM_STD" )   # follows GIGPO_MODE: arms stay F_norm-identical
else
  ADV=( algorithm.adv_estimator=gigpo
        algorithm.gigpo.step_advantage_w="$STEP_ADV_W"
        algorithm.gigpo.mode="$GIGPO_MODE" )
  if [[ "$ANCHOR_MODE" == "v9_evidence_set" || "$ANCHOR_MODE" == v[89]_history_* ]]; then
    ADV+=( algorithm.gigpo.enable_similarity=False )
  fi
fi

echo "=== ${ALGO} seed${SEED_IDX} | ${TOTAL_STEPS} steps x ${BATCH_TASKS} tasks x ${GROUP_N} rollouts"
echo "    KL ${KL_COEF} (low_var_kl) | gamma ${GAMMA} | judge ${JUDGES} | search ${SEARCH_URL:-off} | integrity check ${INTEGRITY_CHECK} | run ${RUN_DIR} ==="

# ---- 10. launch ------------------------------------------------------------
export ALGO SEED_IDX SFT_CKPT POOL VAL_POOL VAL_POOL_B SCHEDULE TOTAL_STEPS BATCH_TASKS GROUP_N VAL_ROWS VAL_TASKS TEST_FREQ SAVE_FREQ RETAIN VAL_ONLY RESUME_FROM RUN_GENERATION PPO_MICRO ENTROPY_COEFF REF_DTYPE FILTER_GROUPS MAX_GEN_BATCHES LR KL_COEF DONOR_LIST DONOR_LIST_VAL PACK_MANIFEST PANEL_ASSETS PANEL_POLICY MAX_ITEMS_PER_ACTION BLIND_CAP_MODE ANCHOR_MODE FALSE_MISMATCH FALSE_OOK ZERO_WORKUP_WRONG FORMAT_FAILURE WAVED_DX COVERAGE_FLOOR COVERAGE_POWER GIGPO_MODE GIGPO_STD_FLOOR STEP_ADV_W DX_ADV_SCALE RESUME_MODE METRIC DELIVER_MODE DELIVER_CHUNK MAX_BATCHES_PER_ORDER PEN_LOCAL PEN_COEF FORFEIT_PENALTY GAMMA CONCLUDE_MODE NO_DX_FINAL RULE_VIOLATION INTEGRITY_CHECK IMAGE_TOKEN_BUDGET MAX_PROMPT_LEN PROMPT_TEXT_RESERVE MAX_MODEL_LEN MAX_RESP_LEN
# PROMPT_TEXT_RESERVE, MAX_MODEL_LEN and MAX_RESP_LEN are exported for the record alone
# (launch_knobs.json): the room check of a launch without the check reads them beside the
# picture budget, so a held-out evaluation of the run plays under the run's three numbers
# (inherit_knobs.py) and not under this script's defaults, which refuse a budget taken with
# a smaller reserve or a larger context.
# INTEGRITY_CHECK is exported for the trainer process too, not only for the record: the
# curriculum plan and the validation rows read it there (the fork's dataset hook hands
# them no env config), and the env package refuses to boot when it disagrees with
# +env.sp_consult.integrity_check.
# Rollout loop guard: the policy calls one episode may take under the largest caps the
# run can reach (the schedule's phases and its frozen eval budgets). max_asks, plus one
# begin_workup, plus one action and up to MAX_BATCHES_PER_ORDER gate turns per workup
# turn, plus the conclude turn and its one retry (counted in every mode so the guard is
# mode-independent), plus slack. PhaseScheduler.loop_guard applies the same formula
# per phase.
ENV_MAX_STEPS="$(python3 - "$SCHEDULE" "$MAX_BATCHES_PER_ORDER" <<'PY'
import json, sys
s = json.load(open(sys.argv[1], encoding="utf-8")); b = int(sys.argv[2])
if s.get("integrity_check") is False:
    b = 0
e = s.get("eval_budgets") or {}
asks = max([int(p["max_asks"]) for p in s["phases"]] + [int(e.get("max_asks", 0))])
wk = max([int(p["max_workup_turns"]) for p in s["phases"]] + [int(e.get("max_workup_turns", 0))])
print(asks + 1 + (1 + b) * wk + 2 + 3)
PY
)" || { echo "FATAL could not derive env.max_steps from $SCHEDULE"; exit 1; }
export ENV_MAX_STEPS
echo "[run_rl] env.max_steps=$ENV_MAX_STEPS (DELIVER_MODE=$DELIVER_MODE, MAX_BATCHES_PER_ORDER=$MAX_BATCHES_PER_ORDER)"
MAX_KEEP="${MAX_KEEP:-2}"                        # trainer.max_actor_ckpt_to_keep (an fp32 ckpt is ~105 GB); >= 2 keeps the previous save for a rollback
export MAX_KEEP VAL_ROWS="${VAL_ROWS:-}"
mkdir -p "$RUN_DIR"
# CONTRACT GUARD. A resumed or relaunched run must not silently change the objective or
# the env contract. An absent key means the value the older launch actually played under.
# The integrity check is also compared with the run the WEIGHTS come from, whenever that
# is another run than the one the guard above reads: a used RUN_DIR relaunched with
# RESUME_FROM=<another run>/ckpt/global_step_N is guarded by its own knobs file, which
# says nothing about the consultation the resumed policy and optimizer state were
# trained in. The checkpoint is followed to its run twice -- as the path is spelled, and
# as the directory that spelling resolves to: a link inside this run's ckpt folder spells
# THIS run, and a link under a name outside every run spells none, while the weights
# behind either were trained in the run the link points into. A source without the key
# played WITH the check; a source no knobs file is found for cannot be compared, which
# is said rather than passed in silence. With no checkpoint named, RESUME_MODE=auto resumes
# the step the fork's tracker file names under this run's ckpt folder
# (trainer.default_local_dir): that directory goes through the same check, since it can be
# a link into another run as well. The tracker is read the way the fork reads it
# (find_latest_ckpt_path: int() of the file's text), so `064` is step 64 -- the directory the
# trainer will open is the directory that is checked. And it is read whenever the fork will
# read it: in every mode but `disable`, BEFORE it looks at resume_from_path
# (ray_trainer._load_checkpoint), so a tracker that holds no number -- a save cut off while
# writing it -- stops a resume from a named checkpoint as well (the supervisor's relaunch).
# Its step names the source of the weights only when no checkpoint is named.
SRC_CKPT="${RESUME_FROM:-}"; SRC_NAMED="RESUME_FROM"
if [[ "$RESUME_MODE" != "disable" && -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]]; then
  TRACKED_STEP="$(python3 - "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" <<'PY'
import sys
try:
    print(int(open(sys.argv[1], "rb").read().decode()))
except ValueError as e:                 # UnicodeDecodeError is one as well
    sys.exit(f"FATAL {sys.argv[1]} does not hold a step number ({e}): the trainer reads this file whenever it "
             f"resumes -- RESUME_MODE=auto takes the step to resume from it, and with RESUME_FROM it is read "
             f"before the named checkpoint is looked at -- and stops on it after the model is loaded. Write the "
             f"step of the last complete checkpoint into it, or remove the file when the checkpoint to resume is "
             f"named with RESUME_FROM")
PY
)" || exit 1
  if [[ -z "$SRC_CKPT" && "$RESUME_MODE" == "auto" ]]; then
    SRC_CKPT="$RUN_DIR/ckpt/global_step_$TRACKED_STEP"; SRC_NAMED="RESUME_MODE=auto"
  fi
fi
if [[ -n "$SRC_CKPT" ]]; then
  python3 - "$SRC_CKPT" "$KNOBS_GUARD" "$SRC_NAMED" <<'PY' || exit 1
import json, os, sys
ckpt, guard = sys.argv[1], sys.argv[2]
named = sys.argv[3] if len(sys.argv) > 3 else "RESUME_FROM"
label = f"{named}={ckpt}" if named == "RESUME_FROM" else f"{named} ({ckpt})"
cur = os.environ["INTEGRITY_CHECK"]


def step_named(path):
    """The step the trainer numbers a checkpoint path by: int() of what follows the LAST `global_step_` in it
    (the fork's _load_checkpoint; plan_store.resume_step_from_config). None where the trainer would stop."""
    if "global_step_" not in path:
        return None
    try:
        return int(path.split("global_step_")[-1])
    except ValueError:
        return None


# Read as the fork reads it, no stricter and no looser: an alias whose name ends in global_step_<N>
# (best_global_step_64) is a checkpoint it resumes; one spelled otherwise, a trailing slash or /actor
# behind the number stop THERE, after the model is loaded.
spelled = step_named(ckpt)
if named == "RESUME_FROM" and spelled is None:
    sys.exit(f"FATAL RESUME_FROM={ckpt}: the trainer reads the step to resume out of this path -- the number after "
             f"its last `global_step_`, with nothing behind it (no trailing slash, no /actor) -- and stops on any "
             f"other spelling after the model is loaded. Name the checkpoint directory itself, global_step_<N>, or "
             f"a link whose name ends that way")
seen = False
for path in dict.fromkeys((os.path.abspath(ckpt), os.path.realpath(ckpt))):
    knobs = os.path.join(os.path.dirname(os.path.dirname(path)), "launch_knobs.json")
    if not os.path.isfile(knobs):
        continue
    seen = True
    if os.path.isfile(guard) and os.path.samefile(knobs, guard):
        continue        # the run this launch continues: the contract guard below compares it
    source = json.load(open(knobs, encoding="utf-8"))
    if (source.get("CASE_ENVIRONMENT") or "legacy") != os.environ.get("CASE_ENVIRONMENT", "legacy"):
        sys.exit(f"FATAL {knobs} records a different case environment for the resumed weights")
    if os.environ.get("CASE_ENVIRONMENT", "").startswith("gigpo_v2_") and (
            source.get("GIGPO_V2_POLICY_SHA") != os.environ.get("GIGPO_V2_POLICY_SHA")):
        sys.exit(f"FATAL {knobs} records a different GiGPO 2.0 prompt implementation")
    if os.environ.get("CASE_ENVIRONMENT", "").startswith("gigpo_v2_") and (
            str(source.get("PENALIZE_UNAVAILABLE_ORDERS") or "0") != os.environ["PENALIZE_UNAVAILABLE_ORDERS"]):
        sys.exit(f"FATAL {knobs} records a different unavailable-order step reward")
    prev = str(source.get("INTEGRITY_CHECK") or "1")
    if prev != cur:
        sys.exit(f"FATAL integrity check differs from the run the resumed weights come from: {knobs} was launched with "
                 f"INTEGRITY_CHECK={prev}, this launch has {cur} ({label} is {path}). A run is not resumed "
                 f"across the switch -- to train those weights in the other consultation, start a new run from them "
                 f"(SFT_CKPT=<merged weights>, no RESUME_FROM).")
    # ...and, between two runs without the check, the picture budget: the contract guard below reads the
    # knobs file of THIS run, and the weights were trained on the pictures and the written findings the
    # source's budget let through. A source that recorded none cannot be compared.
    prev_budget, cur_budget = str(source.get("IMAGE_TOKEN_BUDGET") or ""), os.environ.get("IMAGE_TOKEN_BUDGET") or ""
    if prev_budget and cur_budget and prev_budget != cur_budget:
        sys.exit(f"FATAL picture budget differs from the run the resumed weights come from: {knobs} was launched with "
                 f"IMAGE_TOKEN_BUDGET={prev_budget}, this launch has {cur_budget} ({label} is {path}). Pass "
                 f"IMAGE_TOKEN_BUDGET={prev_budget} (and the MAX_PROMPT_LEN it was taken from) to continue under the "
                 f"budget those weights were trained with, or start a new run from them (SFT_CKPT=<merged weights>, "
                 f"no RESUME_FROM).")
# ...and the step that name spells has to be the step of the checkpoint behind it: the trainer loads the
# weights and the optimizer of the directory the name resolves to and numbers them by the name (the
# curriculum plan resumes at that number as well), so a link global_step_32 onto a global_step_64 is two
# different steps under one name.
behind = step_named(os.path.basename(os.path.realpath(ckpt)))
if spelled is not None and behind is not None and spelled != behind:
    sys.exit(f"FATAL {label} names step {spelled} and resolves to {os.path.realpath(ckpt)}: the trainer would load "
             f"the weights and the optimizer of step {behind} and resume them as step {spelled} (the curriculum "
             f"plan as well). Name the checkpoint by its own step")
if not seen:
    print(f"WARN {label}: no launch_knobs.json two levels above it (as spelled, or as resolved to "
          f"{os.path.realpath(ckpt)}), so whether those weights were trained with the integrity check (this "
          f"launch: INTEGRITY_CHECK={cur}) cannot be compared")
PY
fi
# Fresh runs use defining/major coverage. Resumes inherit their recorded bank,
# including an empty path for the historical image-report reward.
if [[ ! -v REQUIRED_TEST_RUBRICS ]]; then
  if [[ -f "$KNOBS_GUARD" ]]; then
    REQUIRED_TEST_RUBRICS="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("REQUIRED_TEST_RUBRICS") or "")' "$KNOBS_GUARD")" || exit 1
  else
    REQUIRED_TEST_RUBRICS="$GRPO_HOME/data/key_evidence_rl_train.jsonl"
  fi
fi
export REQUIRED_TEST_RUBRICS
expected_rubric_sha="${REQUIRED_TEST_RUBRIC_SHA:-}"
requested_key_evidence_version="${KEY_EVIDENCE_VERSION:-}"
requested_key_evidence_rho="${KEY_EVIDENCE_RHO:-}"
export REQUIRED_TEST_RUBRIC_SHA=""
export KEY_EVIDENCE_VERSION=""
export KEY_EVIDENCE_RHO=""
if [[ -n "$REQUIRED_TEST_RUBRICS" ]]; then
  rubric_info="$(python3 - "$REQUIRED_TEST_RUBRICS" "$KNOBS_GUARD" "$requested_key_evidence_version" "$requested_key_evidence_rho" "$LH" <<'PY'
import hashlib, json, os, sys
from pathlib import Path

bank_path, manifest_path, requested, requested_rho, core = sys.argv[1:]
with open(bank_path, "rb") as bank:
    first = next((line for line in bank if line.strip()), None)
    if first is None:
        sys.exit("Empty reward rubric bank")
    schema = json.loads(first).get("schema")
    bank.seek(0)
    digest = hashlib.sha256(bank.read()).hexdigest()
version = ""
curve = ()
if schema == "key_evidence/v1":
    sys.path.insert(0, core)
    from key_evidence import (CURRENT_REWARD_VERSION, DEFAULT_RHO, DISTRIBUTIONAL_VERSIONS, NO_CHECK_VERSIONS, V3_COVERAGE_FLOOR,
                              V3_COVERAGE_POWER, validate_reward_version, validate_rho)
    default = CURRENT_REWARD_VERSION
    manifest = Path(manifest_path)
    inherited = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
    if manifest.is_file():
        previous = inherited.get("KEY_EVIDENCE_VERSION") or 1
        default = validate_reward_version(previous)
    version = validate_reward_version(requested or default, integrity_check=os.environ["INTEGRITY_CHECK"] == "1")
    if manifest.is_file() and version != default:
        sys.exit(f"Key evidence reward version differs from the inherited run ({default} -> {version})")
    if version in DISTRIBUTIONAL_VERSIONS:
        stored = inherited.get("KEY_EVIDENCE_RHO")
        saved_rho = validate_rho(DEFAULT_RHO if stored in (None, "") else stored)
        rho = validate_rho(requested_rho) if requested_rho else saved_rho
        if manifest.is_file() and rho != saved_rho:
            sys.exit(f"Key evidence rho differs from the inherited run ({saved_rho} -> {rho})")
        curve = (1.0 - rho, 1.0, rho)
    elif version in NO_CHECK_VERSIONS:
        curve = (V3_COVERAGE_FLOOR, V3_COVERAGE_POWER)
print(digest, version, *curve)
PY
)" || exit 1
  read -r REQUIRED_TEST_RUBRIC_SHA KEY_EVIDENCE_VERSION key_floor key_power KEY_EVIDENCE_RHO <<< "$rubric_info"
  if [[ "$KEY_EVIDENCE_VERSION" == 6 || "$KEY_EVIDENCE_VERSION" == 7 ]]; then
    ZERO_WORKUP_WRONG=0.0
  fi
  if [[ -n "$key_floor" ]]; then
    COVERAGE_FLOOR="$key_floor"
    COVERAGE_POWER="$key_power"
  fi
fi
if [[ -n "$expected_rubric_sha" && "$expected_rubric_sha" != "$REQUIRED_TEST_RUBRIC_SHA" ]]; then
  echo "Required-test rubric differs from the inherited run"
  exit 1
fi
if [[ -f "$KNOBS_GUARD" ]]; then
  python3 - "$KNOBS_GUARD" "$BLIND_CAP_MODE" "$MAX_ITEMS_PER_ACTION" "$METRIC" "$DELIVER_MODE" "$MAX_BATCHES_PER_ORDER" "$PEN_LOCAL" "$FORFEIT_PENALTY" "$GAMMA" "$CONCLUDE_MODE" "$ZERO_WORKUP_WRONG" "$JUDGES" "$RULE_VIOLATION" "$FORMAT_FAILURE" "${WAVED_DX:-0}" "$DX_ADV_SCALE" "$GIGPO_STD_FLOOR" "$RUN_GENERATION" <<'PY' || exit 1
import json, os, sys
k = json.load(open(sys.argv[1], encoding="utf-8"))
# The integrity check is the consultation itself -- its prompts, its tasks, its reward
# matrix and its step anchor -- so it is compared before any knob that follows from it.
# A knobs file without the key is a run from before the switch: it played WITH the check.
_ic_prev, _ic_cur = str(k.get("INTEGRITY_CHECK") or "1"), os.environ["INTEGRITY_CHECK"]
if _ic_prev != _ic_cur:
    sys.exit(f"FATAL integrity check changed mid-run: the run this resumes was launched with "
             f"INTEGRITY_CHECK={_ic_prev}, current={_ic_cur}. Pass INTEGRITY_CHECK={_ic_prev} to continue under the "
             f"original contract, or start a new lineage (fresh RUN_DIR, no RESUME_FROM from that run).")
# A knob that shapes the UPDATE but reprices no outcome may change mid-run *if* the
# relaunch registers itself as a new generation (RUN_GENERATION>0 with RESUME_FROM, the
# lineage block below). Rewards stay comparable across such a boundary, so the earlier
# steps keep their value; only the advantage scaling moved. Everything else here IS a
# price, and a mid-run change makes the two halves incommensurable, so it stays fatal
# however the relaunch is labelled.
GEN_WAIVABLE = {"GIGPO_STD_FLOOR"}
_gen = int(sys.argv[18] or 0)
if not k.get("CONCLUDE_MODE"):
    # the pre-budget-forcing cap path (workup menu open at 0 budget, forfeit plus an
    # unscored synthesized terminal) no longer exists, so it cannot be continued
    sys.exit("FATAL this RUN_DIR predates budget forcing (no CONCLUDE_MODE in launch_knobs.json); "
             "the pre-09-09 cap path no longer exists -- start a fresh RUN_DIR (RESUME_FROM=<ckpt> is fine)")
if k.get("NO_DX_FINAL") != "reject":
    # finals naming no disease are refused at emission; a RUN_DIR that trained with them
    # accepted (graded dx / defer_ook) cannot be continued under one contract
    sys.exit("FATAL this RUN_DIR predates or contradicts the no-diagnosis rule (launch_knobs.json NO_DX_FINAL is not 'reject'); "
             "start a fresh RUN_DIR (RESUME_FROM=<ckpt> is fine)")
import os
if os.environ.get("CASE_ENVIRONMENT", "legacy") != "legacy":
    import hashlib
    from pathlib import Path
    previous = (k.get("sha256") or {}).get("PACK_MANIFEST")
    current = hashlib.sha256(Path(os.environ["PACK_MANIFEST"]).read_bytes()).hexdigest()
    if previous and current != previous:
        sys.exit("FATAL resumed A4 patient pack, catalog, prompts or selector differs from the training manifest")
for key, prev, cur, hint in (("REQUIRED_TEST_RUBRIC_SHA", k.get("REQUIRED_TEST_RUBRIC_SHA") or "", os.environ["REQUIRED_TEST_RUBRIC_SHA"], "required-test rubric contents"),
                             ("MISSING_TEST_PENALTY", float(k.get("MISSING_TEST_PENALTY") or 0.25), float(os.environ["MISSING_TEST_PENALTY"]), "missing required-test reward"),
                             ("LOCAL_REDUNDANT_ORDERS", str(k.get("LOCAL_REDUNDANT_ORDERS") or "0"), os.environ["LOCAL_REDUNDANT_ORDERS"], "redundant order penalty"),
                             ("BLIND_CAP_MODE", k.get("BLIND_CAP_MODE") or "legacy", sys.argv[2] or "legacy", "reward contract"),
                             # which of an order's pictures ride the prompt (a run without the check; "" with it)
                             ("IMAGE_TOKEN_BUDGET", str(k.get("IMAGE_TOKEN_BUDGET") or ""), os.environ.get("IMAGE_TOKEN_BUDGET", ""), "env contract (picture budget of one prompt)"),
                             ("MAX_ITEMS_PER_ACTION", str(k.get("MAX_ITEMS_PER_ACTION") or "2"), sys.argv[3], "env contract (order cap)"),
                             ("PATIENT_MODEL", k.get("PATIENT_MODEL") or "gpt-4.1-mini", os.environ["PATIENT_MODEL"], "simulated patient"),
                             ("METRIC", k.get("METRIC") or "terminal", sys.argv[4], "checkpoint selection metric"),
                             ("DELIVER_MODE", k.get("DELIVER_MODE") or "legacy", sys.argv[5], "env contract (image delivery)"),
                             ("MAX_BATCHES_PER_ORDER", str(k.get("MAX_BATCHES_PER_ORDER") or "1"), sys.argv[6], "env contract (batches per order)"),
                             # the forfeit charging path, its magnitude and the A^S discount are all objective
                             ("PEN_LOCAL", str(k.get("PEN_LOCAL") or "0"), sys.argv[7], "penalty charging path (objective)"),
                             ("FORFEIT_PENALTY", str(float(k.get("FORFEIT_PENALTY") or -0.1)), str(float(sys.argv[8])), "forfeit magnitude (objective)"),
                             ("GAMMA", str(float(k.get("GAMMA") or 0.99)), str(float(sys.argv[9])), "A^S discount (objective)"),
                             ("CONCLUDE_MODE", k.get("CONCLUDE_MODE"), sys.argv[10], "env contract (budget forcing)"),
                             ("ZERO_WORKUP_WRONG", str(float(k.get("ZERO_WORKUP_WRONG") or 0)), str(float(sys.argv[11])), "zero-workup wrong dx price (objective)"),
                             # the judge IS the diagnosis reward: swapping it reprices every dx from that
                             # step on and invalidates the panel cache
                             ("JUDGES", k.get("JUDGES") or "gpt-4.1-mini", sys.argv[12], "diagnosis judge (reward)"),
                             ("RULE_VIOLATION", k.get("RULE_VIOLATION") or "forfeit", sys.argv[13], "env contract (rule refusals)"),
                             ("FORMAT_FAILURE", str(float(k.get("FORMAT_FAILURE") or 0)), str(float(sys.argv[14])), "format-failure price (objective)"),
                             ("WAVED_DX", str(float(k.get("WAVED_DX") or 0)), str(float(sys.argv[15])), "waved-through dx price (objective)"),
                             ("DX_ADV_SCALE", str(float(k.get("DX_ADV_SCALE") or 1.0)), str(float(sys.argv[16])), "dx advantage boost (objective)"),
                             # absent = a launch from before the floor knob = unfloored, which is what those
                             # runs actually played under, NOT the current launcher default
                             ("GIGPO_STD_FLOOR", str(float(k.get("GIGPO_STD_FLOOR") or 0)), str(float(sys.argv[17])), "advantage std floor (update)")):
    if prev != cur:
        if key in GEN_WAIVABLE and _gen > 0:
            print(f"WARNING {hint} changed mid-run: {key} {prev} -> {cur}, allowed because this relaunch is "
                  f"registered as generation {_gen}. Steps before it trained at {prev}; lineage.json and "
                  f"launch_knobs.gen{_gen}.json record the boundary. Rewards are unaffected.", file=sys.stderr)
            continue
        _esc = (f" To change it deliberately, relaunch as a new generation (RUN_GENERATION=<n> with "
                f"RESUME_FROM=<ckpt>), which records the boundary on the lineage." if key in GEN_WAIVABLE else "")
        sys.exit(f"FATAL {hint} changed mid-run: the run this resumes was launched with {key}={prev}, "
                 f"current={cur}. Pass {key}={prev} to continue under the original contract, or start a new "
                 f"lineage (fresh RUN_DIR, no RESUME_FROM from that run).{_esc}")
PY
fi
# Placed AFTER the contract guard so a resume the guard refuses never touches
# lineage.json. The curriculum ingests only lineage records: the supervisor writes them,
# and a manual RUN_GENERATION>0 launch registers itself here.
if [[ "$RUN_GENERATION" != "0" && -n "$RESUME_FROM" ]]; then      # an explicit named-checkpoint relaunch only
  mkdir -p "$RUN_DIR"
  python3 - "$RUN_DIR/lineage.json" "$RUN_GENERATION" "${RESUME_FROM:-}" <<'PY'
import json, os, sys
p, gen, rf = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"lineage": [{"from_step": 0, "generation": 0}]}
if not any(int(e["generation"]) == gen for e in d["lineage"]):
    step = int(rf.rstrip("/").split("global_step_")[-1]) if "global_step_" in rf else 0
    d["lineage"].append({"from_step": step, "generation": gen})
    json.dump(d, open(p + ".tmp", "w", encoding="utf-8"), indent=1); os.replace(p + ".tmp", p)
    print(f"lineage: registered generation {gen} from step {step}")
PY
fi
# Code identity: the git sha of the GRPO tree when it is a checkout, else GRPO/CODE_SHA
# written by the bootstrap, else unknown. Stamped into launch_knobs.json and appended to
# code_sha.log, which is append-only -- a same-generation resume under new code rewrites
# launch_knobs.gen<N>.json but the log keeps every launch.
if git -C "$GRPO_HOME" rev-parse --verify HEAD >/dev/null 2>&1; then
  CODE_SHA="$(git -C "$GRPO_HOME" rev-parse HEAD)"
  if [[ -z "$(git -C "$GRPO_HOME" status --porcelain --untracked-files=no -- . 2>/dev/null)" ]]; then CODE_DIRTY=0; else CODE_DIRTY=1; fi
elif [[ -s "$GRPO_HOME/CODE_SHA" ]]; then
  CODE_SHA="$(head -1 "$GRPO_HOME/CODE_SHA")"; CODE_DIRTY=unknown
else
  CODE_SHA=unknown; CODE_DIRTY=unknown
fi
export CODE_SHA CODE_DIRTY
echo "$(date -u +%FT%TZ) gen${RUN_GENERATION} code_sha=$CODE_SHA dirty=$CODE_DIRTY resume_from=${RESUME_FROM:-}" >> "$RUN_DIR/code_sha.log"
echo "code: $CODE_SHA (dirty=$CODE_DIRTY)"
# Launch provenance: every knob the run depends on plus sha256 of the data-contract
# files. Written twice -- the canonical file the guard above reads, and a per-generation
# copy, so a supervisor relaunch cannot erase what earlier generations ran with.
python3 - "$RUN_DIR/launch_knobs.gen${RUN_GENERATION}.json" <<'PY'
import json, os, sys, hashlib
def sha(p):
    if not p or not os.path.isfile(p): return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
keys = ["ALGO","SEED_IDX","MASTER_SEED","SFT_CKPT","POOL","VAL_POOL","VAL_POOL_B","SCHEDULE","TOTAL_STEPS","BATCH_TASKS","GROUP_N",
        "VAL_ROWS","VAL_TASKS","TEST_FREQ","SAVE_FREQ","MAX_KEEP","RETAIN",
        "VAL_ONLY","RESUME_FROM","RUN_GENERATION","PPO_MICRO","ENTROPY_COEFF","REF_DTYPE","FILTER_GROUPS","MAX_GEN_BATCHES","LR","KL_COEF","DONOR_LIST","DONOR_LIST_VAL","PACK_MANIFEST","PANEL_ASSETS","PANEL_POLICY","MAX_ITEMS_PER_ACTION","BLIND_CAP_MODE","ANCHOR_MODE","FALSE_MISMATCH","FALSE_OOK","ZERO_WORKUP_WRONG","FORMAT_FAILURE","WAVED_DX","COVERAGE_FLOOR","COVERAGE_POWER","GIGPO_MODE","GIGPO_STD_FLOOR","STEP_ADV_W","DX_ADV_SCALE","RESUME_MODE","METRIC",
        "DELIVER_MODE","DELIVER_CHUNK","MAX_BATCHES_PER_ORDER","ENV_MAX_STEPS",
        "PEN_LOCAL","PEN_COEF","FORFEIT_PENALTY","PENALIZE_UNAVAILABLE_ORDERS","GAMMA","CONCLUDE_MODE","NO_DX_FINAL","RULE_VIOLATION","INTEGRITY_CHECK",
        "IMAGE_TOKEN_BUDGET","MAX_PROMPT_LEN","PROMPT_TEXT_RESERVE","MAX_MODEL_LEN","MAX_RESP_LEN",
        "REQUIRED_TEST_RUBRICS","REQUIRED_TEST_RUBRIC_SHA","KEY_EVIDENCE_VERSION","KEY_EVIDENCE_RHO","MISSING_TEST_PENALTY","LOCAL_REDUNDANT_ORDERS",
        "JUDGE","JUDGES","PATIENT_MODEL","CODE_SHA","CODE_DIRTY","CASE_ENVIRONMENT",
        "A4_HOME","A4_SOURCE","A4_DATA","A4_CATALOG","PROFILES","IMAGES_DIR","PANEL_ASSETS_DIR","GIGPO_V2_POLICY_SHA",
        "ROLLOUT_SCHEDULE","ROLLOUT_ENGINE_SESSION","ROLLOUT_LINGER_S","ROLLOUT_TIMING",
        "SEARCH_URL","SEARCH_CONTRACT","SEARCH_SOURCES"]
out = {k: os.environ.get(k) for k in keys}
out["sha256"] = {k: sha(os.environ.get(k)) for k in ("POOL","VAL_POOL","VAL_POOL_B","SCHEDULE","DONOR_LIST","DONOR_LIST_VAL","PANEL_ASSETS","PACK_MANIFEST")}
json.dump(out, open(sys.argv[1], "w"), indent=1)
PY
cp -f "$RUN_DIR/launch_knobs.gen${RUN_GENERATION}.json" "$RUN_DIR/launch_knobs.json"
setsid python3 -m verl.trainer.main_ppo \
  "${ADV[@]}" \
  algorithm.gamma="$GAMMA" \
  algorithm.use_kl_in_reward=False \
  algorithm.filter_groups.enable="$FILTER_GROUPS" \
  algorithm.filter_groups.max_num_gen_batches="$MAX_GEN_BATCHES" \
  actor_rollout_ref.model.path="$SFT_CKPT" \
  actor_rollout_ref.model.use_remove_padding="${REMOVE_PADDING:-True}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr="$LR" \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="$KL_COEF" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.clip_ratio_low="$CLIP_LOW" \
  actor_rollout_ref.actor.clip_ratio_high="$CLIP_HIGH" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$PPO_MINI" \
  actor_rollout_ref.actor.entropy_coeff="$ENTROPY_COEFF" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$PPO_MICRO" \
  actor_rollout_ref.actor.use_invalid_action_penalty="$USE_INVALID_PENALTY" \
  actor_rollout_ref.actor.invalid_action_penalty_coef="$PEN_COEF" \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.multi_turn.enable=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$PPO_MICRO" \
  actor_rollout_ref.rollout.max_model_len="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_MODEL_LEN" \
  actor_rollout_ref.rollout.gpu_memory_utilization="$GPU_MEM_UTIL" \
  actor_rollout_ref.rollout.enforce_eager="$ENFORCE_EAGER" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$PPO_MICRO" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  ${REF_DTYPE:++actor_rollout_ref.ref.fsdp_config.model_dtype="$REF_DTYPE"} \
  data.train_batch_size="$BATCH_TASKS" \
  data.val_batch_size="$VAL_TASKS" \
  data.max_prompt_length="$MAX_PROMPT_LEN" \
  data.max_response_length="$MAX_RESP_LEN" \
  +data.dataloader_num_workers=0 \
  env.env_name=sp_consult \
  env.seed="$MASTER_SEED" \
  env.rollout.n="$GROUP_N" \
  env.max_steps="$ENV_MAX_STEPS" \
  +env.rollout_schedule="$ROLLOUT_SCHEDULE" \
  +env.rollout_engine_session="$ROLLOUT_ENGINE_SESSION" \
  +env.rollout_linger_s="$ROLLOUT_LINGER_S" \
  +env.rollout_timing="$ROLLOUT_TIMING" \
  +env.sp_consult.profiles="$PROFILES" \
  +env.sp_consult.case_environment="$CASE_ENVIRONMENT" \
  +env.sp_consult.penalize_unavailable_orders="${PENALIZE_UNAVAILABLE_ORDERS:-0}" \
  ${A4_HOME:++env.sp_consult.a4_home="$A4_HOME"} \
  ${A4_CATALOG:++env.sp_consult.a4_catalog="$A4_CATALOG"} \
  +env.sp_consult.out_dir="$RUN_DIR/episodes" \
  +env.sp_consult.records_out="$RUN_DIR/slim_records.jsonl" \
  +env.sp_consult.patient_model="$PATIENT_MODEL" \
  +env.sp_consult.patient_temperature="$PATIENT_TEMP" \
  +env.sp_consult.search_url="$SEARCH_URL" \
  +env.sp_consult.images_dir="$IMAGES_DIR" \
  +env.sp_consult.post_baseline="$POST_BASELINE" \
  +env.sp_consult.identity_anchor="$IDENTITY_ANCHOR" \
  +env.sp_consult.anchor_mode="$ANCHOR_MODE" \
  +env.sp_consult.invalid_penalty="$FORFEIT_PENALTY" \
  +env.sp_consult.local_penalty="$PEN_LOCAL" \
  +env.sp_consult.conclude_mode="$CONCLUDE_MODE" \
  +env.sp_consult.rule_violation="$RULE_VIOLATION" \
  ${REQUIRED_TEST_RUBRICS:++env.sp_consult.required_test_rubrics="$REQUIRED_TEST_RUBRICS"} \
  ${REQUIRED_TEST_RUBRIC_SHA:++env.sp_consult.required_test_rubric_sha="$REQUIRED_TEST_RUBRIC_SHA"} \
  ${KEY_EVIDENCE_VERSION:++env.sp_consult.key_evidence_version="$KEY_EVIDENCE_VERSION"} \
  ${KEY_EVIDENCE_RHO:++env.sp_consult.key_evidence_rho="$KEY_EVIDENCE_RHO"} \
  +env.sp_consult.missing_test_penalty="$MISSING_TEST_PENALTY" \
  +env.sp_consult.local_redundant_orders="$LOCAL_REDUNDANT_ORDERS" \
  +env.sp_consult.coverage_floor="$COVERAGE_FLOOR" \
  +env.sp_consult.coverage_power="$COVERAGE_POWER" \
  +env.sp_consult.judge="$JUDGE" \
  +env.sp_consult.judges="$JUDGES" \
  +env.sp_consult.judge_parse_retries="$JUDGE_PARSE_RETRIES" \
  +env.sp_consult.judge_flag_halt_share="$FLAG_HALT_SHARE" \
  +env.sp_consult.medgemma_url="$MEDGEMMA_URL" \
  +env.sp_consult.medgemma_model="$MEDGEMMA_MODEL" \
  +env.sp_consult.judge_concurrency="$JUDGE_CONCURRENCY" \
  +env.sp_consult.judge_cache="$RUN_DIR/panel_cache.jsonl" \
  +env.sp_consult.judge_raw_out="$RUN_DIR/panel_raw.jsonl" \
  +env.sp_consult.panel_policy="$PANEL_POLICY" \
  ${PANEL_ASSETS:++env.sp_consult.panel_assets="$PANEL_ASSETS"} \
  ${PANEL_ASSETS_DIR:++env.sp_consult.panel_assets_dir="$PANEL_ASSETS_DIR"} \
  ${DONOR_LIST:++env.sp_consult.donor_list="$DONOR_LIST"} \
  ${DONOR_LIST_VAL:++env.sp_consult.donor_list_val="$DONOR_LIST_VAL"} \
  ${MAX_ITEMS_PER_ACTION:++env.sp_consult.max_items_per_action="$MAX_ITEMS_PER_ACTION"} \
  +env.sp_consult.deliver_mode="$DELIVER_MODE" \
  +env.sp_consult.deliver_chunk="$DELIVER_CHUNK" \
  +env.sp_consult.max_batches_per_order="$MAX_BATCHES_PER_ORDER" \
  ${BLIND_CAP_MODE:++env.sp_consult.blind_cap_mode="$BLIND_CAP_MODE"} \
  ${FALSE_MISMATCH:++env.sp_consult.false_mismatch="$FALSE_MISMATCH"} \
  ${FALSE_OOK:++env.sp_consult.false_ook="$FALSE_OOK"} \
  +env.sp_consult.zero_workup_wrong="$ZERO_WORKUP_WRONG" \
  +env.sp_consult.format_failure="$FORMAT_FAILURE" \
  ${WAVED_DX:++env.sp_consult.waved_dx="$WAVED_DX"} \
  $INTEGRITY_ARG \
  +env.sp_consult.donor_min_per_category="$DONOR_MIN_PER_CATEGORY" \
  +env.sp_consult.run_generation="$RUN_GENERATION" \
  +curriculum.pool="$POOL" \
  ${VAL_POOL:++curriculum.val_pool="$VAL_POOL"} \
  +curriculum.allow_val_overlap="${ALLOW_VAL_OVERLAP:-false}" \
  +curriculum.schedule="$SCHEDULE" \
  +curriculum.state_dir="$RUN_DIR/curriculum" \
  +curriculum.seed="$MASTER_SEED" \
  trainer.total_training_steps="$TOTAL_STEPS" \
  trainer.total_epochs=1000 \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.test_freq="$TEST_FREQ" \
  trainer.max_actor_ckpt_to_keep="$MAX_KEEP" \
  trainer.resume_mode="$RESUME_MODE" \
  ${RESUME_FROM:+trainer.resume_from_path="$RESUME_FROM"} \
  trainer.val_before_train="$VAL_BEFORE_TRAIN" \
  trainer.default_local_dir="$RUN_DIR/ckpt" \
  trainer.n_gpus_per_node="$NGPU" \
  trainer.nnodes="$NNODES" \
  trainer.logger='["console"]' \
  trainer.project_name="trustmed_rl_${ALGO}" \
  trainer.experiment_name="$RUN_TAG" \
  $VAL_ONLY_ARG \
  >> "$RUN_DIR/train.log" 2>&1 &
TRAINER_PID=$!
# The trainer runs in its own session (setsid above), so the monitor can end the run
# cleanly by signalling the whole process group -- Ray driver and workers -- once a
# checkpoint is complete.
sleep 2; TRAINER_PGID=$(ps -o pgid= -p "$TRAINER_PID" | tr -d " ")
echo "$TRAINER_PGID" > "$RUN_DIR/trainer.pgid"
echo "trainer pid $TRAINER_PID pgid $TRAINER_PGID (log: $RUN_DIR/train.log)"
RETAIN_PID=""
if [[ "$RETAIN" == "1" ]]; then
  python3 "$GRPO_HOME/launch/retain_checkpoints.py" --run-dir "$RUN_DIR" --sft-ckpt "$SFT_CKPT" --max-steps "$TOTAL_STEPS" \
    ${VAL_POOL:+--val-pool "$VAL_POOL"} --keep-best "${KEEP_BEST:-3}" --metric "$RETAIN_METRIC" --pin-json "$RUN_DIR/supervisor.json" \
    >> "$RUN_DIR/retain.log" 2>&1 &
  RETAIN_PID=$!
  echo "checkpoint retention daemon pid $RETAIN_PID (merged bf16 under $RUN_DIR/retained/)"
fi
set +e
wait "$TRAINER_PID"; TRAINER_RC=$?
set -e
if [[ -n "$RETAIN_PID" ]]; then
  # let the daemon retain the final checkpoint (bounded), then stop it
  RETAIN_GRACE="${RETAIN_GRACE:-3600}"; waited=0
  while kill -0 "$RETAIN_PID" 2>/dev/null && (( waited < RETAIN_GRACE )); do sleep 15; waited=$((waited + 15)); done
  if ! kill -0 "$RETAIN_PID" 2>/dev/null; then set +e; wait "$RETAIN_PID"; RETAIN_RC=$?; set -e; echo "retention daemon exited with rc $RETAIN_RC"; fi
  kill "$RETAIN_PID" 2>/dev/null || true
  echo "retained checkpoints: $(python3 -c "import json,sys; print(sorted(json.load(open(sys.argv[1])).get('steps', {})))" "$RUN_DIR/retained/retained.json" 2>/dev/null || echo none)"
fi
echo "trainer exit $TRAINER_RC"
exit "$TRAINER_RC"

# ----------------------------------------------------------------------------
# Notes
# - actor rollout.n stays 1; grouping is env.rollout.n (the fork asserts n == 1 in main_ppo).
# - env.max_steps is the loop-guard bound under the largest caps, derived in section 10;
#   the per-step guard rides in meta_info.
# - identity_anchor MUST equal the value the SFT family behind $SFT_CKPT was collected
#   under. r_ook and the corrupt quotas ramp inside the curriculum; LR and KL are NOT
#   co-annealed with the phase caps.
# ----------------------------------------------------------------------------
