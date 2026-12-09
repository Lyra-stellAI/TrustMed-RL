#!/usr/bin/env bash
# 一个 arm 跑 OOD 数据集 × N 个 pass。默认两个 AgentClinic 语料（medqa nejm）；
# OOD_DATASETS 可加 mtmeddialog（无查体、无检验、无图，分数不能与前两者平均，只能单独成行）。
#
#   bash ood/run_arm.sh <arm-id> <doctor-base-url> [passes] [workers]
#
# 例：
#   bash ood/run_arm.sh qwen3-vl-8b-instruct http://127.0.0.1:8000/v1 3
#   bash ood/run_arm.sh gpt-4.1-mini "" 3 4                          # API arm，base-url 留空
#   OOD_DATASETS="medqa nejm mtmeddialog" bash ood/run_arm.sh <arm> <url> 3
#   OOD_DATASETS=mtmeddialog bash ood/run_arm.sh <arm> <url> 1        # 只跑 MTMedDialog
#   bash ood/run_medqa.sh <arm> <url> 3                                # 只跑 MedQA（consult 不在菜单上）
#   bash ood/run_nejm.sh <arm> <url> 3                                 # 只跑 NEJM（全菜单，先查图片）
#   bash ood/run_mtmeddialog.sh <arm> <url> 3                          # 只跑 MTMedDialog（只有问诊）
# 三个单数据集脚本都只是把 OOD_DATASETS 钉死后调用本文件；契约、种子、断点续跑全在这里。
#
# 可断点续跑：已经在 trajectories.jsonl 里的病例会被 sp_consult 自己跳过，
# 中断后重跑同一条命令只补缺口，不会重复付费。
#
# 路径全部相对本脚本解析，换机器不用改。
set -uo pipefail

ARM="${1:?用法: bash ood/run_arm.sh <arm-id> <doctor-base-url|''> [passes] [workers]}"
URL="${2-}"
PASSES="${3:-3}"
WORKERS="${4:-24}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../code/ood
CODE="$(dirname "$HERE")"                              # .../code
ROOT="$(dirname "$CODE")"                              # bundle 根

PY="${PYTHON:-python}"
OUT="${OOD_OUT:-$ROOT/runs_ood}"
IMAGES="${OOD_IMAGES:-$ROOT/images_ood/nejm}"
SEARCH="${SEARCH_URL:-}"
BASE_SEED="${BASE_SEED:-20260814}"
LOGDIR="$OUT/_logs"
mkdir -p "$LOGDIR"

# 病人模拟器要 OPENAI_API_KEY；本地 vLLM 医生要 DOCTOR_API_KEY。
# 两者都可以从 bundle 根的 .env 里取，命令行环境变量优先。
if [ -f "$ROOT/.env" ]; then
  for K in OPENAI_API_KEY DOCTOR_API_KEY VLLM_API_KEY; do
    CUR="$(printenv "$K" || true)"
    if [ -z "$CUR" ]; then
      V="$(grep "^$K=" "$ROOT/.env" | head -1 | cut -d= -f2- | tr -d '\r' | xargs || true)"
      [ -n "$V" ] && export "$K=$V"
    fi
  done
fi
[ -z "${DOCTOR_API_KEY-}" ] && [ -n "${VLLM_API_KEY-}" ] && export DOCTOR_API_KEY="$VLLM_API_KEY"
if [ -z "${OPENAI_API_KEY-}" ]; then
  echo "错误：OPENAI_API_KEY 未设置。标准化病人用 gpt-4.1-mini，两个数据集都需要它。" >&2
  exit 2
fi

echo "arm=$ARM  url=${URL:-<OpenAI API>}  passes=$PASSES  workers=$WORKERS"
echo "out=$OUT  images=$IMAGES  search=${SEARCH:-<关闭>}"
echo

cd "$CODE" || exit 1
PASS_START="${PASS_START:-0}"   # extra passes for an arm whose pass0 exists elsewhere: PASS_START=1 PASSES=3
for P in $(seq $PASS_START $((PASSES-1))); do
  SEED=$((BASE_SEED+P))
  for DS in ${OOD_DATASETS:-medqa nejm}; do
    ARGS=(--dataset "$DS" --doctor-model "$ARM"
          --profiles "$ROOT/data/ood/${DS}_profiles.jsonl"
          --out "$OUT/$DS/$ARM/pass$P"
          --doctor-temperature 0.7 --doctor-seed "$SEED" --patient-seed "$SEED"
          --workers "$WORKERS")
    [ -n "$URL" ]    && ARGS+=(--doctor-base-url "$URL")
    [ -n "$SEARCH" ] && ARGS+=(--search-url "$SEARCH")
    # per-arm client extra_body from the matrix (Hulu-Med: {"chat_template_kwargs":{"image_token":"<image>"}}), 2026-09-25
    [ -n "${OOD_DOCTOR_EXTRA_BODY:-}" ] && ARGS+=(--doctor-extra-body "$OOD_DOCTOR_EXTRA_BODY")
    [ "$DS" = nejm ] && ARGS+=(--images-dir "$IMAGES")
    LOG="$LOGDIR/${ARM}_${DS}_pass${P}.log"
    echo "[$(date +%H:%M:%S)] === $ARM · $DS · pass$P (seed $SEED)"
    "$PY" -u ood/run_ood.py "${ARGS[@]}" >>"$LOG" 2>&1
    RC=$?
    N=$(wc -l < "$OUT/$DS/$ARM/pass$P/trajectories.jsonl" 2>/dev/null || echo 0)
    echo "[$(date +%H:%M:%S)]     exit=$RC  episodes=$N  log=$LOG"
    [ "$RC" -ne 0 ] && echo "[$(date +%H:%M:%S)]     ↑ 非零退出，日志尾部：" && tail -5 "$LOG"
  done
done
echo "[$(date +%H:%M:%S)] === $ARM 全部完成 ==="
