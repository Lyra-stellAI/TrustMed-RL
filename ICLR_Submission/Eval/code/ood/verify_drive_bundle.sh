#!/usr/bin/env bash
# 验证一份刚下载的 bundle 是否完整可跑（ood_evaluation）。
#
#   bash code/ood/verify_drive_bundle.sh              # 只做零成本检查
#   bash code/ood/verify_drive_bundle.sh --smoke      # 额外跑 2+2 例端到端（几分钱）
#
# 「bundle 根」= 有 code/ 的那一层：GitHub Trustmed-RL/TrustMed-RL main 的 Eval/，
# 或组内发的 baseline bundle。本包（code/ood + data/ood）解压在那里。
#
# 全程不需要 GPU。--smoke 用 OpenAI API 当医生模型，不碰显卡，所以可以在
# 本地 vLLM 正在跑别的任务时安全执行。
#
# 退出码 0 = 全部通过；非 0 = 有硬性检查失败（数量即退出码）。
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # <bundle>/code/ood
CODE="$(dirname "$HERE")"                              # <bundle>/code
ROOT="$(dirname "$CODE")"                              # <bundle>
# 解释器自动探测：$PYTHON > venv > python3 > python。很多机器上没有裸 `python`，
# 而一个找不到的解释器会让下面每一项都以「缺少 pandas」的形式失败 —— 那是最误导
# 人的一种报错，所以这里提前定死并报清楚。
pick_python() {
  local c cands=()
  # 候选顺序：显式指定 > 当前激活的 venv > bundle 内/旁的 venv > python3 > python
  for c in "${PYTHON-}" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" \
           "$ROOT/code/.venv/bin/python" "$ROOT/.venv/bin/python" \
           "$(dirname "$ROOT")/.venv/bin/python" python3 python; do
    [ -n "$c" ] && cands+=("$c")
  done
  # 第一轮：挑一个真的装了依赖的（否则每一项都会以「缺少 pandas」的形式失败，
  # 而真正的问题是选错了解释器 —— 那是最误导人的一种报错）
  for c in "${cands[@]}"; do
    command -v "$c" >/dev/null 2>&1 || continue
    if "$c" -c 'import sys,pandas,openai,dotenv; sys.exit(0 if sys.version_info>=(3,10) else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  # 第二轮：退而求其次，找个能跑的，让「依赖」那一节去报缺什么
  for c in "${cands[@]}"; do
    command -v "$c" >/dev/null 2>&1 || continue
    if "$c" -c 'import sys; sys.exit(0 if sys.version_info>=(3,10) else 1)' 2>/dev/null; then
      echo "$c"; return 0
    fi
  done
  return 1
}
if ! PY="$(pick_python)"; then
  echo "错误：找不到可用的 Python (>=3.10)。" >&2
  echo "      用 PYTHON=/path/to/python bash code/ood/verify_drive_bundle.sh 指定。" >&2
  exit 1
fi
SMOKE=0
[ "${1-}" = "--smoke" ] && SMOKE=1
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

PASS=0; FAIL=0; WARN=0
ok()   { printf '  \033[32mPASS\033[0m  %s\n' "$1"; PASS=$((PASS+1)); }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$1"; [ -n "${2-}" ] && printf '        %s\n' "$2"; FAIL=$((FAIL+1)); }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$1"; [ -n "${2-}" ] && printf '        %s\n' "$2"; WARN=$((WARN+1)); }
head_() { printf '\n\033[1m%s\033[0m\n' "$1"; }

echo "bundle 根目录: $ROOT"
echo "解释器:        $PY  ($("$PY" -V 2>&1))"
if ! "$PY" -c "import pandas" 2>/dev/null; then
  echo "               ↑ 这个解释器没装依赖。若你的环境在别处，用："
  echo "                 PYTHON=/path/to/venv/bin/python bash code/ood/verify_drive_bundle.sh"
fi
[ $SMOKE -eq 1 ] && echo "模式:          零成本检查 + 端到端烟测（会调用 OpenAI API）" \
                 || echo "模式:          仅零成本检查（加 --smoke 可做端到端）"

# ---------------------------------------------------------------- 1. 文件
head_ "1 · 文件清单"
need_file() {  # 路径 说明 [最小字节数]
  local p="$ROOT/$1"
  if [ ! -f "$p" ]; then bad "$1 缺失" "$2"; return; fi
  local sz; sz=$(stat -c%s "$p" 2>/dev/null || stat -f%z "$p" 2>/dev/null || echo 0)
  if [ -n "${3-}" ] && [ "$sz" -lt "$3" ]; then
    bad "$1 大小异常（$sz 字节，预期 >$3）" "下载可能被截断"
  else
    ok "$1  ($(numfmt --to=iec "$sz" 2>/dev/null || echo "$sz B"))"
  fi
}
need_dir() {   # 路径 说明 最少文件数
  local p="$ROOT/$1"
  if [ ! -d "$p" ]; then bad "$1/ 缺失" "$2"; return; fi
  local n; n=$(find "$p" -type f 2>/dev/null | wc -l)
  if [ "$n" -lt "$3" ]; then bad "$1/ 只有 $n 个文件（预期 ≥$3）" "$2"
  else ok "$1/  ($n 个文件)"; fi
}

# 两种形态：完整 bundle（主流程 + OOD），或独立 OOD 包（只有 OOD 需要的东西）。
# 独立包里没有 2500 例的 parquet、15,625 张裁剪图、腐蚀捐赠图 —— 那些是主流程用的，
# 跑 OOD 一个都不需要。认错形态会给出一屏无意义的红色。
if [ -f "$ROOT/data/test_profiles.parquet" ]; then MODE=full; else MODE=ood; fi
if [ "$MODE" = ood ]; then
  echo "  形态: 独立 OOD 包（无主流程数据，属正常）"
  need_file data/ood/medqa_profiles.jsonl "OOD MedQA 214 例" 100000
  need_file data/ood/nejm_profiles.jsonl  "OOD NEJM 101 例"  100000
  need_file data/ood/mtmeddialog_profiles.jsonl "OOD MTMedDialog 1,750 例" 1000000
  if [ -f "$ROOT/ontology_local.db" ]; then
    need_file ontology_local.db "打分必需的本体库" 100000000
  else
    warn "ontology_local.db 不在" "只跑轨迹不用它；要打分则需单独下载并放到 bundle 根"
  fi
  if [ -d "$ROOT/images_ood/nejm" ]; then
    n=$(find "$ROOT/images_ood/nejm" -type f | wc -l)
    [ "$n" -ge 101 ] && ok "images_ood/nejm/  ($n 张)" \
      || warn "images_ood/nejm/ 只有 $n 张（应为 101）" "跑 nejm 前执行 ood/fetch_nejm_images.py"
  else
    warn "images_ood/nejm/ 不存在" "跑 nejm 前执行 ood/fetch_nejm_images.py；只跑 medqa 可忽略"
  fi
else
  echo "  形态: 完整 bundle"
need_file data/test_profiles.parquet   "主流程的病例档案"            1000000
need_file data/test.parquet            "测试集元数据"                1000000
need_file data/test_pmcids.FROZEN.txt  "冻结的病例 id 列表"          1000
need_file data/panel_assets.parquet    "裁剪图注册表"                1000000
need_file data/mismatch_manifest.json  "腐蚀清单"                    1000
need_file ontology_local.db            "打分必需的本体库（843 MB）"  100000000
need_dir  images/Image             "crops_only 服务的单 panel 裁剪图；最容易传丢的一项" 10000
need_dir  images/RareArena_images  "整版原图"                                          5000
need_dir  corruption/integrity_gate_v2/donors "mismatch 段的捐赠图（donors_v2.tar 解压后）" 100
need_dir  data/frozen_inputs       "冻结输入"                                          1
fi
# OOD 数据（完整 bundle 形态下是可选的）
if [ "$MODE" = full ] && [ -d "$ROOT/data/ood" ]; then
  need_file data/ood/medqa_profiles.jsonl "OOD MedQA 214 例" 100000
  need_file data/ood/nejm_profiles.jsonl  "OOD NEJM 101 例"  100000
  if [ -d "$ROOT/images_ood/nejm" ]; then
    n=$(find "$ROOT/images_ood/nejm" -type f | wc -l)
    [ "$n" -ge 101 ] && ok "images_ood/nejm/  ($n 张)" \
      || warn "images_ood/nejm/ 只有 $n 张（应为 101）" "跑 nejm 前先执行 ood/fetch_nejm_images.py"
  else
    warn "images_ood/nejm/ 不存在" "只跑 medqa 的话可以忽略；跑 nejm 前执行 ood/fetch_nejm_images.py"
  fi
elif [ "$MODE" = full ]; then
  warn "data/ood/ 不存在" "没解压 trustmed-ood 包；只验证主流程的话可以忽略"
fi

# ---------------------------------------------------------------- 2. 依赖
head_ "2 · Python 依赖"
for M in pandas pyarrow numpy openai dotenv pytest; do
  if "$PY" -c "import $M" 2>/dev/null; then ok "import $M"
  else bad "$PY 里没有 $M" "$PY -m pip install pandas pyarrow numpy openai python-dotenv pytest"; fi
done

# ---------------------------------------------------------------- 3. 离线自检
head_ "3 · 离线自检（不需要网络和 key）"
cd "$CODE" || exit 1
if [ ! -d tests ]; then
  echo "  跳过 pytest tests/（独立 OOD 包不含主流程测试）"
elif "$PY" -m pytest tests/ -q >"$TMP/t1.log" 2>&1; then
  ok "pytest tests/  ($(grep -oE '[0-9]+ passed' "$TMP/t1.log" | head -1))"
else
  FAILED=$(grep -oE '^FAILED [^ ]+' "$TMP/t1.log" | sed 's/^FAILED //')
  NCORE=$(echo "$FAILED" | grep -vc 'tests/test_baselines_' || true)
  R=$(grep -oE '[0-9]+ failed, [0-9]+ passed' "$TMP/t1.log" | head -1)
  # tests/test_baselines_* 钉的是打分/矩阵这一层的本地配置（judge 名单、
  # MIN_PANEL_JUDGES、模型矩阵的环境变量）——每个组都会按自己的打分方案调它，
  # 调完这些测试就红。那不代表 harness 坏了。核心环境的测试红了才是硬伤。
  if [ "${NCORE:-0}" -eq 0 ]; then
    warn "pytest tests/ 有失败但全在打分/矩阵配置层 ($R)" \
         "如果你改过 baselines/common.py 的 MIN_PANEL_JUDGES 或 model_matrix，这是预期的"
  else
    bad "pytest tests/ 失败，其中 $NCORE 项在核心 harness ($R)"
  fi
  echo "$FAILED" | sed 's/^/          · /'
fi
if [ -d ood ]; then
  if "$PY" -m pytest ood -q >"$TMP/t2.log" 2>&1; then
    ok "pytest ood/  ($(grep -oE '[0-9]+ passed' "$TMP/t2.log" | head -1))"
  else
    bad "pytest ood/ 失败" ; tail -12 "$TMP/t2.log" | sed 's/^/        /'
  fi
  if "$PY" ood/agentclinic_convert.py selftest >"$TMP/t3.log" 2>&1; then
    ok "转换器 selftest  ($(tail -1 "$TMP/t3.log"))"
  else bad "转换器 selftest 失败"; tail -5 "$TMP/t3.log" | sed 's/^/        /'; fi
  if "$PY" ood/mtmeddialog_convert.py selftest >"$TMP/t4.log" 2>&1; then
    ok "MTMedDialog 转换器 selftest  ($(tail -1 "$TMP/t4.log"))"
  else bad "MTMedDialog 转换器 selftest 失败"; tail -5 "$TMP/t4.log" | sed 's/^/        /'; fi
fi

# ---------------------------------------------------------------- 4. 数据可用性
head_ "4 · 数据可用性审计（不跑 episode、不花钱）"
if [ "$MODE" = ood ]; then
  echo "  跳过 panel-coverage（独立 OOD 包无主流程影像；OOD 不用裁剪图注册表）"
elif "$PY" run_baseline.py --doctor-model _probe \
      --profiles "$ROOT/data/test_profiles.parquet" \
      --panel-assets "$ROOT/data/panel_assets.parquet" \
      --panel-assets-dir "$ROOT/images/Image" \
      --out "$TMP/cov" --panel-coverage >"$TMP/cov.log" 2>&1; then
  # 报告里的关键数字：有多少 imaged 记录真的能拿到裁剪图
  SUM=$(grep -oE '"(crop|single_plate|composite_plate|unbound|missing_file)": *[0-9]+' "$TMP/cov.log" | tr '\n' ' ')
  ok "panel-coverage 通过"
  [ -n "$SUM" ] && printf '        %s\n' "$SUM"
  if grep -qE '"missing_file": *[1-9]' "$TMP/cov.log"; then
    warn "有 missing_file>0" "注册表绑定了、但裁剪图不在树里 —— images/Image 传输不完整"
  fi
else
  bad "panel-coverage 失败" "test_profiles / panel_assets / images/Image 三者对不上"
  tail -12 "$TMP/cov.log" | sed 's/^/        /'
fi
if [ -f "$ROOT/data/ood/medqa_profiles.jsonl" ]; then
  if "$PY" ood/run_ood.py --dataset medqa --doctor-model _probe \
        --profiles "$ROOT/data/ood/medqa_profiles.jsonl" \
        --out "$TMP/dry" --dry-run >"$TMP/dry.log" 2>&1; then
    ok "OOD dry-run 通过  ($(grep -oE 'limit=[0-9]+' "$TMP/dry.log" | head -1))"
  else bad "OOD dry-run 失败"; tail -8 "$TMP/dry.log" | sed 's/^/        /'; fi
  # 打分管线（judge_pairs 之上的 protocol 层）：空轨迹文件上 dry-run，零成本
  mkdir -p "$TMP/runs_ood/medqa/_probe/pass0" && : > "$TMP/runs_ood/medqa/_probe/pass0/trajectories.jsonl"
  if "$PY" ood/score_ood.py --records "$TMP/runs_ood/medqa/_probe/pass0/trajectories.jsonl" \
        --profiles "$ROOT/data/ood/medqa_profiles.jsonl" --dry-run >"$TMP/score.log" 2>&1; then
    ok "score_ood dry-run 通过  ($(grep -oE 'protocol [a-z0-9-]+' "$TMP/score.log" | head -1))"
  else bad "score_ood dry-run 失败"; tail -8 "$TMP/score.log" | sed 's/^/        /'; fi
fi

# ---------------------------------------------------------------- 5. 端到端
if [ $SMOKE -eq 1 ]; then
  head_ "5 · 端到端烟测（OpenAI API 当医生，零 GPU）"
  if [ -z "${OPENAI_API_KEY-}" ] && [ -f "$ROOT/.env" ]; then
    V=$(grep '^OPENAI_API_KEY=' "$ROOT/.env" | head -1 | cut -d= -f2- | tr -d '\r' | xargs || true)
    [ -n "$V" ] && export OPENAI_API_KEY="$V"
  fi
  if [ -z "${OPENAI_API_KEY-}" ]; then
    bad "OPENAI_API_KEY 未设置" "标准化病人是 gpt-4.1-mini，端到端必须有它"
  else
    ok "OPENAI_API_KEY 已就位"
    if [ "$MODE" = ood ]; then
      echo "        跳过主流程烟测（独立 OOD 包）"
    else
    echo "        ↓ 主流程 2 例…"
    if "$PY" run_baseline.py --doctor-model gpt-4.1-mini \
          --profiles "$ROOT/data/test_profiles.parquet" \
          --panel-assets "$ROOT/data/panel_assets.parquet" \
          --panel-assets-dir "$ROOT/images/Image" \
          --out "$TMP/indist" --limit 2 --workers 2 >"$TMP/s1.log" 2>&1; then
      N=$(wc -l < "$TMP/indist/trajectories.jsonl" 2>/dev/null || echo 0)
      [ "$N" -ge 2 ] && ok "主流程端到端 ($N 条轨迹)" || bad "主流程只出 $N 条轨迹（预期 2）"
    else bad "主流程烟测失败"; tail -15 "$TMP/s1.log" | sed 's/^/        /'; fi
    fi

    if [ -f "$ROOT/data/ood/medqa_profiles.jsonl" ]; then
      echo "        ↓ OOD 2 例…"
      if "$PY" ood/run_ood.py --dataset medqa --doctor-model gpt-4.1-mini \
            --profiles "$ROOT/data/ood/medqa_profiles.jsonl" \
            --out "$TMP/ood" --limit 2 --workers 2 >"$TMP/s2.log" 2>&1; then
        N=$(wc -l < "$TMP/ood/trajectories.jsonl" 2>/dev/null || echo 0)
        [ "$N" -ge 2 ] && ok "OOD 端到端 ($N 条轨迹)" || bad "OOD 只出 $N 条轨迹（预期 2）"
      else bad "OOD 烟测失败"; tail -15 "$TMP/s2.log" | sed 's/^/        /'; fi
    fi

    # 打分链路：只跑确定性部分，不调 judge、不花钱
    if [ -f "$TMP/indist/trajectories.jsonl" ]; then
      if TRUSTMED_ONTOLOGY_DB="$ROOT/ontology_local.db" "$PY" run_eval.py \
            --records "$TMP/indist/trajectories.jsonl" \
            --profiles "$ROOT/data/test_profiles.parquet" \
            --skip-judge --out "$TMP/sum.json" >"$TMP/e1.log" 2>&1; then
        ok "打分链路（--skip-judge，不调 judge 不花钱）"
      else bad "打分链路失败"; tail -10 "$TMP/e1.log" | sed 's/^/        /'; fi
    fi
  fi
else
  head_ "5 · 端到端烟测"
  echo "  已跳过。加 --smoke 执行（约几分钱，零 GPU，可与本地 vLLM 任务并行）。"
fi

# ---------------------------------------------------------------- 汇总
head_ "汇总"
printf '  通过 %d   失败 %d   警告 %d\n\n' "$PASS" "$FAIL" "$WARN"
if [ "$FAIL" -eq 0 ]; then
  echo "  这份 bundle 可以跑。"
  [ $SMOKE -eq 0 ] && echo "  建议再跑一次 --smoke 做端到端确认。"
else
  echo "  有 $FAIL 项硬性检查失败，先按上面的提示补齐再跑正式实验。"
fi
exit "$FAIL"
