#!/usr/bin/env bash
# box_all_cov.sh -- runs ON the rented box of nogate_cov_20261204: base, then the weights, the two venvs and the
# search corpus side by side, then the search server and vLLM, and waits until both answer. One line in
# /workspace/logs/ready.txt says how it ended: "READY <seconds>" or "FAILED <why>".
# Needs /workspace/scripts/{box_setup_cov.sh,serve_cov.sh,box_weights_named.sh,box_corpus_fast.sh}, /workspace/search (the search package), /root/.vllm_key and,
# for the corpus pull, /root/.hf_tok (a Hugging Face read token; deleted here once the pull has ended).
# No OpenAI key is used on, or sent to, the box.
#   setsid nohup bash /workspace/scripts/box_all_cov.sh > /workspace/logs/box_all.out 2>&1 < /dev/null &
set -u
W=/workspace; LOG=$W/logs; S=$W/scripts; B=$S/box_setup_cov.sh
mkdir -p "$LOG"; rm -f "$LOG/ready.txt"
t0=$(date +%s)
say() { echo "[all $(date -u +%FT%TZ) +$(( $(date +%s) - t0 ))s] $*"; }
end() { echo "$*" > "$LOG/ready.txt"; say "$*"; }
bash "$B" base > "$LOG/base.log" 2>&1 || { rm -f /root/.hf_tok; end "FAILED base: $(tail -n 1 "$LOG/base.log")"; exit 1; }
say "base ok: $(grep -E '^cores|MiB' "$LOG/base.log" | tr '\n' ' ')"
# weights: from the repository Amber named on 2026-12-04 07:09 EST (box_weights_named.sh; the same bytes as the
# checkpoint `box_setup_cov.sh weights` pulls). corpus: over HTTP range requests (box_corpus_fast.sh) -- the
# Hugging Face transfer client of `box_setup_cov.sh corpus` stalled after ~100 GB that morning.
bash "$S/box_weights_named.sh" > "$LOG/weights.log" 2>&1 & pw=$!
bash "$B" venvs > "$LOG/venvs.log" 2>&1 & pv=$!
pc=""
if grep -q CORPUS_STAGE_DONE "$LOG/corpus.log" 2>/dev/null; then say "corpus: pulled and verified earlier"
else bash "$S/box_corpus_fast.sh" > "$LOG/corpus.log" 2>&1 & pc=$!; fi
wait $pw; rw=$?; say "weights rc=$rw: $(tail -n 1 "$LOG/weights.log" | cut -c1-200)"
wait $pv; rv=$?; say "venvs rc=$rv: $(tail -n 1 "$LOG/venvs.log" | cut -c1-200)"
rc=0; if [ -n "$pc" ]; then wait $pc; rc=$?; say "corpus rc=$rc: $(tail -n 1 "$LOG/corpus.log" | cut -c1-200)"; fi
rm -f /root/.hf_tok
if [ $rw -ne 0 ] || [ $rv -ne 0 ] || [ $rc -ne 0 ]; then end "FAILED weights=$rw venvs=$rv corpus=$rc"; exit 1; fi
if ! pgrep -f '[m]edical_search.server' >/dev/null; then
  bash "$B" search > "$LOG/box_all_search.log" 2>&1 || { end "FAILED search start: $(tail -n 1 "$LOG/box_all_search.log")"; exit 1; }
fi
if ! pgrep -f '[v]llm serve' >/dev/null; then
  bash "$B" vllm > "$LOG/box_all_vllm.log" 2>&1 || { end "FAILED vllm start: $(tail -n 1 "$LOG/box_all_vllm.log")"; exit 1; }
fi
KEY=$(tr -d '\r\n' < /root/.vllm_key)
code=000; hs=0
for i in $(seq 1 360); do
  code=$(curl -s -o /dev/null -m 5 -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/v1/models 2>/dev/null || true)
  case "$(curl -s -m 5 http://127.0.0.1:8130/health 2>/dev/null | head -c 400)" in *'"status"'*) hs=1 ;; *) hs=0 ;; esac
  if [ "$code" = 200 ] && [ "$hs" = 1 ]; then end "READY $(( $(date +%s) - t0 ))s"; exit 0; fi
  if [ "$i" -gt 6 ] && [ "$code" != 200 ] && ! pgrep -f '[v]llm serve' >/dev/null; then
    end "FAILED vllm exited: $(tail -n 3 "$LOG"/vllm_*.log 2>/dev/null | tr '\n' ' ' | cut -c1-400)"; exit 1; fi
  if [ "$i" -gt 6 ] && [ "$hs" = 0 ] && ! pgrep -f '[m]edical_search.server' >/dev/null; then
    end "FAILED search exited: $(tail -n 3 "$LOG/serve_search.log" 2>/dev/null | tr '\n' ' ' | cut -c1-400)"; exit 1; fi
  [ $(( i % 12 )) -eq 0 ] && say "waiting: vllm http $code, search health $hs"
  sleep 5
done
end "FAILED not serving after 30 min (vllm http $code, search health $hs)"; exit 1
