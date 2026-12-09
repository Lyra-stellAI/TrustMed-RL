#!/usr/bin/env bash
# One-shot status of a supervised GiGPO/GRPO run (safe to call every few minutes over ssh).
#   RUN_DIR=/workspace/runs/<tag> [LOG=<trainer log>] bash launch/monitor_run.sh   (or: monitor_run.sh <run_dir>)
RUN_DIR="${1:-${RUN_DIR:?set RUN_DIR (or pass the run dir as the first argument)}}"
LOG="${LOG:-$RUN_DIR/supervisor_trainer.log}"
echo "== $(date -u +%T) UTC | $RUN_DIR"
pgrep -f "verl.trainer.main_ppo" >/dev/null && echo "trainer: RUNNING" || echo "trainer: NOT RUNNING"
grep -o "Training Progress:.*it\]" "$LOG" 2>/dev/null | tail -1
python3 - "$RUN_DIR" <<'PY'
import json, os, sys
r = sys.argv[1]
sp = os.path.join(r, "supervisor.json")
if os.path.exists(sp):
    d = json.load(open(sp, encoding="utf-8"))
    ev = d.get("events", [])
    last = ev[-1] if ev else None
    warns = [e for e in ev if e.get("kind") in ("kl_warn", "workup_share_warn")]   # informational events (no ref-KL stop lines, 2026-09-12)
    collapses = [e for e in ev if e.get("kind") == "collapse"]
    print("  supervisor:", d.get("status"), "| gen", d.get("generation"), "| lr", d.get("lr"),
          "| best", d.get("best_step"), d.get("best_value"), "| spent $%s" % d.get("spent_usd"))
    print("  events:", len(ev), "| kl warns:", len(warns), "| collapses:", len(collapses),
          "| last:", (last and {k: last.get(k) for k in ("kind", "step", "at_step", "flags", "reason") if last.get(k) is not None}))
    fj = os.path.join(r, "final.json")
    if os.path.exists(fj):
        f = json.load(open(fj, encoding="utf-8"))
        print("  FINAL:", f.get("reason"), "| step", f.get("final_step"), "| path", f.get("final_path"), "| error", f.get("error"))
else:
    print("  supervisor: no supervisor.json (unsupervised run?)")
PY
echo "slim episodes: $(wc -l < "$RUN_DIR/slim_records.jsonl" 2>/dev/null || echo 0) | metrics rows: $(wc -l < "$RUN_DIR/ckpt/metrics.jsonl" 2>/dev/null || echo 0) | gigpo rows: $(wc -l < "$RUN_DIR/gigpo_groups.jsonl" 2>/dev/null || echo 0)"
python3 - "$RUN_DIR" <<'PY'
import json, os, sys, statistics as st
r = sys.argv[1]
mp = os.path.join(r, "ckpt/metrics.jsonl")
keys = ["critic/score/mean","critic/rewards/mean","critic/advantages/mean","critic/advantages/max","actor/pg_loss","actor/kl_loss","actor/entropy_loss","actor/grad_norm","response_length/mean","timing_s/step","timing_s/gen","timing_s/update_actor"]
if os.path.exists(mp):
    rows = [json.loads(l) for l in open(mp) if l.strip()]
    for d in rows[-3:]:
        print("  step", d.get("step"), {k.split("/",1)[1]: (round(d[k],4) if isinstance(d[k],(int,float)) else d[k]) for k in keys if k in d})
gp = os.path.join(r, "gigpo_groups.jsonl")
if os.path.exists(gp):
    g = [json.loads(l) for l in open(gp) if l.strip()]
    if g:
        d = g[-1]; sg = d["step_groups"]; b = d["batch"]
        print("  gigpo last: rows", d["n_rows"], "| step-groups distinct", sg["distinct"], "collided", sg["collided"], "| A^S nonzero rows", b["as_nonzero_rows"], "| adv std", round(b["adv_std"],3))
sp = os.path.join(r, "slim_records.jsonl")
if os.path.exists(sp):
    s = [json.loads(l) for l in open(sp) if l.strip()]
    if s:
        last = s[-72:]
        rw = [x.get("reward",0) for x in last]; dx=[x.get("dx_score",0) for x in last if x.get("outcome_kind")=="dx"]
        print("  slim last72: reward mean %.3f | dx mean %.3f (n=%d) | forfeit-episodes %d | searches/ep %.2f | flagged %d | fallback %d" % (
            st.mean(rw), (st.mean(dx) if dx else 0), len(dx), sum(1 for x in last if x.get("invalid_turns",0)>0), st.mean([x.get("searches",0) for x in last]),
            sum(1 for x in last if x.get("flagged")), sum(1 for x in last if x.get("dx_source")=="fallback")))
PY
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' '; echo
df -h /workspace | tail -1 | awk '{print "disk used", $3, "of", $2, "("$5")"}'
echo "alarms: $(grep -c -E "PanelHalt|SearchHalt|OutOfMemoryError|CUDA out of memory|Traceback" "$LOG" 2>/dev/null)"
grep -E "PanelHalt|SearchHalt|OutOfMemoryError|CUDA out of memory" "$LOG" 2>/dev/null | tail -2 | cut -c1-200
