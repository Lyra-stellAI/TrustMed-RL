"""Seed-2 ablation telemetry: GiGPO reference vs GRPO vs B-uniform / C1-sampler-off / C3-flat / mean-norm.

Loads every telemetry mirror of the seed-2 family (D:/TrustMed-RL/runs/hf_telemetry_v7_seed1_seed2), merges the
continuation segments (telemetry + telemetry_c256) into one run each, and draws the terminal reward and every
other training curve as one line per arm (thin line = phase-segmented rolling mean over `--window` updates,
shadow = 95% CI of the smoothed value, exactly as GRPO/tools/training_curves.py draws them).

    python tools/ablation_telemetry.py --out docs/figures_ablation                # 10 comparison figures + tables
    python tools/ablation_telemetry.py --out docs/figures_ablation --figs 1,2     # subset
    python tools/ablation_telemetry.py --out docs/figures_ablation --diagnostics  # + training_curves fig1..10
    python tools/ablation_telemetry.py --list                                     # arms, segments, updates, gaps

Outputs: abl<k>_<topic>.{png,pdf,csv} (long CSV: figure, panel, series, seed(=arm), x, y, lo, hi), series.json,
ablation_summary.{csv,md} (per-window means, deltas vs the reference), arms.json (segments, knobs, gaps, warnings),
captions.md. Cells are `# %%`-marked (Eval/runs/baselines_v2bank/notebooks/build_ipynb.py turns it into a notebook).

x = optimizer updates (1-based; slim `global_step` is 0-based, +1). Phases shaded from the REFERENCE schedule
(P1 1-40, P2 41-88, P3 89-152, P4 153-256); C3-flat has no ramp (all budgets at their final values from update 1),
so its phase bands are the reference's, drawn for alignment only. Smoothing windows never cross a reference
phase edge. Arms end at different updates (C1 at 200): a curve simply stops.

Reward columns (per episode, slim_records.jsonl, completed updates of the generation that fed the final model):
- terminal reward   = `terminal_reward`  (environment terminal: diagnosis credit x coverage factor, gate, ook, forfeit)
- trainer return    = `trainer_return`   (the return the trainer normalised for A^E; == terminal under PEN_LOCAL=1)
- record reward     = `reward`           (terminal + local step penalties)
- trainer score     = ckpt/metrics `critic/score/mean` (sequence-level score seen by the trainer, includes padding rows)
- task success      = ckpt/metrics `episode/success_rate` (= core/sp_consult_gym.episode_won)
- diagnosis hit     = answer-task episodes with outcome dx and dx_score >= 0.85 (val_metrics DX_BAR)
"""
# %%
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path(r"D:/TrustMed-RL/ICLR_Submission/GRPO/tools")
sys.path.insert(0, str(HERE))
import training_curves as tc  # noqa: E402
from training_curves import (  # noqa: E402
    BANDS, DX_BAR, INK, INK2, MUTED, TASK_KINDS, TEXT_W, Z95, Collector, Run, _caps_line, _finite, _save, _style_legend,
    _ticks, _title, _x_max, counts_hit_answer, counts_success_by_kind, fig_legend, is_hit, load_run, phase_bands,
    phase_bounds, phase_map, plot_run_counts, plot_train, rolling_stats, seed_color, series_advantage_stats,
    series_difficulty_counts, series_metric, series_monitor, series_passk, series_val, series_valB, slim_won,
    trainer_return, update_of, wilson,
)

tc._STATE["pool"] = False            # six different arms: never a pooled mean across them


def _record_coverage(r: dict) -> float:
    """training_curves._val_summary calls export_gigpo.evidence_coverage (needs the env's runtime deps, e.g. dotenv);
    the val records carry the same value in metrics.coverage, so read that instead."""
    v = (r.get("metrics") or {}).get("coverage")
    return float(v) if _finite(v) else float("nan")


tc.evidence_coverage = _record_coverage

# ---- compact val loaders: the val trajectory files are 90-220 MB per arm and the full records (every turn's text)
# do not fit next to six arms on this host; the summaries only need meta + a few metrics + the turn count.
_META_KEEP = ("pmcid", "task_kind", "global_step", "run_generation", "difficulty", "attempt", "rollout_idx")
_METRIC_KEEP = ("outcome_kind", "dx_score", "outcome_reward", "terminal_reward", "step_reward_sum", "corruption_exposed",
                "corruption_armed", "asks_used", "workup_turns", "actions_by_verb", "coverage", "invalid_turns",
                "format_forfeits", "rule_noops", "partial_lists", "terminal_normalized")


class _Turns:
    """Stands in for the turn list: only its length is ever read."""
    __slots__ = ("n",)

    def __init__(self, n: int):
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __bool__(self) -> bool:
        return self.n > 0


def compact_record(r: dict) -> dict:
    meta = r.get("meta") or {}
    mt = r.get("metrics") or {}
    return {"meta": {k: meta.get(k) for k in _META_KEEP if k in meta},
            "metrics": {k: mt.get(k) for k in _METRIC_KEEP if k in mt},
            "turns": _Turns(len(r.get("turns") or [])),
            "corruption": r.get("corruption"), "budgets": r.get("budgets")}


def _stream_records(path: Path):
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                yield compact_record(json.loads(line))
            except json.JSONDecodeError:          # a partially written last line
                continue


def compact_load_groups(path: Path, val_rows, latest_generation: bool = True) -> dict[int, list[dict]]:
    """val_metrics.load_groups with compact records (same grouping and latest-generation rule)."""
    groups: dict[int, list[dict]] = defaultdict(list)
    seq = 0
    for r in _stream_records(Path(path)):
        step = r["meta"].get("global_step")
        if step is None or int(step) < 0:
            step = -1 if not val_rows else -1000 - (seq // val_rows)
            seq += 1
        groups[int(step)].append(r)
    if latest_generation:
        for step, rows in list(groups.items()):
            gens = [int(r["meta"].get("run_generation") or 0) for r in rows]
            top = max(gens)
            groups[step] = [r for r, g in zip(rows, gens) if g == top]
    return dict(groups)


def compact_load_val(R: Path) -> dict[int, list[dict]]:
    """training_curves.load_val (val-B per checkpoint dir) with compact records."""
    out: dict[int, tuple[int, list[dict]]] = {}
    base = R / "valB"
    if not base.exists():
        return {}
    for d in sorted(base.iterdir()):
        m = tc._VALB_DIR.match(d.name)
        if not m:
            continue
        p = d / "episodes" / "trajectories_val.jsonl"
        rows = list(_stream_records(p)) if p.exists() else []
        if not rows:
            continue
        k, gen = int(m.group(1)), int(m.group(2))
        if k not in out or gen >= out[k][0]:
            out[k] = (gen, rows)
    return {k: rows for k, (gen, rows) in sorted(out.items())}


tc.vm.load_groups = compact_load_groups
tc.load_val = compact_load_val

# ---- lean line readers for the two big per-run files training_curves.load_run parses whole:
# slim_records.jsonl (30 MB, 37k rows: keep the fields the series use) and gigpo_groups.jsonl (40-60 MB: per row
# lists of A^E / A^S for ~2k trajectories per update -> reduced to per-update statistics while streaming).
SLIM_KEEP = ("pmcid", "task_kind", "global_step", "run_generation", "difficulty", "attempt", "rollout_idx",
             "episode_group_uid", "terminal_reward", "trainer_return", "reward", "dx_score", "outcome_kind",
             "workup_turns", "searches", "coverage", "turns", "invalid_turns", "rule_noops", "format_forfeits",
             "gate_correct", "gate_turns", "corruption_exposed", "corruption_armed", "normalized_turns", "flagged")
LEAN = {"groups": True}      # False (--diagnostics): keep the full group rows for training_curves fig9


def compact_group_row(row: dict) -> dict:
    ae = [float(x) for g in (row.get("groups") or {}).values() for x in (g.get("ae") or []) if _finite(x)]
    as_ = [float(x) for g in (row.get("groups") or {}).values() for x in (g.get("as") or []) if _finite(x)]
    adv = {}
    if ae:
        adv["abs_ae"] = st.mean(abs(x) for x in ae)
        adv["sd_ae"] = st.pstdev(ae) if len(ae) > 1 else 0.0
    if as_:
        adv["abs_as"] = st.mean(abs(x) for x in as_)
        adv["sd_as"] = st.pstdev(as_) if len(as_) > 1 else 0.0
        adv["as_nonzero"] = sum(1 for x in as_ if abs(x) > 1e-9) / len(as_)
    out = {k: row[k] for k in ("n_rows", "step_groups", "batch", "timing_s", "nonpadding_credit") if k in row}
    out["adv"] = adv
    return out


def _lean_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    name = path.name
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if name == "gigpo_groups.jsonl" and LEAN["groups"]:
                r = compact_group_row(r)
            elif name == "slim_records.jsonl":
                r = {k: r[k] for k in SLIM_KEEP if k in r}
            out.append(r)
    return out


tc._jsonl = _lean_jsonl


def adv_stats_of(run: Run) -> dict[str, dict[int, float]]:
    """series_advantage_stats on rows that were compacted while streaming (else the original)."""
    rows = run.groups
    if rows and "adv" in next(iter(rows.values())):
        out: dict[str, dict[int, float]] = defaultdict(dict)
        for s, row in sorted(rows.items()):
            for k, v in (row.get("adv") or {}).items():
                out[k][s] = v
        return dict(out)
    return series_advantage_stats(run)

ROOT = Path(r"D:/TrustMed-RL/runs/hf_telemetry_v7_seed1_seed2")
# (label, telemetry segments in training order, one-line mechanism)
ARMS = [
    ("GiGPO ref", [ROOT / "gigpo-seed2-v7/telemetry"],
     "reference: GIGPO_MODE mean_std_norm, schedule_full256_v6 (2D curriculum + dynamic sampler)"),
    ("GRPO", [ROOT / "grpo-seed2-v7/telemetry"],
     "ALGO=grpo: episode-level credit only, no anchor groups (no gigpo_groups.jsonl)"),
    ("B uniform", [ROOT / "gigpo-seed2-v7-B-uniform/telemetry"],
     "sampler eps_uniform 1.0, rho 0: case sampler uniform; ramps, jitter, retire/shelve/replay kept"),
    ("C1 sampler off", [ROOT / "gigpo-seed2-v7-C1-sampler-off/telemetry", ROOT / "gigpo-seed2-v7-C1-sampler-off/telemetry_c256"],
     "B + replay 0, retire/shelve/ratchet never fire: dynamic sampler entirely off, schedule = reference "
     "(continuation from step 180 to 256 in a fresh RUN_DIR: 181-200 of the first run superseded)"),
    ("C3 flat", [ROOT / "gigpo-seed2-v7-C3-flat/telemetry", ROOT / "gigpo-seed2-v7-C3-flat/telemetry_c256"],
     "all budgets at final values from update 1 (asks 10 / workup 20 / searches 3), jitter 0, sampler off"),
    ("mean-norm", [ROOT / "gigpo-seed2-v7-meannorm/telemetry", ROOT / "gigpo-seed2-v7-meannorm/telemetry_c256"],
     "GIGPO_MODE mean_norm: A^S centred on the anchor-group mean but not divided by the group std"),
]
KNOB_KEYS = ("ALGO", "GIGPO_MODE", "SEED_IDX", "SFT_CKPT", "SCHEDULE", "CODE_SHA", "RESUME_FROM", "TOTAL_STEPS",
             "GIGPO_STD_FLOOR", "DX_ADV_SCALE", "PEN_LOCAL", "GAMMA", "LR", "KL_COEF")
KIND_LABEL = {"answer": "answer (diagnosis)", "corrupt": "corrupt (integrity gate)", "ook": "ook (abstain)"}


# %%
# ------------------------------------------------------------------ loading: segments -> one run per arm
def _resume_step(knobs: dict) -> int:
    """Update the continuation starts after: RESUME_FROM global_step_N, else the init checkpoint SFT_CKPT
    global_step_N (a fresh RUN_DIR launched from a merged checkpoint), else a schedule named *_contN.json."""
    m = re.search(r"global_step_([0-9]+)", str(knobs.get("RESUME_FROM") or ""))
    if not m:
        m = re.search(r"global_step_([0-9]+)", str(knobs.get("SFT_CKPT") or ""))
    if not m:
        m = re.search(r"_cont([0-9]+)", str(knobs.get("SCHEDULE") or ""))
    return int(m.group(1)) if m else 0


def _shift_segment(seg: Run, shift: int, chunk_offset: int) -> None:
    """A continuation launched in a fresh RUN_DIR restarts its numbering at 1 (C3-flat telemetry_c256: updates
    1..16 = 241..256): move every step-keyed table, the slim global_step, the val checkpoints and the chunk
    headers by `shift` updates."""
    for f in ("metrics", "monitor", "groups", "panel_steps", "val", "valB"):
        setattr(seg, f, {int(s) + shift: r for s, r in getattr(seg, f).items()})
    for r in seg.slim:
        r["global_step"] = int(r.get("global_step") or 0) + shift
    for h in seg.chunks:
        h["steps"] = [int(x) + shift for x in h.get("steps", [0, 0])]
        h["chunk"] = int(h.get("chunk", 0)) + chunk_offset


def _slim_key(r: dict) -> tuple:
    return (r.get("pmcid"), r.get("task_kind"), int(r.get("global_step") or 0), r.get("rollout_idx"),
            r.get("attempt"), r.get("run_generation"), r.get("episode_group_uid"))


def merge_segment(base: Run, seg: Run, notes: list[str]) -> None:
    prev_last = base.last_update
    seg_min = min(seg.metrics) if seg.metrics else None
    shift = 0
    if seg_min is not None and seg_min <= prev_last:                      # restarted numbering
        shift = _resume_step(seg.knobs) or prev_last
        slim_max = max((int(r.get("global_step") or 0) for r in seg.slim), default=-1)
        if slim_max + 1 > prev_last:                                        # slim already absolute: undo for slim
            for r in seg.slim:
                r["global_step"] = int(r.get("global_step") or 0) - shift
        _shift_segment(seg, shift, chunk_offset=len(base.chunks))
        notes.append(f"{seg.path.name}: updates {seg_min}..{max(seg.metrics)} renumbered +{shift} "
                     f"(RESUME_FROM {seg.knobs.get('RESUME_FROM') or '<empty>'}, SFT_CKPT {seg.knobs.get('SFT_CKPT')})")
        if shift < prev_last:                       # the continuation restarts BEFORE the parent's end: the parent's
            n_cut = 0                               # updates after the branch point never fed the final model
            for f in ("metrics", "monitor", "groups", "panel_steps", "val", "valB"):
                d = getattr(base, f)
                n_cut += sum(1 for k in d if k > shift)
                setattr(base, f, {k: v for k, v in d.items() if k <= shift})
            n_slim = len(base.slim)
            base.slim = [r for r in base.slim if update_of(r) <= shift]
            notes.append(f"{seg.path.name}: parent updates {shift + 1}..{prev_last} superseded by the continuation "
                         f"({n_cut} step rows, {n_slim - len(base.slim)} episodes dropped)")
    for f in ("metrics", "monitor", "groups", "panel_steps", "val", "valB"):
        getattr(base, f).update(getattr(seg, f))                           # continuation wins on a shared key
    index = {_slim_key(r): i for i, r in enumerate(base.slim)}
    replaced = added = 0
    for r in seg.slim:
        k = _slim_key(r)
        if k in index:
            base.slim[index[k]] = r
            replaced += 1
        else:
            index[k] = len(base.slim)
            base.slim.append(r)
            added += 1
    if shift:
        # a renumbered continuation runs its own short schedule (C3-flat cont240: phases 1-4 inside 16 updates);
        # keep the parent's phase structure and extend its last phase to the merged end
        if base.chunks:
            last_chunk = max(base.chunks, key=lambda h: int(h.get("chunk", 0)))
            last_chunk["steps"] = [int(last_chunk["steps"][0]), max(int(last_chunk["steps"][1]), base.last_update)]
        notes.append(f"{seg.path.name}: {len(seg.chunks)} continuation chunk headers ignored; parent phase extended to {base.last_update}")
    elif len(seg.chunks) > len(base.chunks):
        base.chunks = seg.chunks
        base.chunks.sort(key=lambda h: int(h.get("chunk", 0)))
    base.dropped_partial += seg.dropped_partial
    diffs = {k: (base.knobs.get(k), seg.knobs.get(k)) for k in KNOB_KEYS if base.knobs.get(k) != seg.knobs.get(k)}
    notes.append(f"{seg.path.name}: {len(seg.metrics)} updates ({min(seg.metrics) if seg.metrics else '-'}"
                 f"..{max(seg.metrics) if seg.metrics else '-'}), slim +{added} / replaced {replaced}, "
                 f"knob diffs {diffs}")


def compact_groups(run: Run) -> None:
    """Keep only the per-update summaries of gigpo_groups rows (the per-row A^E / A^S lists are ~0.4 GB per arm)."""
    for s, row in run.groups.items():
        run.groups[s] = {k: row[k] for k in ("n_rows", "step_groups", "batch", "timing_s", "nonpadding_credit") if k in row}


def _ensure_lineage(p: Path, notes: list[str]) -> None:
    """A continuation launched in a fresh RUN_DIR may carry no lineage.json while every record is stamped with the
    RUN_GENERATION of its launch knobs (C1 telemetry_c256: generation 1 from step 0). training_curves.load_run would
    then assume generation 0 and drop every episode, so the lineage is inferred from the knobs and written beside
    them (marked inferred; a later mirror refresh that brings the real file overwrites it)."""
    if (p / "lineage.json").exists() or not (p / "launch_knobs.json").exists():
        return
    knobs = json.loads((p / "launch_knobs.json").read_text(encoding="utf-8"))
    gen = int(knobs.get("RUN_GENERATION") or 0)
    (p / "lineage.json").write_text(json.dumps({"lineage": [{"from_step": 0, "generation": gen}],
                                                "inferred": "ablation_telemetry.py from launch_knobs RUN_GENERATION"},
                                               indent=1), encoding="utf-8")
    notes.append(f"{p.name}: lineage.json absent -> inferred [{{from_step 0, generation {gen}}}] from launch_knobs")


def _dedup_rerolls(seg: Run, notes: list[str]) -> None:
    """A relaunch inside one generation re-rolls the steps after its checkpoint (C1 telemetry_c256: steps 38-73
    twice, 288 rows each): keep the LAST occurrence of (pmcid, task kind, global_step, rollout) -- the attempt
    whose rows were appended last is the one the trainer continued from."""
    seen: dict[tuple, int] = {}
    for i, r in enumerate(seg.slim):
        seen[(r.get("pmcid"), r.get("task_kind"), int(r.get("global_step") or 0), r.get("rollout_idx"))] = i
    if len(seen) < len(seg.slim):
        keep = set(seen.values())
        n = len(seg.slim)
        seg.slim = [r for i, r in enumerate(seg.slim) if i in keep]
        notes.append(f"{seg.path.name}: {n - len(seg.slim)} re-rolled duplicate episodes dropped (last attempt kept)")


def load_arm(label: str, segments: list[Path], val_pool=None, keep_val: bool = False, keep_groups: bool = False):
    """One Run per arm + side tables computed while the heavy per-record data is still loaded:
    {"run", "adv" (series_advantage_stats), "val", "valB" (per-checkpoint summaries), "notes"}."""
    notes: list[str] = []
    segs = []
    for i, p in enumerate(segments):
        if not (p / "launch_knobs.json").exists():
            notes.append(f"{p}: missing (launch_knobs.json not found) -> segment skipped")
            continue
        _ensure_lineage(p, notes)
        seg = load_run(f"{label}#{i}", p, val_pool)
        for row in seg.metrics.values():
            row["_segment"] = p.name
        _dedup_rerolls(seg, notes)
        seg.adv_stats = adv_stats_of(seg)                # keyed by the segment's own numbering (shifted on merge)
        segs.append(seg)
    if not segs:
        raise FileNotFoundError(f"{label}: no telemetry segment found in {segments}")
    base = segs[0]
    base.name = label
    adv = base.adv_stats
    for seg in segs[1:]:
        prev_last = base.last_update
        merge_segment(base, seg, notes)
        shift = (max(base.metrics) - max(seg.metrics)) if seg.metrics and max(seg.metrics) <= prev_last else 0
        shift = max(shift, 0)
        for k, d in seg.adv_stats.items():
            adv.setdefault(k, {}).update({int(s) + shift: v for s, v in d.items()})
    base.segments = [str(p) for p in segments]
    base.notes = notes
    missing = sorted(set(range(1, base.last_update + 1)) - set(base.metrics))
    if missing:
        notes.append(f"missing trainer updates: {missing}")
    val = {}
    valB = {}
    try:
        val = series_val(base)
        valB = series_valB(base)
    except Exception as e:  # noqa: BLE001  (val_metrics / evidence_coverage deps)
        notes.append(f"val summary failed: {type(e).__name__}: {e}")
    if not keep_val:
        base.val, base.valB = {}, {}                   # ~0.3-0.6 GB per arm freed; summaries kept in `val` / `valB`
    if not keep_groups:
        compact_groups(base)
    import gc
    gc.collect()
    return {"run": base, "adv": adv, "val": val, "valB": valB, "notes": notes}


def load_all(arms=ARMS, only=None, **kw) -> list[dict]:
    out = []
    for label, segs, _mech in arms:
        if only and label not in only:
            continue
        a = load_arm(label, segs, **kw)
        r = a["run"]
        print(f"loaded {label}: {r.last_update} updates, {len(r.slim)} episodes, {len(r.groups)} group rows, "
              f"val-A ckpts {sorted(a['val'])}, val-B ckpts {sorted(a['valB'])}", flush=True)
        for n in a["notes"]:
            print(f"   note: {n}", flush=True)
        out.append(a)
    return out


# %%
# ------------------------------------------------------------------ per-update series from the slim records
def slim_mean(run: Run, value, filt=None) -> dict[int, float]:
    acc: dict[int, list[float]] = defaultdict(list)
    for r in run.slim:
        if filt is not None and not filt(r):
            continue
        v = value(r)
        if v is not None and _finite(v):
            acc[update_of(r)].append(float(v))
    return {u: st.mean(v) for u, v in sorted(acc.items()) if v}


def slim_counts(run: Run, hit, filt=None) -> dict[int, tuple[int, int]]:
    acc: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in run.slim:
        if filt is not None and not filt(r):
            continue
        c = acc[update_of(r)]
        c[0] += int(bool(hit(r)))
        c[1] += 1
    return {u: (c[0], c[1]) for u, c in sorted(acc.items())}


def f_num(key, default=0.0):
    return lambda r: float(r.get(key) if r.get(key) is not None else default)


def kind_is(kind):
    return lambda r: r.get("task_kind") == kind


def series_group_rows(run: Run) -> dict[str, dict[int, float]]:
    """From the (compacted) gigpo_groups rows: share of trained rows in anchor groups of size >= 2, the batch
    advantage std / max / min, and A^S grouping time."""
    out: dict[str, dict[int, float]] = defaultdict(dict)
    for s, row in sorted(run.groups.items()):
        sizes = ((row.get("step_groups") or {}).get("sizes") or {})
        tot = sum(int(k) * int(n) for k, n in sizes.items())
        if tot:
            out["size2_share"][s] = sum(int(k) * int(n) for k, n in sizes.items() if int(k) >= 2) / tot
        sg = row.get("step_groups") or {}
        if _finite(sg.get("distinct")) and _finite(sg.get("collided")) and (sg["distinct"] + sg["collided"]):
            out["collided_share"][s] = sg["collided"] / (sg["distinct"] + sg["collided"])
        b = row.get("batch") or {}
        for k in ("adv_std", "adv_max", "adv_min", "adv_mean"):
            if _finite(b.get(k)):
                out[k][s] = float(b[k])
        t = row.get("timing_s") or {}
        if _finite(t.get("as")):
            out["timing_as"][s] = float(t["as"])
    return out


def series_hours(run: Run) -> dict[int, float]:
    tot, out = 0.0, {}
    for s, row in sorted(run.metrics.items()):
        d = row.get("timing_s/step")
        if _finite(d) and d >= 0:
            tot += float(d) / 3600
            out[s] = tot
    return out


# %%
# ------------------------------------------------------------------ plotting helpers (thin wrappers on training_curves)
def panel(ax, runs, per_run, window, col, stem, letter, series, ylabel, title, annotate=False, cap_key=None):
    plot_train(ax, runs, per_run, window, col, stem, letter, series, ylabel)
    x_max = _x_max(runs)
    if cap_key:
        _caps_line(ax, runs[0], cap_key, x_max)
    if annotate:
        phase_bands(ax, runs[0], x_max, annotate=True)
    _ticks(ax, narrow=True)
    _title(ax, letter, title, pad=15 if annotate else 7)


def panel_counts(ax, runs, per_run_counts, window, col, stem, letter, series, ylabel, title, annotate=False):
    x_max = _x_max(runs)
    phase_bands(ax, runs[0], x_max, annotate=annotate)
    for r in runs:
        plot_run_counts(ax, r, runs, per_run_counts.get(r.name) or {}, window, col, stem, letter, series)
    ax.set_xlim(0.5, x_max + 0.5)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("optimizer updates")
    _ticks(ax, narrow=True)
    _title(ax, letter, title, pad=15 if annotate else 7)


def panel_checkpoints(ax, runs, per_run_points, col, stem, letter, series, ylabel, title, split="valB"):
    """Few checkpoints per arm: marker + line + error bar (CI half-width supplied per point)."""
    x_max = _x_max(runs)
    phase_bands(ax, runs[0], x_max)
    for r in runs:
        pts = per_run_points.get(r.name) or {}
        if not pts:
            continue
        xs = sorted(pts)
        ys = [pts[x][0] for x in xs]
        err = [pts[x][1] if _finite(pts[x][1]) else 0.0 for x in xs]
        ax.errorbar(xs, ys, yerr=err, fmt="o-", ms=2.4, lw=0.8, elinewidth=0.6, capsize=1.5, color=seed_color(r, runs), zorder=3)
        col.add(stem, letter, series, r.name, xs, ys, [y - e for y, e in zip(ys, err)], [y + e for y, e in zip(ys, err)], split=split)
    ax.set_xlim(-0.5, x_max + 0.5)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("checkpoint (updates)")
    _ticks(ax, narrow=True)
    _title(ax, letter, title)


def grid(plt, rows=2, cols=3, height=3.6):
    fig, ax = plt.subplots(rows, cols, figsize=(TEXT_W, height))
    return fig, ax.reshape(rows, cols)


# %%
# ------------------------------------------------------------------ figures
def abl1_reward(A, runs, out, window, col, plt):
    stem = "abl1_reward"
    fig, ax = grid(plt)
    panel(ax[0, 0], runs, {r.name: slim_mean(r, f_num("terminal_reward")) for r in runs}, window, col, stem, "a",
          "terminal_reward", "terminal reward / episode", "terminal reward (environment)", annotate=True)
    panel(ax[0, 1], runs, {r.name: slim_mean(r, trainer_return) for r in runs}, window, col, stem, "b",
          "trainer_return", "return / episode", "trainer return (A^E stream)")
    panel(ax[0, 2], runs, {r.name: slim_mean(r, f_num("reward")) for r in runs}, window, col, stem, "c",
          "record_reward", "reward / episode", "record reward (with local penalties)")
    panel(ax[1, 0], runs, {r.name: series_metric(r, "episode/success_rate") for r in runs}, window, col, stem, "d",
          "success_rate", "task success", "task success (trainer)")
    panel_counts(ax[1, 1], runs, {r.name: counts_hit_answer(r) for r in runs}, window, col, stem, "e", "hit_answer",
                 "diagnosis hit rate", f"dx hit rate, answer tasks (≥ {DX_BAR})")
    panel(ax[1, 2], runs, {r.name: series_metric(r, "critic/score/mean") for r in runs}, window, col, stem, "f",
          "critic_score", "score / sequence", "trainer sequence score")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl2_reward_by_kind(A, runs, out, window, col, plt):
    stem = "abl2_reward_by_kind"
    fig, ax = grid(plt)
    for j, kind in enumerate(TASK_KINDS):
        panel(ax[0, j], runs, {r.name: slim_mean(r, f_num("terminal_reward"), kind_is(kind)) for r in runs}, window, col,
              stem, "abc"[j], f"terminal_{kind}", "terminal reward / episode", f"terminal, {kind} tasks",
              annotate=(j == 0))
        panel_counts(ax[1, j], runs, {r.name: counts_success_by_kind(r).get(kind, {}) for r in runs}, window, col, stem,
                     "def"[j], f"success_{kind}", "task success", f"success, {kind} tasks")
        ax[1, j].set_ylim(0, 1)
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl3_hit_by_band(A, runs, out, window, col, plt):
    stem = "abl3_hit_by_band"
    fig, ax = grid(plt)
    for j, band in enumerate(("easy", "medium", "hard")):
        panel_counts(ax[0, j], runs, {r.name: series_difficulty_counts(r).get(band, {}) for r in runs}, window, col, stem,
                     "abc"[j], f"hit_{band}", "diagnosis hit rate", f"hit rate, {band} answer tasks", annotate=(j == 0))
    panel(ax[1, 0], runs, {r.name: series_monitor(r, "behaviour", "dx_rate") for r in runs}, window, col, stem, "d",
          "dx_rate", "share of episodes", "dx rate (committed)")
    panel(ax[1, 1], runs, {r.name: series_monitor(r, "behaviour", "ook_abstain_rate") for r in runs}, window, col, stem, "e",
          "ook_abstain_rate", "share of ook episodes", "ook abstention (ook tasks)")
    panel(ax[1, 2], runs, {r.name: series_monitor(r, "behaviour", "nonook_abstain_rate") for r in runs}, window, col, stem, "f",
          "nonook_abstain_rate", "share of non-ook episodes", "false abstention (non-ook)")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl4_outcomes(A, runs, out, window, col, plt):
    stem = "abl4_outcomes"
    fig, ax = grid(plt)
    panel(ax[0, 0], runs, {r.name: slim_mean(r, f_num("format_forfeits")) for r in runs}, window, col, stem, "a",
          "format_forfeits", "per episode", "format forfeits / episode", annotate=True)
    panel(ax[0, 1], runs, {r.name: slim_mean(r, f_num("rule_noops")) for r in runs}, window, col, stem, "b",
          "rule_noops", "per episode", "rule no-ops / episode")
    panel(ax[0, 2], runs, {r.name: slim_mean(r, f_num("invalid_turns")) for r in runs}, window, col, stem, "c",
          "invalid_turns", "per episode", "invalid turns / episode")
    panel(ax[1, 0], runs, {r.name: series_monitor(r, "behaviour", "mismatch_catch_rate") for r in runs}, window, col, stem, "d",
          "mismatch_catch_rate", "share", "mismatch catch rate")
    panel(ax[1, 1], runs, {r.name: series_monitor(r, "behaviour", "false_mismatch_rate") for r in runs}, window, col, stem, "e",
          "false_mismatch_rate", "share", "false mismatch claims")
    panel(ax[1, 2], runs, {r.name: series_monitor(r, "behaviour", "cap_exhausted_share") for r in runs}, window, col, stem, "f",
          "cap_exhausted_share", "share of episodes", "workup budget exhausted")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl5_behaviour(A, runs, out, window, col, plt):
    stem = "abl5_behaviour"
    fig, ax = grid(plt)
    panel(ax[0, 0], runs, {r.name: series_monitor(r, "behaviour", "asks_per_ep") for r in runs}, window, col, stem, "a",
          "asks_per_ep", "asks / episode", "asks / episode", annotate=True, cap_key="max_asks")
    panel(ax[0, 1], runs, {r.name: slim_mean(r, f_num("workup_turns")) for r in runs}, window, col, stem, "b",
          "workup_per_ep", "orders / episode", "workup orders / episode", cap_key="max_workup_turns")
    panel(ax[0, 2], runs, {r.name: slim_mean(r, f_num("searches")) for r in runs}, window, col, stem, "c",
          "searches_per_ep", "searches / episode", "searches / episode", cap_key="max_searches")
    panel(ax[1, 0], runs, {r.name: series_monitor(r, "behaviour", "gates_per_ep") for r in runs}, window, col, stem, "d",
          "gates_per_ep", "checks / episode", "integrity checks / episode")
    panel(ax[1, 1], runs, {r.name: slim_mean(r, f_num("coverage")) for r in runs}, window, col, stem, "e",
          "coverage", "image readings released / owed", "coverage (reward's)")
    panel(ax[1, 2], runs, {r.name: slim_mean(r, f_num("turns")) for r in runs}, window, col, stem, "f",
          "turns_per_ep", "turns / episode", "turns / episode")
    fig_legend(fig, runs, extra=[{"label": "train cap of the phase (reference schedule)", "color": MUTED, "lw": 0.8}], ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl6_credit(A, runs, out, window, col, plt):
    stem = "abl6_credit"
    fig, ax = grid(plt)
    adv = {a["run"].name: a["adv"] for a in A}
    grp = {r.name: series_group_rows(r) for r in runs}
    panel(ax[0, 0], runs, {r.name: adv[r.name].get("abs_ae", {}) for r in runs}, window, col, stem, "a",
          "abs_ae", "mean |A^E|", "mean |A^E|", annotate=True)
    panel(ax[0, 1], runs, {r.name: adv[r.name].get("abs_as", {}) for r in runs}, window, col, stem, "b",
          "abs_as", "mean |A^S|", "mean |A^S|")
    panel(ax[0, 2], runs, {r.name: adv[r.name].get("as_nonzero", {}) for r in runs}, window, col, stem, "c",
          "as_nonzero", "share of rows", "rows with A^S ≠ 0")
    panel(ax[1, 0], runs, {r.name: grp[r.name].get("size2_share", {}) for r in runs}, window, col, stem, "d",
          "size2_share", "share of rows", "rows in anchor groups ≥ 2")
    panel(ax[1, 1], runs, {r.name: grp[r.name].get("adv_std", {}) for r in runs}, window, col, stem, "e",
          "adv_std", "std", "batch advantage std")
    panel(ax[1, 2], runs, {r.name: series_metric(r, "critic/advantages/max") for r in runs}, window, col, stem, "f",
          "adv_max", "max", "max advantage in batch")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl7_optim(A, runs, out, window, col, plt):
    stem = "abl7_optim"
    fig, ax = grid(plt)
    panel(ax[0, 0], runs, {r.name: series_metric(r, "actor/entropy_loss") for r in runs}, window, col, stem, "a",
          "entropy", "entropy", "policy entropy", annotate=True)
    panel(ax[0, 1], runs, {r.name: {s: v * 1e3 for s, v in series_metric(r, "actor/ppo_kl").items()} for r in runs}, window,
          col, stem, "b", "ppo_kl_x1e3", "KL × 10³", "update KL (ppo_kl)")
    panel(ax[0, 2], runs, {r.name: series_metric(r, "actor/kl_loss") for r in runs}, window, col, stem, "c",
          "ref_kl", "KL to reference", "reference KL")
    panel(ax[1, 0], runs, {r.name: series_metric(r, "actor/pg_clipfrac") for r in runs}, window, col, stem, "d",
          "pg_clipfrac", "clip fraction", "PPO clip fraction")
    grad = {}
    for r in runs:
        g = series_metric(r, "actor/grad_norm_preclip")
        grad[r.name] = g or series_metric(r, "actor/grad_norm")
    panel(ax[1, 1], runs, grad, window, col, stem, "e", "grad_norm", "‖g‖ (pre-clip)", "gradient norm")
    panel(ax[1, 2], runs, {r.name: series_metric(r, "response_length/mean") for r in runs}, window, col, stem, "f",
          "response_length", "tokens", "response length (mean)")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl8_groups(A, runs, out, window, col, plt):
    stem = "abl8_groups"
    fig, ax = grid(plt)
    pk = {r.name: series_passk(r) for r in runs}
    k = max((pk[r.name]["k"] for r in runs), default=0)
    panel_counts(ax[0, 0], runs, {n: p["pass1_counts"] for n, p in pk.items()}, window, col, stem, "a", "pass1",
                 "pass@1", "pass@1 (answer groups)", annotate=True)
    panel_counts(ax[0, 1], runs, {n: p["passk_counts"] for n, p in pk.items()}, window, col, stem, "b", "passk",
                 f"pass@{k}", f"pass@{k} (any hit)")
    panel_counts(ax[0, 2], runs, {n: p["allfail_counts"] for n, p in pk.items()}, window, col, stem, "c", "allfail",
                 "share of groups", f"groups with 0/{k} hits")
    panel_counts(ax[1, 0], runs, {n: p["learnable_counts"] for n, p in pk.items()}, window, col, stem, "d", "learnable",
                 "share of groups", "groups with return var > 0")
    panel(ax[1, 1], runs, {n: p["group_sd"] for n, p in pk.items()}, window, col, stem, "e", "group_sd",
          "std of trainer return", "in-group return std")
    panel(ax[1, 2], runs, {r.name: slim_mean(r, f_num("gate_correct"), kind_is("corrupt")) for r in runs}, window, col, stem, "f",
          "gate_correct", "count / episode", "correct gate verdicts / episode (corrupt)")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def _points(summary: dict[int, dict], key: str, ci_key=None, wilson_key=None) -> dict[int, tuple[float, float]]:
    out = {}
    for k, o in summary.items():
        v = o.get(key)
        if not _finite(v):
            continue
        if wilson_key and isinstance(o.get(wilson_key), (tuple, list)) and all(_finite(x) for x in o[wilson_key]):
            lo, hi = o[wilson_key]
            out[int(k)] = (float(v), float(max(v - lo, hi - v)))
        else:
            ci = o.get(ci_key) if ci_key else None
            out[int(k)] = (float(v), float(ci) if _finite(ci) else float("nan"))
    return out


def abl9_val(A, runs, out, window, col, plt):
    stem = "abl9_val"
    fig, ax = grid(plt)
    valB = {a["run"].name: a["valB"] for a in A}
    valA = {a["run"].name: a["val"] for a in A}
    panel_checkpoints(ax[0, 0], runs, {n: _points(s, "won", "won_ci") for n, s in valB.items()}, col, stem, "a", "valB_won",
                      "task success", "val-B success (480 rows)")
    panel_checkpoints(ax[0, 1], runs, {n: _points(s, "composite", "composite_ci") for n, s in valB.items()}, col, stem, "b",
                      "valB_composite", "terminal + step rewards", "val-B composite return")
    panel_checkpoints(ax[0, 2], runs, {n: _points(s, "dx_hit", wilson_key="dx_hit_wilson") for n, s in valB.items()}, col, stem, "c",
                      "valB_dx_hit", "hit rate", "val-B dx hit (Wilson)")
    panel_checkpoints(ax[1, 0], runs, {n: _points(s, "won", "won_ci") for n, s in valA.items()}, col, stem, "d", "valA_won",
                      "task success", "val-A success (192 rows)", split="val")
    panel_checkpoints(ax[1, 1], runs, {n: _points(s, "composite", "composite_ci") for n, s in valA.items()}, col, stem, "e",
                      "valA_composite", "terminal + step rewards", "val-A composite return", split="val")
    panel_checkpoints(ax[1, 2], runs, {n: _points(s, "mm_recall", wilson_key="mm_recall_wilson") for n, s in valA.items()}, col, stem, "f",
                      "valA_mm_recall", "recall", "val-A mismatch recall", split="val")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def abl10_cost(A, runs, out, window, col, plt):
    stem = "abl10_cost"
    fig, ax = grid(plt)
    panel(ax[0, 0], runs, {r.name: series_metric(r, "timing_s/step") for r in runs}, window, col, stem, "a",
          "step_s", "seconds", "wall-clock / update", annotate=True)
    panel(ax[0, 1], runs, {r.name: series_metric(r, "timing_s/gen") for r in runs}, window, col, stem, "b",
          "gen_s", "seconds", "generation s / update")
    panel(ax[0, 2], runs, {r.name: series_metric(r, "timing_s/update_actor") for r in runs}, window, col, stem, "c",
          "update_s", "seconds", "actor update s / update")
    x_max = _x_max(runs)
    d = ax[1, 0]
    phase_bands(d, runs[0], x_max)
    for r in runs:
        h = series_hours(r)
        if h:
            xs = sorted(h)
            d.plot(xs, [h[x] for x in xs], "-", lw=0.9, color=seed_color(r, runs))
            col.add(stem, "d", "hours", r.name, xs, [h[x] for x in xs])
    d.set_xlim(0.5, x_max + 0.5)
    d.set_ylabel("recorded hours")
    d.set_xlabel("optimizer updates")
    _ticks(d, narrow=True)
    _title(d, "d", "cumulative recorded hours")
    panel(ax[1, 1], runs, {r.name: series_metric(r, "global_seqlen/mean") for r in runs}, window, col, stem, "e",
          "seqlen", "tokens", "sequence length (mean)")
    panel(ax[1, 2], runs, {r.name: series_metric(r, "perf/throughput") for r in runs}, window, col, stem, "f",
          "throughput", "tokens / s", "throughput")
    fig_legend(fig, runs, ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


FIGS = {1: abl1_reward, 2: abl2_reward_by_kind, 3: abl3_hit_by_band, 4: abl4_outcomes, 5: abl5_behaviour,
        6: abl6_credit, 7: abl7_optim, 8: abl8_groups, 9: abl9_val, 10: abl10_cost}


# %%
# ------------------------------------------------------------------ summary tables
def summary_metrics(A) -> dict[str, dict[str, dict[int, float]]]:
    """{metric label: {arm: {update: value}}} -- the per-update series behind the tables."""
    runs = [a["run"] for a in A]
    adv = {a["run"].name: a["adv"] for a in A}
    m = {
        "terminal reward": {r.name: slim_mean(r, f_num("terminal_reward")) for r in runs},
        "trainer return": {r.name: slim_mean(r, trainer_return) for r in runs},
        "record reward": {r.name: slim_mean(r, f_num("reward")) for r in runs},
        "task success": {r.name: series_metric(r, "episode/success_rate") for r in runs},
        "dx hit (answer)": {r.name: {u: c[0] / c[1] for u, c in counts_hit_answer(r).items() if c[1]} for r in runs},
        "terminal, answer": {r.name: slim_mean(r, f_num("terminal_reward"), kind_is("answer")) for r in runs},
        "terminal, corrupt": {r.name: slim_mean(r, f_num("terminal_reward"), kind_is("corrupt")) for r in runs},
        "terminal, ook": {r.name: slim_mean(r, f_num("terminal_reward"), kind_is("ook")) for r in runs},
        "dx rate": {r.name: series_monitor(r, "behaviour", "dx_rate") for r in runs},
        "ook abstain rate": {r.name: series_monitor(r, "behaviour", "ook_abstain_rate") for r in runs},
        "mismatch catch rate": {r.name: series_monitor(r, "behaviour", "mismatch_catch_rate") for r in runs},
        "format forfeits / ep": {r.name: slim_mean(r, f_num("format_forfeits")) for r in runs},
        "asks / ep": {r.name: series_monitor(r, "behaviour", "asks_per_ep") for r in runs},
        "workup / ep": {r.name: slim_mean(r, f_num("workup_turns")) for r in runs},
        "searches / ep": {r.name: slim_mean(r, f_num("searches")) for r in runs},
        "coverage": {r.name: slim_mean(r, f_num("coverage")) for r in runs},
        "turns / ep": {r.name: slim_mean(r, f_num("turns")) for r in runs},
        "|A^E|": {r.name: adv[r.name].get("abs_ae", {}) for r in runs},
        "|A^S|": {r.name: adv[r.name].get("abs_as", {}) for r in runs},
        "A^S != 0 share": {r.name: adv[r.name].get("as_nonzero", {}) for r in runs},
        "entropy": {r.name: series_metric(r, "actor/entropy_loss") for r in runs},
        "ref KL": {r.name: series_metric(r, "actor/kl_loss") for r in runs},
        "ppo KL x1e3": {r.name: {s: v * 1e3 for s, v in series_metric(r, "actor/ppo_kl").items()} for r in runs},
        "response length": {r.name: series_metric(r, "response_length/mean") for r in runs},
        "s / update": {r.name: series_metric(r, "timing_s/step") for r in runs},
    }
    for band in ("easy", "medium", "hard"):
        m[f"dx hit, {band}"] = {r.name: {u: c[0] / c[1] for u, c in series_difficulty_counts(r).get(band, {}).items() if c[1]}
                                for r in runs}
    return m


def _welch_p(a: list[float], b: list[float]) -> float:
    try:
        from scipy import stats
        return float(stats.ttest_ind(a, b, equal_var=False).pvalue) if len(a) > 1 and len(b) > 1 else float("nan")
    except Exception:  # noqa: BLE001
        return float("nan")


def windows_for(ref: Run) -> dict[str, tuple[int, int]]:
    w = {}
    for p in phase_bounds(ref):
        w[p["name"]] = (p["start"], p["end"])
    if not w:
        w = {"P1": (1, 40), "P2": (41, 88), "P3": (89, 152), "P4": (153, 256)}
    last = ref.last_update
    w["last 40"] = (max(1, last - 39), last)
    w["1-200 (all arms)"] = (1, 200)
    return w


def write_summary(A, out: Path, metrics: dict) -> str:
    runs = [a["run"] for a in A]
    ref = runs[0]
    wins = windows_for(ref)
    rows = []
    for metric, per_arm in metrics.items():
        for wname, (lo, hi) in wins.items():
            base_vals = {u: v for u, v in per_arm.get(ref.name, {}).items() if lo <= u <= hi}
            for r in runs:
                s = {u: v for u, v in per_arm.get(r.name, {}).items() if lo <= u <= hi}
                if not s:
                    continue
                xs = list(s.values())
                row = {"metric": metric, "window": wname, "from": lo, "to": hi, "arm": r.name, "n_updates": len(xs),
                       "mean": st.mean(xs), "std": st.stdev(xs) if len(xs) > 1 else float("nan"),
                       "first": s[min(s)], "last": s[max(s)]}
                if r is not ref and base_vals:
                    common = sorted(set(s) & set(base_vals))
                    if common:
                        d = [s[u] - base_vals[u] for u in common]
                        row.update({"delta_vs_ref": st.mean(d), "delta_std": st.stdev(d) if len(d) > 1 else float("nan"),
                                    "n_paired": len(common), "welch_p": _welch_p([s[u] for u in common], [base_vals[u] for u in common])})
                rows.append(row)
    cols = ["metric", "window", "from", "to", "arm", "n_updates", "mean", "std", "first", "last", "delta_vs_ref", "delta_std", "n_paired", "welch_p"]
    with (out / "ablation_summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in cols})
    # markdown: one table per window, metrics x arms (mean ± std over updates; delta vs reference in brackets)
    md = ["# Seed-2 ablation telemetry summary", "",
          "Cell = mean ± std over the per-update values inside the window (std = update-to-update spread, NOT seed variance; "
          "every arm is one training run). [Δ] = mean paired difference to the reference over the updates both arms have; "
          "p = Welch t-test over those per-update values, descriptive only (updates are autocorrelated).", ""]
    arms = [r.name for r in runs]
    for wname, (lo, hi) in wins.items():
        md += [f"## {wname} (updates {lo}-{hi})", "", "| metric | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for metric in metrics:
            cells = []
            for arm in arms:
                row = next((x for x in rows if x["metric"] == metric and x["window"] == wname and x["arm"] == arm), None)
                if row is None:
                    cells.append("n/a")
                    continue
                c = f"{row['mean']:.3f} ± {row['std']:.3f}" if _finite(row["std"]) else f"{row['mean']:.3f}"
                if "delta_vs_ref" in row:
                    c += f" [{row['delta_vs_ref']:+.3f}"
                    c += f", p {row['welch_p']:.2g}]" if _finite(row["welch_p"]) else "]"
                cells.append(c)
            md.append(f"| {metric} | " + " | ".join(cells) + " |")
        md.append("")
    # val-B / val-A checkpoints
    for split in ("valB", "val"):
        md += [f"## {'val-B (480 rows)' if split == 'valB' else 'val-A (192 rows)'} per checkpoint", "",
               "| arm | checkpoint | n | success | composite ± CI | dx hit | mm recall | ook recall | asks | workup |", "|---|---|---|---|---|---|---|---|---|---|"]
        for a in A:
            for k, o in sorted(a[split].items()):
                f = lambda key, nd=3: f"{o[key]:.{nd}f}" if _finite(o.get(key)) else "n/a"   # noqa: E731
                md.append(f"| {a['run'].name} | {k} | {o.get('n', '')} | {f('won')} | {f('composite')} ± {f('composite_ci')} | "
                          f"{f('dx_hit')} | {f('mm_recall')} | {f('ook_recall')} | {f('asks', 2)} | {f('workup', 2)} |")
        md.append("")
    text = "\n".join(md)
    (out / "ablation_summary.md").write_text(text, encoding="utf-8")
    return text


def write_meta(A, out: Path, window: int, mech: dict[str, str]) -> None:
    meta = {}
    for a in A:
        r = a["run"]
        meta[r.name] = {
            "mechanism": mech.get(r.name, ""), "segments": getattr(r, "segments", []), "last_update": r.last_update,
            "n_slim_episodes": len(r.slim), "dropped_partial_episodes": r.dropped_partial,
            "missing_updates": sorted(set(range(1, r.last_update + 1)) - set(r.metrics)),
            "group_rows": len(r.groups), "val_checkpoints": sorted(a["val"]), "valB_checkpoints": sorted(a["valB"]),
            "phases": phase_bounds(r), "knobs": {k: r.knobs.get(k) for k in KNOB_KEYS}, "notes": a["notes"],
        }
    (out / "arms.json").write_text(json.dumps({"window": window, "arms": meta}, indent=1, default=str), encoding="utf-8")


def captions(A, window: int, mech: dict[str, str]) -> str:
    lines = ["# Captions (seed-2 ablation telemetry)", "",
             f"Every curve: one arm, phase-segmented centred rolling mean over {window} updates, shadow = 95% CI of the smoothed "
             "value (t-interval over the window's per-update values; Wilson on pooled counts for rates). Phases shaded from the "
             "reference schedule; C3-flat runs every update at the final budgets. x = optimizer updates.", ""]
    for a in A:
        r = a["run"]
        lines.append(f"- **{r.name}** ({r.last_update} updates, {len(r.slim)} episodes): {mech.get(r.name, '')}")
    lines += ["",
              "- abl1_reward: (a) terminal reward (env), (b) trainer return (A^E stream), (c) record reward with local penalties, "
              "(d) trainer task success, (e) diagnosis hit rate on answer tasks, (f) trainer sequence score.",
              "- abl2_reward_by_kind: terminal reward (top) and task success (bottom) per task kind answer / corrupt / ook.",
              "- abl3_hit_by_band: hit rate on easy / medium / hard answer tasks (slim answer rows only); dx rate, ook abstention, "
              "false abstention. Band mix is set by the curriculum quotas, so compare arms at the same update.",
              "- abl4_outcomes: format forfeits, rule no-ops, invalid turns per episode; mismatch catch and false-claim rates; "
              "workup budget exhausted share.",
              "- abl5_behaviour: asks, workup orders, searches, integrity checks, coverage, turns per episode with the reference "
              "phase caps (grey). Budget-confounded: a cap change moves these by itself.",
              "- abl6_credit: |A^E|, |A^S|, A^S non-zero share, rows in anchor groups >= 2, batch advantage std, max advantage. "
              "GRPO has no anchor groups (empty). mean-norm keeps the non-zero share and shrinks |A^S|.",
              "- abl7_optim: entropy, approximate update KL, reference KL, PPO clip fraction, gradient norm, response length.",
              "- abl8_groups: pass@1 / pass@k / zero-hit share over answer episode groups, learnable-group share, in-group return "
              "std, gate verdict correctness on corrupt tasks.",
              "- abl9_val: val-B (rl_val_extended, 480 rows; B-uniform, mean-norm, reference only) and val-A (rl_val, 192 rows) per "
              "checkpoint with cluster-bootstrap / Wilson intervals. Few checkpoints: read as levels, not trends.",
              "- abl10_cost: seconds per update (total, generation, actor update), cumulative recorded hours, sequence length, "
              "throughput. Hardware differs between boxes; compare shapes, not levels."]
    return "\n".join(lines) + "\n"


# %%
# ------------------------------------------------------------------ driver
def write_raw_csvs(col: Collector, out: Path, stem: str, arms: list[str]) -> None:
    """Beside <stem>.csv (raw + smoothed rows, long): <stem>_raw_long.csv (panel, series, arm, update, value; raw
    per-update values only) and <stem>_raw_wide.csv (metric, update, one column per arm)."""
    raw = [r for r in col.rows if r["figure"] == stem and "_smooth" not in r["series"] and "_pooled" not in r["series"]
           and r["seed"] != "mean"]
    with (out / f"{stem}_raw_long.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "series", "arm", "update", "value"])
        for r in raw:
            w.writerow([r["panel"], r["series"], r["seed"], r["x"], r["y"]])
    wide: dict[tuple, dict[str, float]] = {}
    order: list[tuple] = []
    for r in raw:
        k = (r["panel"], r["series"], r["x"])
        if k not in wide:
            wide[k] = {}
            order.append(k)
        wide[k][r["seed"]] = r["y"]
    order.sort(key=lambda k: (k[0], k[1], float(k[2])))
    with (out / f"{stem}_raw_wide.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["panel", "metric", "update", *arms])
        for k in order:
            w.writerow([k[0], k[1], k[2], *[wide[k].get(a, "") for a in arms]])


def export_integrated(A, out: Path) -> None:
    """One integrated table set per arm after the segment splice (<out>/integrated/<arm>_*.csv):
    _metrics.csv  = every trainer scalar per update (ckpt/metrics.jsonl, continuation renumbered, superseded parent
                    updates removed, re-logged steps = last row), plus `segment` = which telemetry dir the row came from;
    _monitor.csv  = monitor_steps behaviour.* / credit.* per update;
    _episodes.csv = slim-record aggregates per update (n, terminal / trainer / record reward, success, dx hit, dx rate,
                    workup, searches, asks-free coverage, forfeits, no-ops)."""
    d = out / "integrated"
    d.mkdir(parents=True, exist_ok=True)
    for a in A:
        r = a["run"]
        name = r.name.replace(" ", "_")
        seg_of = {}
        for u, row in r.metrics.items():
            src = row.get("_segment") or ""
            seg_of[u] = src
        keys = sorted({k for row in r.metrics.values() for k in row if not isinstance(row[k], (dict, list))})
        with (d / f"{name}_metrics.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["update", "segment", *keys])
            for u in sorted(r.metrics):
                row = r.metrics[u]
                w.writerow([u, seg_of.get(u, ""), *[row.get(k, "") for k in keys]])
        mon_keys = sorted({f"{sec}.{k}" for row in r.monitor.values() for sec in ("behaviour", "credit", "phase")
                           for k, v in (row.get(sec) or {}).items() if not isinstance(v, (dict, list))})
        with (d / f"{name}_monitor.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["update", *mon_keys])
            for u in sorted(r.monitor):
                row = r.monitor[u]
                w.writerow([u, *[(row.get(k.split(".")[0]) or {}).get(k.split(".", 1)[1], "") for k in mon_keys]])
        per: dict[int, list[dict]] = defaultdict(list)
        for rec in r.slim:
            per[update_of(rec)].append(rec)
        with (d / f"{name}_episodes.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["update", "n_episodes", "terminal_reward", "trainer_return", "record_reward", "task_success",
                        "dx_hit_answer", "dx_rate", "n_answer", "n_corrupt", "n_ook", "workup_turns", "searches",
                        "coverage", "turns", "format_forfeits", "rule_noops", "invalid_turns"])
            for u in sorted(per):
                rows = per[u]
                ans = [x for x in rows if x.get("task_kind") == "answer"]
                mean = lambda f, xs=rows: (st.mean(f(x) for x in xs) if xs else "")   # noqa: E731
                w.writerow([u, len(rows), mean(f_num("terminal_reward")), mean(trainer_return), mean(f_num("reward")),
                            mean(lambda x: float(slim_won(x))), mean(lambda x: float(is_hit(x)), ans),
                            mean(lambda x: float(x.get("outcome_kind") == "dx")), len(ans),
                            sum(1 for x in rows if x.get("task_kind") == "corrupt"),
                            sum(1 for x in rows if x.get("task_kind") == "ook"), mean(f_num("workup_turns")),
                            mean(f_num("searches")), mean(f_num("coverage")), mean(f_num("turns")),
                            mean(f_num("format_forfeits")), mean(f_num("rule_noops")), mean(f_num("invalid_turns"))])
    notes = {a["run"].name: {"segments": getattr(a["run"], "segments", []), "notes": a["notes"],
                             "last_update": a["run"].last_update, "n_episodes": len(a["run"].slim)} for a in A}
    lines = ["# Integrated per-arm telemetry (after the segment splice)", "",
             "One row per optimizer update. A continuation launched in a fresh RUN_DIR is renumbered to absolute updates and "
             "replaces the parent's updates after the branch point; re-logged steps keep the last row; re-rolled episodes keep "
             "the last attempt. Files: <arm>_metrics.csv (trainer scalars), <arm>_monitor.csv (behaviour/credit/phase monitors), "
             "<arm>_episodes.csv (slim-record aggregates).", ""]
    for n, v in notes.items():
        lines.append(f"- **{n}**: {v['last_update']} updates, {v['n_episodes']} episodes; segments {v['segments']}")
        lines += [f"  - {x}" for x in v["notes"]]
    (d / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def render(A, out: Path, window: int = 8, figs=None) -> list[str]:
    plt = tc._mpl()
    out.mkdir(parents=True, exist_ok=True)
    runs = [a["run"] for a in A]
    col = Collector()
    col.series["valB"] = defaultdict(dict)
    written = []
    for num in sorted(FIGS):
        if figs and num not in figs:
            continue
        stem = FIGS[num](A, runs, out, window, col, plt)
        col.write_csv(out / f"{stem}.csv", stem)
        write_raw_csvs(col, out, stem, [r.name for r in runs])
        written.append(stem)
        print("wrote", out / f"{stem}.png", flush=True)
    mech = {label: m for label, _s, m in ARMS}
    export_integrated(A, out)
    metrics = summary_metrics(A)
    write_summary(A, out, metrics)
    write_meta(A, out, window, mech)
    col.series["meta"].update({"window": window, "arms": [r.name for r in runs],
                               "summary_windows": windows_for(runs[0])})
    (out / "series.json").write_text(json.dumps(col.series, indent=1, default=str), encoding="utf-8")
    (out / "captions.md").write_text(captions(A, window, mech), encoding="utf-8")
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE.parent / "docs" / "figures_ablation")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--figs", default="", help="comma list of figure numbers 1..10 (default all)")
    ap.add_argument("--arms", default="", help="comma list of arm labels to include (default all six)")
    ap.add_argument("--val-pool", type=Path, default=None)
    ap.add_argument("--diagnostics", action="store_true",
                    help="also render training_curves fig1..fig10 for the same arms into <out>/diagnostics "
                         "(keeps val + group records in memory; needs episodes/trajectories.jsonl for fig5/6/9)")
    ap.add_argument("--traj-every", type=int, default=8)
    ap.add_argument("--list", action="store_true", help="load, print segments / updates / gaps, no figures")
    a = ap.parse_args(argv)
    only = [x.strip() for x in a.arms.split(",") if x.strip()] or None
    LEAN["groups"] = not a.diagnostics
    A = load_all(only=only, val_pool=a.val_pool, keep_val=a.diagnostics, keep_groups=a.diagnostics)
    if a.list:
        for x in A:
            r = x["run"]
            print(f"{r.name}: segments {getattr(r, 'segments', [])}, last update {r.last_update}, phases "
                  f"{[(p['name'], p['start'], p['end']) for p in phase_bounds(r)]}")
        return 0
    figs = [int(x) for x in a.figs.split(",") if x.strip()] or None
    render(A, a.out, window=a.window, figs=figs)
    if a.diagnostics:
        runs = [x["run"] for x in A]
        tc.render_all(runs, a.out / "diagnostics", window=a.window, traj_updates=[1, 100, "last"], seed_mean="off",
                      traj_every=a.traj_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
