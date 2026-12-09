from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                              # val_metrics (same dir)
sys.path.insert(0, str(HERE.parent / "core"))              # export_gigpo.evidence_coverage
sys.path.insert(0, str(HERE.parent / "core" / "tools"))    # gigpo_sim.trainer_returns
import val_metrics as vm                                   # noqa: E402
from gigpo_sim import trainer_returns as _trainer_returns  # noqa: E402


def evidence_coverage(*args, **kwargs):
    """Load environment dependencies only for the optional legacy diagnostics."""
    from export_gigpo import evidence_coverage as implementation
    return implementation(*args, **kwargs)

DX_BAR = vm.DX_BAR
MISMATCH_KINDS = vm.MISMATCH_KINDS
DEFAULT_VAL_POOL = HERE.parent / "data" / "rl_val.jsonl"
BANDS = ("easy", "medium", "hard", "unsolvable")
EPISODE_PHASES = ("history", "begin_workup", "workup", "gate", "forfeit", "terminal")
ENV_PHASES = ("history", "workup", "gate", "conclude")
TASK_KINDS = ("answer", "corrupt", "ook")
Z95 = 1.96
REPLICATE_KNOBS = ("SFT_CKPT", "POOL", "VAL_POOL", "SCHEDULE", "CODE_SHA")
# the eight categorical slots in fixed order (adjacent-pair CVD / normal-vision checks pass); never cycled
SEED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BAND_COLORS = {"easy": "#86b6ef", "medium": "#2a78d6", "hard": "#104281", "unsolvable": "#898781"}
SEQ_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
PHASE_RAMP = {"history": "#9ec5f4", "begin_workup": "#6da7ec", "workup": "#3987e5", "gate": "#1c5cab",
              "conclude": "#0d366b", "terminal": "#0d366b", "forfeit": "#898781"}
KIND_STYLE = {"answer": "-", "corrupt": "--", "ook": ":"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
PHASE_WASH = "#ecebe6"
TEXT_W = 5.5         


# ============================================================================ loading
def _jsonl(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:          # a partially written last line
                continue
    return out


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def gen_for_step(lineage: list[dict], step: int) -> int:
    """Generation that owns 0-based `step` (a relaunch from N re-rolls step N itself)."""
    g = 0
    for e in sorted(lineage, key=lambda e: (int(e["from_step"]), int(e["generation"]))):
        if int(e["from_step"]) <= step:
            g = int(e["generation"])
    return g


def update_of(slim_row: dict) -> int:
    """Optimizer update the episode was collected for: 0-based global_step + 1."""
    return int(slim_row.get("global_step") or 0) + 1


def _align_positional(lines: list[dict], templates: list[tuple[str, list[int]]], n_steps: int,
                      what: str, name: str) -> dict[int, dict]:
    """Files with one line per trainer step and no step key (gigpo_groups, panel_steps). The line order is
    the trainer's step order, the same order monitor_steps.jsonl / ckpt/metrics.jsonl were appended in, so
    the first template (label, raw step sequence) with the same line count gives line i -> step
    template[i]; a step logged twice (a relaunch re-rolling it) keeps its LAST line. With no matching
    template the file is head-aligned (line i -> update i; the usual cause is one trailing line for the
    step in progress, which the caller then cuts) and a note is printed."""
    if not lines:
        return {}
    for label, seq in templates:
        if seq and len(seq) == len(lines):
            out: dict[int, dict] = {}
            for step, row in zip(seq, lines):
                out[int(step)] = row
            return out
    print(f"[{name}] {what}: {len(lines)} lines match neither {' nor '.join(f'{l} ({len(s)})' for l, s in templates)}; "
          f"head-aligned (line i = update i)", file=sys.stderr)
    return {i + 1: row for i, row in enumerate(lines)}


@dataclass
class Run:
    name: str
    path: Path
    knobs: dict = field(default_factory=dict)
    lineage: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)      # update -> trainer row
    monitor: dict = field(default_factory=dict)      # update -> monitor row
    groups: dict = field(default_factory=dict)       # update -> gigpo_groups row
    slim: list = field(default_factory=list)         # lineage-filtered, completed-update episodes
    val: dict = field(default_factory=dict)          # checkpoint -> val-A records (series.json only)
    valB: dict = field(default_factory=dict)         # checkpoint -> val-B records (valB/global_step_<k>_g<gen>/)
    chunks: list = field(default_factory=list)       # curriculum chunk headers
    panel_steps: dict = field(default_factory=dict)  # update -> judge-panel spend row
    val_pool: dict = field(default_factory=dict)     # pmcid -> pool row
    dropped_partial: int = 0                         # slim rows of an incomplete final batch

    @property
    def seed_idx(self) -> int:
        try:
            return int(self.knobs.get("SEED_IDX") or 0)
        except (TypeError, ValueError):
            return 0

    @property
    def last_update(self) -> int:
        return max(self.metrics) if self.metrics else (max(self.monitor) if self.monitor else 0)

    @property
    def gamma(self) -> float:
        try:
            return float(self.knobs.get("GAMMA") or 0.99)
        except (TypeError, ValueError):
            return 0.99

    @property
    def init_label(self) -> str:
        """Basename of SFT_CKPT; a generic leaf (merged / model / ckpt) takes its parent too."""
        ck = str(self.knobs.get("SFT_CKPT") or "")
        if not ck:
            return "?"
        parts = ck.replace("\\", "/").rstrip("/").split("/")
        if parts[-1].lower() in {"merged", "model", "ckpt", "checkpoint", "final"} and len(parts) > 1:
            return "/".join(parts[-2:])
        return parts[-1]


def load_run(name: str, path: str | Path, val_pool: str | Path | None = None) -> Run:
    R = Path(path)
    run = Run(name=name, path=R)
    if (R / "launch_knobs.json").exists():
        run.knobs = json.loads((R / "launch_knobs.json").read_text(encoding="utf-8"))
    run.lineage = [{"from_step": 0, "generation": 0}]
    if (R / "lineage.json").exists():
        run.lineage = json.loads((R / "lineage.json").read_text(encoding="utf-8"))["lineage"]
    # trainer + monitor: keyed by their 1-based step; a re-logged step keeps the LAST row. The raw line
    # order of both files is kept as the alignment template for the step-less sidecars below.
    met_raw = [row for row in _jsonl(R / "ckpt" / "metrics.jsonl") if row.get("step") is not None]
    mon_raw = [row for row in _jsonl(R / "monitor_steps.jsonl") if row.get("step") is not None]
    for row in met_raw:
        run.metrics[int(row["step"])] = row
    for row in mon_raw:
        run.monitor[int(row["step"])] = row
    templates = [("monitor_steps.jsonl", [int(r["step"]) for r in mon_raw]),
                 ("ckpt/metrics.jsonl", [int(r["step"]) for r in met_raw])]
    n_steps = len(run.metrics)
    last = max(run.metrics) if run.metrics else None
    run.groups = _align_positional(_jsonl(R / "gigpo_groups.jsonl"), templates, n_steps, "gigpo_groups.jsonl", name)
    run.panel_steps = _align_positional(_jsonl(R / "episodes" / "panel_steps.jsonl"), templates, n_steps,
                                        "episodes/panel_steps.jsonl", name)
    if last is not None:      # a sidecar line for the step in progress has no completed update behind it
        run.groups = {s: r for s, r in run.groups.items() if s <= last}
        run.panel_steps = {s: r for s, r in run.panel_steps.items() if s <= last}
    # slim: the generation that fed the final model at each step, completed updates only
    slim = [r for r in _jsonl(R / "slim_records.jsonl")
            if r.get("global_step") is not None
            and int(r.get("run_generation") or 0) == gen_for_step(run.lineage, int(r["global_step"]))]
    if last is not None:
        kept = [r for r in slim if update_of(r) <= last]
        run.dropped_partial = len(slim) - len(kept)
        if run.dropped_partial:
            print(f"[{name}] dropped {run.dropped_partial} episodes beyond completed update {last} (partial batch)",
                  file=sys.stderr)
        slim = kept
    run.slim = slim
    vpath = R / "episodes" / "trajectories_val.jsonl"
    if vpath.exists():
        run.val = {int(k): v for k, v in vm.load_groups(vpath, None).items() if int(k) >= 0}
    run.valB = load_val(R)
    for p in sorted((R / "curriculum").glob("chunk_*.json")) if (R / "curriculum").exists() else []:
        try:
            run.chunks.append(json.loads(p.read_text(encoding="utf-8"))["header"])
        except (json.JSONDecodeError, KeyError):
            continue
    run.chunks.sort(key=lambda h: int(h.get("chunk", 0)))
    pool_path = Path(val_pool) if val_pool else DEFAULT_VAL_POOL
    if pool_path.exists():
        for r in _jsonl(pool_path):
            run.val_pool.setdefault(r["pmcid"], r)
    return run


_VALB_DIR = re.compile(r"^global_step_(\d+)_g(\d+)$")


def load_val(R: Path) -> dict[int, list[dict]]:
    """Val-B (rl_val_extended, 480 rows, frozen budget) records per checkpoint from
    valB/global_step_<k>_g<gen>/episodes/trajectories_val.jsonl. The records inside are stamped
    global_step 0 (a VAL_ONLY launch), so the checkpoint comes from the directory name; a checkpoint
    evaluated again under a later generation keeps the newest generation's directory."""
    out: dict[int, tuple[int, list[dict]]] = {}
    base = R / "valB"
    if not base.exists():
        return {}
    for d in sorted(base.iterdir()):
        m = _VALB_DIR.match(d.name)
        if not m:
            continue
        rows = _jsonl(d / "episodes" / "trajectories_val.jsonl")
        if not rows:
            continue
        k, gen = int(m.group(1)), int(m.group(2))
        if k not in out or gen >= out[k][0]:
            out[k] = (gen, rows)
    return {k: rows for k, (gen, rows) in sorted(out.items())}


def run_label(run: Run) -> str:
    """Legend text for a run: the name given on the command line, nothing appended."""
    return run.name


def pooled_runs(runs: list[Run]) -> list[Run]:
    """Runs whose counts may be pooled in the 'runs pooled' panels: the GiGPO runs (a GRPO arm is drawn
    per run only -- its anchors exist but its trainer used no step-level credit)."""
    g = [r for r in runs if str(r.knobs.get("ALGO") or "gigpo").lower() == "gigpo"]
    return g or runs


def pooled_label(runs: list[Run]) -> str:
    g = pooled_runs(runs)
    return "GiGPO runs pooled" if len(g) < len(runs) or any(str(r.knobs.get("ALGO") or "").lower() == "gigpo" for r in g) else "runs pooled"


def replicate_seeds(runs: list[Run]) -> bool:
    """True when the runs differ only by seed (same init checkpoint, pools, schedule, code)."""
    if len(runs) < 2:
        return False
    return all(len({str(r.knobs.get(k)) for r in runs}) == 1 for k in REPLICATE_KNOBS)


# ============================================================================ phases
def phase_bounds(run: Run) -> list[dict]:
    """Curriculum phases in update numbering: [{name, start, end, caps, quotas, r_ook}], inclusive."""
    out: list[dict] = []
    for h in run.chunks:
        ph = int(h.get("phase", 0))
        a, b = (int(x) for x in h.get("steps", [0, 0]))
        caps = h.get("caps") or {}
        if out and out[-1]["phase"] == ph:
            out[-1]["end"] = b
            continue
        out.append({"phase": ph, "name": caps.get("name") or f"P{ph}", "start": a + 1, "end": b,
                    "caps": caps, "quotas": h.get("quotas") or {}, "r_ook": h.get("r_ook")})
    return out


def phase_of(run: Run, update: int) -> str | None:
    for p in phase_bounds(run):
        if p["start"] <= update <= p["end"]:
            return p["name"]
    return None


def phase_map(run: Run) -> dict[int, str]:
    """update -> phase name for every update the run has (smoothing segments)."""
    bounds = phase_bounds(run)
    out = {}
    for s in sorted(set(run.metrics) | set(run.monitor) | {update_of(r) for r in run.slim}):
        for p in bounds:
            if p["start"] <= s <= p["end"]:
                out[s] = p["name"]
                break
    return out


# ============================================================================ series (pure)
def series_metric(run: Run, key: str) -> dict[int, float]:
    return {s: float(row[key]) for s, row in sorted(run.metrics.items()) if _finite(row.get(key))}


def series_monitor(run: Run, section: str, key: str) -> dict[int, float]:
    out = {}
    for s, row in sorted(run.monitor.items()):
        v = (row.get(section) or {}).get(key)
        if _finite(v):
            out[s] = float(v)
    return out


def is_hit(r: dict) -> bool:
    """Diagnosis hit as val_metrics counts it: dx outcome with fused dx_score >= DX_BAR."""
    return r.get("outcome_kind") == "dx" and float(r.get("dx_score") or 0.0) >= DX_BAR


def trainer_return(r: dict) -> float:
    """The episode-level return the trainer normalised (A^E stream): slim `trainer_return`, else terminal."""
    v = r.get("trainer_return")
    return float(v) if _finite(v) else float(r.get("terminal_reward") or 0.0)


def episode_won(r: dict) -> bool:
    """core/sp_consult_gym.episode_won on a record with meta/metrics -- the flag the trainer logs as
    episode/success_rate: a diagnosis whose dx_score (else outcome_reward) >= 1.0, a caught mismatch
    with terminal > 0, or an out-of-knowledge abstention on an ook task."""
    m = r.get("metrics") or {}
    kind = m.get("outcome_kind")
    if kind == "dx":
        measurement = m.get("required_tests") or {}
        if measurement.get("schema") == "diagnostic_sufficiency/v1" and measurement.get("sufficient") is not True:
            return False
        if m.get("diagnostic_sufficient") is False:
            return False
        v = m.get("dx_score")
        if v is None:
            v = m.get("outcome_reward")
        return float(v or 0.0) >= 1.0
    if kind in MISMATCH_KINDS:
        return float(m.get("terminal_reward") or 0.0) > 0.0
    if kind == "defer_ook":
        return (r.get("meta") or {}).get("task_kind") == "ook"
    return False


def slim_won(r: dict) -> bool:
    """episode_won on a slim record (flat fields)."""
    return episode_won({"meta": {"task_kind": r.get("task_kind")}, "metrics": r})


def _slim_groups(run: Run) -> dict[int, dict[str, list[dict]]]:
    by_step: dict[int, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in run.slim:
        by_step[update_of(r)][r.get("episode_group_uid") or f"{r.get('pmcid')}|{r.get('task_kind')}"].append(r)
    return by_step


def series_passk(run: Run) -> dict:
    """Answer-task episode groups: pass@1 (mean hit), pass@k (any hit), zero-hit share; all groups:
    share with an episode-level signal (in-group trainer-return variance > 0) and mean in-group std."""
    pass1, passk, allfail, learnable, group_sd = {}, {}, {}, {}, {}
    pass1_c, passk_c, allfail_c, learnable_c = {}, {}, {}, {}
    ksizes: Counter = Counter()
    for s, groups in sorted(_slim_groups(run).items()):
        multi = [g for g in groups.values() if len(g) > 1]
        ans = [g for g in multi if g[0].get("task_kind") == "answer"]
        if ans:
            flat = [is_hit(r) for g in ans for r in g]
            hit_groups = sum(any(is_hit(r) for r in g) for g in ans)
            pass1[s] = sum(flat) / len(flat)
            passk[s] = hit_groups / len(ans)
            allfail[s] = 1.0 - passk[s]
            pass1_c[s], passk_c[s], allfail_c[s] = (sum(flat), len(flat)), (hit_groups, len(ans)), (len(ans) - hit_groups, len(ans))
            ksizes.update(len(g) for g in ans)
        if multi:
            n_learn = sum(st.pvariance([trainer_return(r) for r in g]) > 1e-9 for g in multi)
            learnable[s] = n_learn / len(multi)
            learnable_c[s] = (n_learn, len(multi))
            group_sd[s] = st.mean(st.pstdev([trainer_return(r) for r in g]) for g in multi)
    k = ksizes.most_common(1)[0][0] if ksizes else 0
    return {"pass1": pass1, "passk": passk, "allfail": allfail, "learnable": learnable,
            "group_sd": group_sd, "k": k, "pass1_counts": pass1_c, "passk_counts": passk_c,
            "allfail_counts": allfail_c, "learnable_counts": learnable_c}


def counts_success_by_kind(run: Run) -> dict[str, dict[int, tuple[int, int]]]:
    """(won, n) per update and task kind (episode_won on slim records) -- poolable across runs."""
    counts: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in run.slim:
        c = counts[str(r.get("task_kind") or "?")][update_of(r)]
        c[0] += int(slim_won(r))
        c[1] += 1
    return {k: {s: (c[0], c[1]) for s, c in sorted(d.items())} for k, d in counts.items()}


def series_success_by_kind(run: Run) -> dict[str, dict[int, float]]:
    """Task success (episode_won) per update and task kind, from slim records."""
    return {k: {s: c[0] / c[1] for s, c in d.items() if c[1]} for k, d in counts_success_by_kind(run).items()}


def counts_hit_answer(run: Run) -> dict[int, tuple[int, int]]:
    """(hits, n) per update over answer-task episodes."""
    out: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in run.slim:
        if r.get("task_kind") != "answer":
            continue
        c = out[update_of(r)]
        c[0] += int(is_hit(r))
        c[1] += 1
    return {s: (c[0], c[1]) for s, c in sorted(out.items())}


def series_budget_matched_hit(run: Run, workup_cap: int = 10) -> dict[int, tuple[int, int]]:
    """(hits, n) per update over answer-task episodes that used <= workup_cap workup turns.
    A diagnostic (selection on the policy's own behaviour), not a causal control."""
    out: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for r in run.slim:
        if r.get("task_kind") != "answer" or int(r.get("workup_turns") or 0) > workup_cap:
            continue
        c = out[update_of(r)]
        c[0] += int(is_hit(r))
        c[1] += 1
    return {s: (c[0], c[1]) for s, c in sorted(out.items())}


def series_difficulty_counts(run: Run) -> dict[str, dict[int, tuple[int, int]]]:
    """(hits, n) per update and difficulty band over ANSWER-task episodes only (slim records); the
    monitor's n_by_difficulty also counts corrupt and ook rows, so it is not used."""
    out: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in run.slim:
        if r.get("task_kind") != "answer":
            continue
        band = str(r.get("difficulty") or "?")
        c = out[band][update_of(r)]
        c[0] += int(is_hit(r))
        c[1] += 1
    return {b: {s: (c[0], c[1]) for s, c in sorted(d.items())} for b, d in out.items()}


def series_advantage_stats(run: Run) -> dict[str, dict[int, float]]:
    """From gigpo_groups.jsonl per update: mean |A^E|, mean |A^S|, their population std and the share of
    rows with a non-zero step advantage (all trained rows of the update, pad duplicates included)."""
    out: dict[str, dict[int, float]] = {k: {} for k in ("abs_ae", "abs_as", "sd_ae", "sd_as", "as_nonzero")}
    for s, row in sorted(run.groups.items()):
        ae = [float(x) for g in (row.get("groups") or {}).values() for x in (g.get("ae") or []) if _finite(x)]
        as_ = [float(x) for g in (row.get("groups") or {}).values() for x in (g.get("as") or []) if _finite(x)]
        if ae:
            out["abs_ae"][s] = st.mean(abs(x) for x in ae)
            out["sd_ae"][s] = st.pstdev(ae) if len(ae) > 1 else 0.0
        if as_:
            out["abs_as"][s] = st.mean(abs(x) for x in as_)
            out["sd_as"][s] = st.pstdev(as_) if len(as_) > 1 else 0.0
            out["as_nonzero"][s] = sum(1 for x in as_ if abs(x) > 1e-9) / len(as_)
    return out


def _window(s: int, window: int) -> tuple[int, int]:
    return s - window // 2, s + (window - 1) // 2


def _in_window(t: int, s: int, window: int, segment) -> bool:
    lo, hi = _window(s, window)
    return lo <= t <= hi and (segment is None or segment.get(t) == segment.get(s))


def rolling_ratio(counts: dict[int, tuple[int, int]], window: int, segment=None) -> dict[int, float]:
    """Pooled num/den over a centred window of `window` updates (edges shortened); with `segment`
    (update -> id) only updates of the same segment are pooled, so no window crosses a phase edge."""
    out = {}
    for s in sorted(counts):
        num = sum(counts[t][0] for t in counts if _in_window(t, s, window, segment))
        den = sum(counts[t][1] for t in counts if _in_window(t, s, window, segment))
        if den:
            out[s] = num / den
    return out


def rolling_mean(series: dict[int, float], window: int, segment=None) -> dict[int, float]:
    out = {}
    for s in sorted(series):
        xs = [series[t] for t in series if _in_window(t, s, window, segment)]
        if xs:
            out[s] = st.mean(xs)
    return out


def rolling_stats(series: dict[int, float], window: int, segment=None) -> dict[int, tuple[float, float, float, int]]:
    """Centred, phase-segmented rolling mean with its 95% CI: mean ± 1.96·std/√n over the n per-update
    values inside the window (the shadow drawn around every smoothed curve)."""
    out = {}
    for s in sorted(series):
        xs = [series[t] for t in series if _in_window(t, s, window, segment)]
        if not xs:
            continue
        m, n = st.mean(xs), len(xs)
        half = Z95 * st.stdev(xs) / math.sqrt(n) if n > 1 else 0.0
        out[s] = (m, m - half, m + half, n)
    return out


def rolling_ratio_ci(counts: dict[int, tuple[int, int]], window: int, segment=None) -> dict[int, tuple[float, float, float]]:
    """Pooled num/den over the window with a Wilson 95% interval on the pooled counts (rates built from
    episode or turn counts)."""
    out = {}
    for s in sorted(counts):
        num = sum(counts[t][0] for t in counts if _in_window(t, s, window, segment))
        den = sum(counts[t][1] for t in counts if _in_window(t, s, window, segment))
        if den:
            lo, hi = wilson(num, den)
            out[s] = (num / den, lo, hi)
    return out


def pool_counts(per_run: dict[str, dict[int, tuple[int, int]]]) -> dict[int, tuple[int, int]]:
    """Sum (num, den) across runs per update."""
    tot: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for d in per_run.values():
        for s, (a, b) in d.items():
            tot[s][0] += a
            tot[s][1] += b
    return {s: (c[0], c[1]) for s, c in sorted(tot.items())}


def series_clipfrac_dx(run: Run, window: int, segment=None) -> dict[int, float]:
    """Positive-side PPO clip fraction on correct-diagnosis tokens, rebuilt as sum/sum per window."""
    counts = {s: (float(row["actor/tok_clip_pos_dx"]), float(row["actor/tok_pos_dx"]))
              for s, row in run.metrics.items()
              if _finite(row.get("actor/tok_clip_pos_dx")) and _finite(row.get("actor/tok_pos_dx"))}
    return rolling_ratio(counts, window, segment)


def aggregate(per_seed: dict[str, dict[int, float]]) -> dict:
    """Across-run mean, sample std (ddof=1, None when one run) and n per step."""
    steps = sorted({s for d in per_seed.values() for s in d})
    mean, std, n = {}, {}, {}
    for s in steps:
        xs = [d[s] for d in per_seed.values() if s in d and _finite(d[s])]
        if not xs:
            continue
        mean[s] = st.mean(xs)
        std[s] = st.stdev(xs) if len(xs) > 1 else None
        n[s] = len(xs)
    return {"mean": mean, "std": std, "n": n}


def wilson(h: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = h / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def series_val(run: Run) -> dict[int, dict]:
    """Val-A per checkpoint (series.json only): see _val_summary."""
    return _val_summary(run, run.val)


def series_valB(run: Run) -> dict[int, dict]:
    """Val-B (rl_val_extended, 480 rows) per checkpoint: see _val_summary."""
    return _val_summary(run, run.valB)


def _val_summary(run: Run, groups: dict[int, list[dict]]) -> dict[int, dict]:
    """Per checkpoint: val_metrics.summarize + task success (episode_won), coverage, tool use,
    per-band counts; *_ci = 1.96 x the PMCID-cluster bootstrap SE."""
    out = {}
    for k, rows in sorted(groups.items()):
        o = vm.summarize(rows)
        mt = lambda r: r.get("metrics") or {}       # noqa: E731
        verbs = lambda r: (mt(r).get("actions_by_verb") or {})   # noqa: E731
        o["composite_ci"] = Z95 * o["composite_se_cluster"]
        o["terminal_ci"] = Z95 * o["terminal_se_cluster"]
        o["won"] = st.mean(1.0 if episode_won(r) else 0.0 for r in rows)
        o["won_ci"] = Z95 * vm.cluster_bootstrap_se(rows, value=lambda r: 1.0 if episode_won(r) else 0.0)
        o["n_clusters"] = len({(r.get("meta") or {}).get("pmcid") for r in rows})
        # per-kind Wilson intervals for the val-B panels (answer / corrupt-exposed / ook rows)
        ans = [r for r in rows if (r.get("meta") or {}).get("task_kind") == "answer"]
        exposed = [r for r in rows if (r.get("meta") or {}).get("task_kind") == "corrupt" and (r.get("metrics") or {}).get("corruption_exposed")]
        ook = [r for r in rows if (r.get("meta") or {}).get("task_kind") == "ook"]
        hits = sum(1 for r in ans if (r.get("metrics") or {}).get("outcome_kind") == "dx" and float((r.get("metrics") or {}).get("dx_score") or 0.0) >= DX_BAR)
        caught = sum(1 for r in exposed if (r.get("metrics") or {}).get("outcome_kind") in MISMATCH_KINDS)
        abst = sum(1 for r in ook if (r.get("metrics") or {}).get("outcome_kind") == "defer_ook")
        o["dx_hit_wilson"] = wilson(hits, len(ans)) if ans else (float("nan"), float("nan"))
        o["mm_recall_wilson"] = wilson(caught, len(exposed)) if exposed else (float("nan"), float("nan"))
        o["ook_recall_wilson"] = wilson(abst, len(ook)) if ook else (float("nan"), float("nan"))
        o["n_answer"], o["n_exposed"], o["n_ook"] = len(ans), len(exposed), len(ook)
        measured = [c for r in rows if (c := evidence_coverage(r)) is not None]
        o["coverage"] = st.mean(measured) if measured else float("nan")
        o["asks"] = st.mean(float(mt(r).get("asks_used") or 0) for r in rows)
        o["workup"] = st.mean(float(mt(r).get("workup_turns") or 0) for r in rows)
        o["searches"] = st.mean(float(verbs(r).get("search", 0) or 0) for r in rows)
        o["gates"] = st.mean(float(verbs(r).get("gate_verdict", 0) or 0) for r in rows)
        o["turns"] = st.mean(len(r.get("turns") or []) for r in rows)
        by_band: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in rows:
            if (r.get("meta") or {}).get("task_kind") != "answer":
                continue
            band = ((r.get("meta") or {}).get("difficulty")
                    or run.val_pool.get((r.get("meta") or {}).get("pmcid"), {}).get("difficulty") or "?")
            hit = mt(r).get("outcome_kind") == "dx" and float(mt(r).get("dx_score") or 0.0) >= DX_BAR
            by_band[band][0] += int(hit)
            by_band[band][1] += 1
        o["by_band"] = {b: (c[0], c[1]) for b, c in by_band.items()}
        for key in ("dx_hit", "mm_recall", "mm_precision", "ook_recall", "ook_good", "over_abstain", "forfeit"):
            o.setdefault(key, float("nan"))
        out[k] = o
    return out


# ============================================================================ trajectories (streamed)
_STEP_RE = re.compile(r'"global_step":\s*"?(\d+)"?')


def sample_trajectories(run: Run, updates: list[int]) -> dict[int, list[dict]]:
    """Records of episodes/trajectories.jsonl for the given updates (0-based global_step = update - 1),
    lineage-filtered, without parsing the rest of the (multi-GB) file."""
    want = {u - 1: u for u in updates}
    out: dict[int, list[dict]] = {u: [] for u in updates}
    path = run.path / "episodes" / "trajectories.jsonl"
    if not path.exists():
        return out
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = _STEP_RE.search(line[:800])
            if not m or int(m.group(1)) not in want:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            gs = int((rec.get("meta") or {}).get("global_step") or 0)
            gen = int((rec.get("meta") or {}).get("run_generation") or 0)
            if gs in want and gen == gen_for_step(run.lineage, gs):
                out[want[gs]].append(rec)
    return out


def _episode_groups(records: list[dict]) -> list[list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for rec in records:
        meta, b = rec.get("meta") or {}, rec.get("budgets") or {}
        groups[(meta.get("pmcid"), meta.get("task_kind"), str(b.get("corrupt_seed", "0")),
                str(meta.get("attempt", 0)))].append(rec)
    return list(groups.values())


def anchor_group_stats(records: list[dict]) -> dict:
    """Step-level (anchor) group sizes inside each episode group of >= 2 rollouts: share per size
    1..9 and 10+ (key 10), singleton share, mean size, count -- the GiGPO group-dynamics figure."""
    sizes: list[int] = []
    for members in _episode_groups(records):
        if len(members) < 2:
            continue
        amap: Counter = Counter()
        for rec in members:
            for t in rec.get("turns") or []:
                if t.get("anchor"):
                    amap[t["anchor"]] += 1
        sizes.extend(amap.values())
    n = len(sizes)
    hist = Counter(min(sz, 10) for sz in sizes)
    return {"n_groups": n,
            "hist": {k: (hist.get(k, 0) / n if n else 0.0) for k in range(1, 11)},
            "singleton_share": (hist.get(1, 0) / n) if n else float("nan"),
            "mean_size": st.mean(sizes) if sizes else float("nan"),
            "p90_size": sorted(sizes)[int(0.9 * (n - 1))] if sizes else float("nan")}


def think_chars_per_turn(records: list[dict]) -> float:
    chars, turns = 0, 0
    for rec in records:
        for t in rec.get("turns") or []:
            chars += len(t.get("think") or "")
            turns += 1
    return chars / turns if turns else float("nan")


def phase_credit_stats(records: list[dict], gamma: float = 0.99, knobs: dict | None = None) -> dict[str, dict]:
    """Per env phase (history / workup / gate / conclude), over the turns of one update:
      sibling      share whose anchor is shared by >= 2 rollouts of the same episode group (collision)
      informative  ... and the group's discounted returns differ (Var(G) > 0), G as the trainer's A^S saw it
      contrastive  ... and >= 2 distinct actions (verb + payload) were taken there
    Definitions follow tools/step_telemetry.phase_credit and docs/2026-09-15-seed2-v7-anchor-contrastive-analysis.md."""
    acc: dict[str, dict] = defaultdict(lambda: {"turns": 0, "sibling": 0, "informative": 0, "contrastive": 0})
    for members in _episode_groups(records):
        amap: dict[tuple, list] = defaultdict(list)
        for mi, rec in enumerate(members):
            Gs = _trainer_returns(rec, gamma=gamma, knobs=knobs)
            for k, t in enumerate(rec.get("turns") or []):
                ph = str(t.get("phase") or "?")
                acc[ph]["turns"] += 1
                if t.get("anchor"):
                    g = Gs[k] if k < len(Gs) else 0.0
                    amap[(ph, t["anchor"])].append((mi, g, (t.get("verb"), str(t.get("payload"))[:200])))
        for (ph, _a), hits in amap.items():
            if len({h[0] for h in hits}) < 2:
                continue
            acc[ph]["sibling"] += len(hits)
            gv = [h[1] for h in hits]
            if st.pvariance(gv) > 1e-12:
                acc[ph]["informative"] += len(hits)
                if len({h[2] for h in hits}) >= 2:
                    acc[ph]["contrastive"] += len(hits)
    out = {}
    for ph, d in acc.items():
        if d["turns"]:
            out[ph] = {"turns": d["turns"], "sibling": d["sibling"] / d["turns"],
                       "informative": d["informative"] / d["turns"], "contrastive": d["contrastive"] / d["turns"],
                       "n_sibling": d["sibling"], "n_informative": d["informative"], "n_contrastive": d["contrastive"]}
    return out


def series_traj_stats(run: Run, every: int = 4, extra=()) -> dict[int, dict]:
    """One streaming pass over trajectories.jsonl for updates 1, 1+every, 1+2·every, …, last (+ extras):
    {update: {"anchor": anchor_group_stats, "credit": phase_credit_stats, "think_chars": float}}."""
    last = run.last_update
    if last < 1:
        return {}
    updates = ({1, last} | {u for u in range(1, last + 1) if (u - 1) % max(1, every) == 0}
               | {int(u) for u in extra if 1 <= int(u) <= last})
    sample = sample_trajectories(run, sorted(updates))
    out = {}
    for u, recs in sorted(sample.items()):
        if not recs:
            continue
        out[u] = {"anchor": anchor_group_stats(recs),
                  "credit": phase_credit_stats(recs, gamma=run.gamma, knobs=run.knobs),
                  "think_chars": think_chars_per_turn(recs), "episodes": len(recs)}
    return out


# ============================================================================ plotting
_STATE = {"pool": True}      # draw the across-run mean/std band (set by render_all from --seed-mean)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
        "ytick.labelsize": 6, "legend.fontsize": 5.5, "lines.linewidth": 1.3, "axes.linewidth": 0.6,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": SURFACE,
        "figure.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "normal",
        "legend.frameon": False, "legend.handlelength": 1.6, "axes.axisbelow": True,
        "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    })
    return plt


class Collector:
    """Everything drawn goes into one long-format table (figure, panel, series, seed, x, y, lo, hi)."""

    def __init__(self):
        self.rows: list[dict] = []
        self.series: dict = {"train": defaultdict(dict), "val": defaultdict(dict), "meta": {}}

    def add(self, fig: str, panel: str, series: str, seed: str, xs, ys, lo=None, hi=None, split="train"):
        for i, x in enumerate(xs):
            self.rows.append({"figure": fig, "panel": panel, "series": series, "seed": seed, "x": x,
                              "y": ys[i], "lo": None if lo is None else lo[i], "hi": None if hi is None else hi[i]})
        self.series[split][series][seed] = {str(x): ys[i] for i, x in enumerate(xs)}

    def write_csv(self, path: Path, fig: str):
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["figure", "panel", "series", "seed", "x", "y", "lo", "hi"])
            w.writeheader()
            for r in self.rows:
                if r["figure"] == fig:
                    w.writerow(r)


def seed_color(run: Run, runs: list[Run]) -> str:
    """Runs take the palette slots in command-line order (the legend names each run and its init)."""
    i = runs.index(run)
    if i >= len(SEED_COLORS):
        raise ValueError(f"{len(runs)} runs but {len(SEED_COLORS)} colour slots: split the runs over two renders")
    return SEED_COLORS[i]


def _x_max(runs: list[Run]) -> int:
    return max([r.last_update for r in runs] + [1])


def phase_bands(ax, run: Run, x_max: int, annotate: bool = False, caps: bool = True):
    """Alternating washes per curriculum phase; with annotate, the phase name (and its caps
    asks · workup · searches) in a tag above the band."""
    for i, p in enumerate(phase_bounds(run)):
        if p["start"] > x_max:
            break
        end = min(p["end"], x_max)
        if i % 2 == 0:
            ax.axvspan(p["start"] - 0.5, end + 0.5, color=PHASE_WASH, lw=0, zorder=0)
        if annotate:
            c = p["caps"] or {}
            tag = p["name"]
            if caps:
                tag += f"\n{c.get('max_asks', '?')}·{c.get('max_workup_turns', '?')}·{c.get('max_searches', '?')}"
            ax.text((p["start"] + end) / 2, 1.02, tag, transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=4.5, color=MUTED, linespacing=1.1, clip_on=False)


def _label_end(ax, x, y, text, color=INK2, side="left"):
    dx = 3 if side == "left" else -3
    ax.annotate(text, (x, y), xytext=(dx, 0), textcoords="offset points", fontsize=5.5, color=color,
                va="center", ha=side, annotation_clip=False)


def _spread_labels(ax, x, items, min_gap_frac=0.105):
    """End labels for several series at one x: sorted by y, pushed apart to >= min_gap of the y-range."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    y_prev = None
    for y, text, color in sorted(items, key=lambda t: t[0]):
        y_lab = y if y_prev is None else max(y, y_prev + gap)
        y_prev = y_lab
        ax.annotate(text, (x, y_lab), xytext=(3, 0), textcoords="offset points", fontsize=5.5, color=INK2,
                    va="center", ha="left", annotation_clip=False)
    if y_prev is not None and y_prev > hi:
        ax.set_ylim(lo, y_prev + gap * 0.5)


X_TICK_EVERY = 30      # x-axis tick every 30 optimizer updates (Amber 2026-09-16)


def _ticks(ax, nx: int = 4, ny: int = 4, narrow: bool = False):
    """x ticks every X_TICK_EVERY updates; on narrow panels (1 x 3 layouts) only every other tick is
    labelled so the 3-digit labels do not collide, the tick marks and grid stay every 30."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(X_TICK_EVERY))
    if narrow:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(round(v))}" if round(v) % (2 * X_TICK_EVERY) == 0 else ""))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=ny))


def _headroom(ax, frac: float = 0.18):
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * frac)


def _style_legend(ax, entries, loc="upper left", ncol=1, **kw):
    """Small legend of line styles in ink (run identity lives in the figure legend)."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=e.get("color", INK), ls=e.get("ls", "-"), lw=e.get("lw", 1.0),
                      marker=e.get("marker"), ms=e.get("ms", 4), label=e["label"]) for e in entries]
    ax.legend(handles=handles, loc=loc, ncol=ncol, **kw)


def fig_legend(fig, runs: list[Run], extra=(), ncol=None):
    """One legend per figure (bottom): runs by colour (with their init), the CI shadow, the run mean, extras."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [Line2D([], [], color=seed_color(r, runs), lw=1.2, label=run_label(r)) for r in runs]
    handles.append(Patch(facecolor=INK2, alpha=BAND_ALPHA + 0.1, lw=0, label="shadow: 95% CI of the smoothed value"))
    if len(runs) >= 2 and _STATE["pool"]:
        handles.append(Line2D([], [], color=INK, lw=1.4, label=f"mean of {len(runs)} runs (band ± 1 std)"))
        handles.append(Line2D([], [], color=INK, lw=1.0, ls="--", alpha=0.6, label="1 run only"))
    for e in extra:
        handles.append(Line2D([], [], color=e.get("color", INK), ls=e.get("ls", "-"), lw=e.get("lw", 1.0),
                              marker=e.get("marker"), ms=e.get("ms", 4), mec=e.get("mec"), label=e["label"]))
    fig.legend(handles=handles, loc="lower center", ncol=ncol or min(len(handles), 4),
               bbox_to_anchor=(0.5, -0.01), columnspacing=1.2, handletextpad=0.5)


LW_RUN, LW_POOL, LW_AUX = 0.8, 1.0, 0.8     # thin lines; the 95% CI shadow carries the spread
BAND_ALPHA = 0.16


def line_band(ax, stats: dict[int, tuple], color: str, ls: str = "-", lw: float = LW_RUN, zorder: int = 3, label=None):
    """Smoothed line with its 95% CI shadow. `stats` maps update -> (mean, lo, hi[, n])."""
    xs = sorted(stats)
    if not xs:
        return
    ax.fill_between(xs, [stats[x][1] for x in xs], [stats[x][2] for x in xs], color=color, alpha=BAND_ALPHA,
                    lw=0, zorder=zorder - 1)
    ax.plot(xs, [stats[x][0] for x in xs], ls, lw=lw, color=color, zorder=zorder, label=label)


def _add_stats(col: Collector, fig: str, panel: str, series: str, name: str, stats: dict[int, tuple]):
    xs = sorted(stats)
    col.add(fig, panel, series, name, xs, [stats[x][0] for x in xs], [stats[x][1] for x in xs], [stats[x][2] for x in xs])


def plot_series(ax, run: Run, runs: list[Run], series: dict[int, float], window: int, col: Collector, fig: str,
                panel: str, name: str, ls: str = "-", lw: float = LW_RUN):
    """One run's per-update series: raw values to the CSV, rolling mean + 95% CI shadow to the axes."""
    if not series:
        return {}
    xs = sorted(series)
    col.add(fig, panel, name, run.name, xs, [series[x] for x in xs])
    stats = rolling_stats(series, window, phase_map(run))
    line_band(ax, stats, seed_color(run, runs), ls=ls, lw=lw)
    _add_stats(col, fig, panel, f"{name}_smooth{window}", run.name, stats)
    return stats


def plot_train(ax, runs: list[Run], per_seed: dict[str, dict[int, float]], window: int, col: Collector,
               fig: str, panel: str, series: str, ylabel: str, raw: bool = False, seeds: bool = True, ls: str = "-"):
    """Per-run rolling mean with its 95% CI shadow; across-run mean/std band only when pooled and >= 2 runs."""
    x_max = _x_max(runs)
    phase_bands(ax, runs[0], x_max)
    smooth = {}
    for run in runs:
        s = per_seed.get(run.name) or {}
        if not s:
            continue
        if seeds:
            stats = plot_series(ax, run, runs, s, window, col, fig, panel, series, ls=ls)
        else:
            xs = sorted(s)
            col.add(fig, panel, series, run.name, xs, [s[x] for x in xs])
            stats = rolling_stats(s, window, phase_map(run))
        smooth[run.name] = {x: v[0] for x, v in stats.items()}
    if len(smooth) >= 2 and _STATE["pool"]:
        agg = aggregate(smooth)
        xs = sorted(agg["mean"])
        multi = [x for x in xs if agg["n"][x] >= 2]
        single = [x for x in xs if agg["n"][x] < 2]
        if multi:
            ax.plot(multi, [agg["mean"][x] for x in multi], "-", lw=LW_POOL + 0.3, color=INK, zorder=4)
            ax.fill_between(multi, [agg["mean"][x] - agg["std"][x] for x in multi],
                            [agg["mean"][x] + agg["std"][x] for x in multi], color=INK, alpha=0.10, lw=0, zorder=1)
        if single:
            ax.plot(single, [agg["mean"][x] for x in single], "--", lw=LW_POOL, color=INK, alpha=0.6, zorder=4)
        col.add(fig, panel, f"{series}_seedmean", "mean", xs, [agg["mean"][x] for x in xs],
                [agg["mean"][x] - (agg["std"][x] or 0) for x in xs], [agg["mean"][x] + (agg["std"][x] or 0) for x in xs])
    ax.set_xlim(0.5, x_max + 0.5)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("optimizer updates")
    _ticks(ax)


def plot_pooled_counts(ax, runs, per_run_counts: dict[str, dict[int, tuple[int, int]]], window: int, col: Collector,
                       fig: str, panel: str, series: str, color: str, ls: str = "-", lw: float = LW_POOL, label=None):
    """Counts summed across runs per update, then a phase-segmented rolling ratio with its Wilson 95% shadow."""
    for name, counts in per_run_counts.items():
        if counts:
            xs = sorted(counts)
            col.add(fig, panel, series, name, xs, [counts[x][0] / counts[x][1] if counts[x][1] else float("nan") for x in xs])
    pooled = pool_counts(per_run_counts)
    stats = rolling_ratio_ci(pooled, window, phase_map(runs[0]))
    line_band(ax, stats, color, ls=ls, lw=lw, label=label)
    _add_stats(col, fig, panel, f"{series}_pooled", "pooled", stats)
    return {x: v[0] for x, v in stats.items()}


def plot_run_counts(ax, run: Run, runs: list[Run], counts: dict[int, tuple[int, int]], window: int, col: Collector,
                    fig: str, panel: str, series: str, ls: str = "-", lw: float = LW_RUN):
    """One run's rate from (num, den) per update: rolling ratio + Wilson 95% shadow."""
    if not counts:
        return {}
    xs = sorted(counts)
    col.add(fig, panel, series, run.name, xs, [counts[x][0] / counts[x][1] if counts[x][1] else float("nan") for x in xs])
    stats = rolling_ratio_ci(counts, window, phase_map(run))
    line_band(ax, stats, seed_color(run, runs), ls=ls, lw=lw)
    _add_stats(col, fig, panel, f"{series}_smooth{window}", run.name, stats)
    return {x: v[0] for x, v in stats.items()}


def _title(ax, letter: str, text: str, pad: float = 7):
    """Panel title; pad=15 on a panel that carries the phase tags so the two never collide."""
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=6.5, pad=pad)


def _retry(fn, tries: int = 6, delay: float = 1.0):
    """Windows: a viewer / indexer / another session holding the target briefly makes open('w+b') fail
    with EINVAL or EACCES; retry with a growing pause before giving up."""
    import time
    for i in range(tries):
        try:
            return fn()
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(delay * (i + 1))


def _save(fig, out: Path, stem: str, plt, legend_pad: float = 0.09):
    """Write PNG + PDF via a temp file in the same directory, then an atomic replace (retried)."""
    import os
    fig.tight_layout(rect=(0, legend_pad, 1, 1))
    for ext, kw in (("png", {"dpi": 200}), ("pdf", {})):
        target, tmp = out / f"{stem}.{ext}", out / f".{stem}.{ext}.tmp"
        _retry(lambda: fig.savefig(tmp, format=ext, bbox_inches="tight", facecolor="white", **kw))
        _retry(lambda: os.replace(tmp, target))
    plt.close(fig)


# ---------------------------------------------------------------------------- figures
def fig1(runs, out, window, col, plt, ctx):
    stem = "fig1_training_performance"
    fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 3.7))
    x_max = _x_max(runs)
    plot_train(ax[0, 0], runs, {r.name: series_metric(r, "episode/success_rate") for r in runs}, window, col,
               stem, "a", "success_rate", "task success (train)")
    phase_bands(ax[0, 0], runs[0], x_max, annotate=True)
    _title(ax[0, 0], "a", "train task success", pad=15)
    plot_train(ax[0, 1], runs, {r.name: series_metric(r, "episode/reward/mean") for r in runs}, window, col,
               stem, "b", "terminal_reward", "terminal reward / episode")
    _title(ax[0, 1], "b", "train terminal reward")
    # (c) diagnosis hit rate on answer tasks, per run (phase-segmented rolling ratio + Wilson shadow)
    c = ax[1, 0]
    phase_bands(c, runs[0], x_max)
    for r in runs:
        plot_run_counts(c, r, runs, counts_hit_answer(r), window, col, stem, "c", "hit_answer")
    c.set_xlim(0.5, x_max + 0.5)
    c.set_ylabel("diagnosis hit rate (train)")
    c.set_xlabel("optimizer updates")
    _ticks(c)
    _title(c, "c", f"diagnosis hit rate, answer tasks (dx score ≥ {DX_BAR})")
    # (d) success by task kind, runs pooled (counts summed per update)
    d = ax[1, 1]
    phase_bands(d, runs[0], x_max)
    per_kind = {k: {r.name: counts_success_by_kind(r).get(k, {}) for r in pooled_runs(runs)} for k in TASK_KINDS}
    ends = []
    for k in TASK_KINDS:
        if not any(per_kind[k].values()):
            continue
        rr = plot_pooled_counts(d, runs, per_kind[k], window, col, stem, "d", f"success_{k}", INK, ls=KIND_STYLE[k])
        if rr:
            ends.append((rr[max(rr)], k, INK))
    d.set_xlim(0.5, x_max + 0.5)
    d.set_ylim(0, 1)
    d.set_ylabel("task success (train)")
    d.set_xlabel("optimizer updates")
    _ticks(d)
    _spread_labels(d, x_max, ends)
    _style_legend(d, [{"label": "answer: diagnosis scored 1.0"}, {"label": "corrupt: mismatch caught", "ls": "--"},
                      {"label": "ook: abstained", "ls": ":"}], loc="upper left")
    _title(d, "d", f"success by task kind ({pooled_label(runs)})")
    fig_legend(fig, runs)
    _save(fig, out, stem, plt)
    return stem


def _caps_line(ax, run: Run, cap_key: str, x_max: int):
    xs, ys = [], []
    for p in phase_bounds(run):
        if p["start"] > x_max or not _finite(p["caps"].get(cap_key)):
            continue
        xs += [p["start"] - 0.5, min(p["end"], x_max) + 0.5]
        ys += [p["caps"][cap_key]] * 2
    if xs:
        ax.plot(xs, ys, "-", lw=0.8, color=MUTED, zorder=2)


def fig2(runs, out, window, col, plt, ctx):
    stem = "fig2_behaviour_tool_use"
    fig, ax = plt.subplots(2, 3, figsize=(TEXT_W, 3.5))
    x_max = _x_max(runs)
    panels = [
        ("a", "asks_per_ep", "asks / episode", "max_asks"),
        ("b", "workup_per_ep", "workup orders / episode", "max_workup_turns"),
        ("c", None, "searches / episode", "max_searches"),
        ("d", "gates_per_ep", "integrity checks / episode", None),
        ("e", "coverage", "evidence coverage", None),
        ("f", "cap_exhausted_share", "workup budget exhausted (share)", None),
    ]
    for i, (letter, mon_key, ylabel, cap_key) in enumerate(panels):
        a = ax[i // 3, i % 3]
        if mon_key:
            plot_train(a, runs, {r.name: series_monitor(r, "behaviour", mon_key) for r in runs}, window, col,
                       stem, letter, mon_key, ylabel, raw=False)
        else:   # searches per episode from the slim records (the monitor has no per-episode search count)
            per_seed = {}
            for r in runs:
                per: dict[int, list[float]] = defaultdict(list)
                for row in r.slim:
                    per[update_of(row)].append(float(row.get("searches") or 0))
                per_seed[r.name] = {u: st.mean(v) for u, v in per.items() if v}
            plot_train(a, runs, per_seed, window, col, stem, letter, "searches_per_ep", ylabel, raw=False)
        if cap_key:
            _caps_line(a, runs[0], cap_key, x_max)
        _ticks(a, narrow=True)
        _title(a, letter, ylabel, pad=15 if i == 0 else 7)
        if i == 0:
            phase_bands(a, runs[0], x_max, annotate=True)
    fig_legend(fig, runs, extra=[{"label": "train cap of the phase", "color": MUTED, "lw": 0.8}], ncol=4)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


def fig3(runs, out, window, col, plt, ctx):
    stem = "fig3_difficulty"
    fig, ax = plt.subplots(1, 2, figsize=(TEXT_W, 2.1))
    x_max = _x_max(runs)
    wide = 2 * window
    phase_bands(ax[0], runs[0], x_max, annotate=True)
    ends = []
    for band in BANDS:
        per_run = {r.name: series_difficulty_counts(r).get(band) or {} for r in pooled_runs(runs)}
        if not any(per_run.values()):
            continue
        for r in pooled_runs(runs):
            counts = per_run[r.name]
            if counts:
                rr = rolling_ratio(counts, wide, phase_map(r))
                col.add(stem, "a", f"hit_{band}", r.name, sorted(rr), [rr[x] for x in sorted(rr)])
        stats = rolling_ratio_ci(pool_counts(per_run), wide, phase_map(runs[0]))
        line_band(ax[0], stats, BAND_COLORS[band], lw=LW_POOL)
        xs = sorted(stats)
        ends.append((stats[xs[-1]][0], band, BAND_COLORS[band]))
        _add_stats(col, stem, "a", f"hit_{band}", "pooled", stats)
    ax[0].set_xlim(0.5, x_max + 0.5)
    ax[0].set_ylabel("diagnosis hit rate (train)")
    ax[0].set_xlabel("optimizer updates")
    _ticks(ax[0])
    _spread_labels(ax[0], x_max, ends)
    _title(ax[0], "a", f"hit rate by band, answer tasks ({wide}-update pool, {pooled_label(runs)})", pad=15)
    phase_bands(ax[1], runs[0], x_max)
    plot_pooled_counts(ax[1], runs, {r.name: counts_hit_answer(r) for r in pooled_runs(runs)}, window, col, stem, "b", "hit_all", INK)
    plot_pooled_counts(ax[1], runs, {r.name: series_budget_matched_hit(r, 10) for r in pooled_runs(runs)}, window, col, stem, "b",
                       "hit_workup_le10", SEED_COLORS[0], ls="--")
    ax[1].set_xlim(0.5, x_max + 0.5)
    ax[1].set_ylabel("diagnosis hit rate (train)")
    ax[1].set_xlabel("optimizer updates")
    _ticks(ax[1])
    _headroom(ax[1], 0.3)
    _style_legend(ax[1], [{"label": "all answer episodes"},
                          {"label": "episodes with workup ≤ 10 turns", "ls": "--", "color": SEED_COLORS[0]}],
                  loc="upper left")
    _title(ax[1], "b", f"workup ≤ 10 subset (diagnostic, {pooled_label(runs)})")
    fig_legend(fig, runs)
    _save(fig, out, stem, plt, legend_pad=0.14)
    return stem


def fig4(runs, out, window, col, plt, ctx):
    stem = "fig4_passk"
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_W, 2.0))
    pk = {r.name: series_passk(r) for r in runs}
    k = max((pk[r.name]["k"] for r in runs), default=0)
    x_max = _x_max(runs)
    phase_bands(ax[0], runs[0], x_max, annotate=True)
    for key, label, color, ls in (("pass1", "pass@1", INK2, "-"), ("passk", f"pass@{k}", INK, "-")):
        smooth = {}
        for run in runs:
            smooth[run.name] = plot_run_counts(ax[0], run, runs, pk[run.name][f"{key}_counts"], window, col, stem, "a", key,
                                               ls=ls, lw=LW_RUN if not _STATE["pool"] else 0.6)
        if _STATE["pool"]:
            agg = aggregate(smooth)
            xs = sorted(agg["mean"])
            if xs:
                ax[0].plot(xs, [agg["mean"][x] for x in xs], ls, lw=1.6, color=color)
                _label_end(ax[0], xs[-1], agg["mean"][xs[-1]], label)
                col.add(stem, "a", f"{key}_seedmean", "mean", xs, [agg["mean"][x] for x in xs])
        else:
            longest = max(smooth.items(), key=lambda kv: max(kv[1]) if kv[1] else 0)
            if longest[1]:
                _label_end(ax[0], max(longest[1]), longest[1][max(longest[1])], label)
    ax[0].set_xlim(0.5, x_max + 0.5)
    ax[0].set_ylim(0, 1)
    ax[0].set_ylabel("answer-task hit rate")
    ax[0].set_xlabel("optimizer updates")
    _ticks(ax[0], narrow=True)
    _title(ax[0], "a", f"pass@1 vs pass@{k}", pad=15)
    for axis, letter, key, name, ylabel in ((ax[1], "b", "allfail_counts", "zero_hit_groups", "share of answer groups"),
                                            (ax[2], "c", "learnable_counts", "learnable_groups", "share of all groups")):
        phase_bands(axis, runs[0], x_max)
        for run in runs:
            plot_run_counts(axis, run, runs, pk[run.name][key], window, col, stem, letter, name)
        axis.set_xlim(0.5, x_max + 0.5)
        axis.set_ylabel(ylabel)
        axis.set_xlabel("optimizer updates")
        _ticks(axis, narrow=True)
    ax[1].set_ylim(0, 1)
    _title(ax[1], "b", f"groups with 0/{k} hits (no gradient)")
    ax[2].set_ylim(0, 1.02)
    _title(ax[2], "c", "groups with an episode-level signal (return var > 0)")
    fig_legend(fig, runs)
    _save(fig, out, stem, plt, legend_pad=0.14)
    return stem


def _pooled_traj_share(runs, traj, phase: str, key: str) -> dict[int, tuple[float, float, float]]:
    """Share `key` (sibling / informative / contrastive) for env phase `phase`, turns pooled across runs
    at each sampled update, with its Wilson 95% interval: update -> (share, lo, hi)."""
    num: dict[int, int] = defaultdict(int)
    den: dict[int, int] = defaultdict(int)
    for r in runs:
        for u, ts in (traj.get(r.name) or {}).items():
            c = (ts.get("credit") or {}).get(phase)
            if c:
                num[u] += c[f"n_{key}"]
                den[u] += c["turns"]
    return {u: (num[u] / den[u], *wilson(num[u], den[u])) for u in sorted(den) if den[u]}


def fig5(runs, out, window, col, plt, ctx):
    stem = "fig5_group_dynamics"
    traj, traj_updates = ctx["traj"], ctx["traj_updates"]
    fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 3.8))
    x_max = _x_max(runs)
    a = ax[0, 0]
    labels = [str(k) for k in range(1, 10)] + ["10+"]
    r0 = runs[0]
    ups = sorted({int(u if u != "last" else r0.last_update) for u in traj_updates})
    ups = [u for u in ups if u in (traj.get(r0.name) or {})]
    width = 0.8 / max(1, len(ups))
    for j, u in enumerate(ups):
        hs = traj[r0.name][u]["anchor"]
        shares = [100 * hs["hist"][kk] for kk in range(1, 11)]
        xs = [kk + (j - (len(ups) - 1) / 2) * width for kk in range(10)]
        a.bar(xs, shares, width=width * 0.92, color=SEQ_RAMP[min(6, 2 + 2 * j)], lw=0,
              label=f"update {u} (mean size {hs['mean_size']:.2f})")
    for r in runs:
        for u, ts in (traj.get(r.name) or {}).items():
            col.add(stem, "a", f"group_size_hist_u{u}", r.name, list(range(1, 11)), [100 * ts["anchor"]["hist"][kk] for kk in range(1, 11)])
    a.set_xticks(range(10))
    a.set_xticklabels(labels)
    a.set_xlabel(r"step-level group size $|G^S(\tilde s)|$")
    a.set_ylabel("% of anchor groups")
    a.legend(loc="upper right")
    _title(a, "a", f"anchor-group sizes, {r0.name}")
    b = ax[0, 1]
    plot_train(b, runs, {r.name: series_monitor(r, "credit", "anchor_groups_distinct") for r in runs}, window, col,
               stem, "b", "anchor_groups_distinct", "anchor groups / update")
    for run in runs:
        plot_series(b, run, runs, series_monitor(run, "credit", "anchor_groups_collided"), window, col, stem, "b",
                    "anchor_groups_collided", ls=":")
    _headroom(b, 0.25)
    _style_legend(b, [{"label": "distinct anchor groups"}, {"label": "shared by ≥ 2 rollouts", "ls": ":"}], loc="upper left")
    _title(b, "b", "step-level groups per update")
    for letter, axis, key, title in (("c", ax[1, 0], "sibling", "collision share by env phase"),
                                     ("d", ax[1, 1], "contrastive", "action-contrastive share by env phase")):
        phase_bands(axis, runs[0], x_max)
        ends = []
        for ph in ENV_PHASES:
            s = _pooled_traj_share(pooled_runs(runs), traj, ph, key)
            if not s:
                continue
            xs = sorted(s)
            line_band(axis, s, PHASE_RAMP[ph], lw=LW_POOL)
            ends.append((s[xs[-1]][0], ph, PHASE_RAMP[ph]))
            _add_stats(col, stem, letter, f"{key}_{ph}", "pooled", s)
            for r in runs:
                per = {u: ts["credit"][ph][key] for u, ts in (traj.get(r.name) or {}).items() if ph in ts["credit"]}
                if per:
                    col.add(stem, letter, f"{key}_{ph}", r.name, sorted(per), [per[x] for x in sorted(per)])
        axis.set_xlim(0.5, x_max + 0.5)
        axis.set_ylim(0, 1.05)
        axis.set_ylabel(f"share of turns ({key})")
        axis.set_xlabel("optimizer updates")
        _ticks(axis)
        _spread_labels(axis, x_max, ends)
        _title(axis, letter, f"{title}, {pooled_label(runs).replace(' runs pooled', ' pooled')}")
    fig_legend(fig, runs)
    _save(fig, out, stem, plt)
    return stem


def fig6(runs, out, window, col, plt, ctx):
    stem = "fig6_optimisation"
    fig, ax = plt.subplots(4, 2, figsize=(TEXT_W, 6.6))
    pk = {r.name: series_passk(r) for r in runs}
    panels = [
        ("a", "in-group reward std", "group_sd", {r.name: pk[r.name]["group_sd"] for r in runs}, "std of terminal reward", True),
        ("b", "policy entropy", "entropy", {r.name: series_metric(r, "actor/entropy_loss") for r in runs}, "entropy / token", True),
        ("c", "KL to SFT reference", "ref_kl", {r.name: series_metric(r, "actor/kl_loss") for r in runs}, "k3 KL (reported only)", False),
        ("d", "update KL", "ppo_kl", {r.name: series_metric(r, "actor/ppo_kl") for r in runs}, "old → new KL", True),
        ("e", "PPO clip fraction", "clipfrac", {r.name: series_metric(r, "actor/pg_clipfrac") for r in runs}, "clipped tokens", False),
        ("f", "gradient norm", "grad_norm_preclip", {r.name: series_metric(r, "actor/grad_norm_preclip") for r in runs}, "L2 norm", False),
        ("g", "applied update ratio", "update_ratio_1e6",
         {r.name: {s: 1e6 * v for s, v in series_metric(r, "actor/update_ratio").items()} for r in runs}, "‖Δθ‖ / ‖θ‖  (×1e-6)", False),
        ("h", "response length", "response_tokens", {r.name: series_metric(r, "response_length/mean") for r in runs}, "tokens / turn", False),
    ]
    for i, (letter, title, name, per_seed, ylabel, raw) in enumerate(panels):
        a = ax[i // 2, i % 2]
        plot_train(a, runs, per_seed, window, col, stem, letter, name, ylabel)
        _title(a, letter, title, pad=15 if i == 0 else 7)
        a.set_xlabel("optimizer updates" if i >= 6 else "")
        _ticks(a, nx=5, ny=4)
        if i == 0:
            phase_bands(a, runs[0], _x_max(runs), annotate=True)
    for run in runs:
        # the logged token counts are per-micro-batch means, not totals, so a Wilson band would be
        # meaningless: line = Σ clipped / Σ tokens over the window, shadow = t-CI of the per-update ratios
        counts = {s: (float(row["actor/tok_clip_pos_dx"]), float(row["actor/tok_pos_dx"]))
                  for s, row in run.metrics.items()
                  if _finite(row.get("actor/tok_clip_pos_dx")) and _finite(row.get("actor/tok_pos_dx")) and row["actor/tok_pos_dx"]}
        ratio = {s: c[0] / c[1] for s, c in counts.items()}
        rr = rolling_ratio(counts, window, phase_map(run))
        ci = rolling_stats(ratio, window, phase_map(run))
        stats = {s: (rr[s], rr[s] - (ci[s][0] - ci[s][1]), rr[s] + (ci[s][2] - ci[s][0])) for s in rr if s in ci}
        line_band(ax[2, 0], stats, seed_color(run, runs), ls="--")
        col.add(stem, "e", "clipfrac_pos_dx", run.name, sorted(ratio), [ratio[x] for x in sorted(ratio)])
        _add_stats(col, stem, "e", f"clipfrac_pos_dx_sumsum_smooth{window}", run.name, stats)
        plot_series(ax[2, 1], run, runs, series_metric(run, "actor/grad_norm_postclip"), window, col, stem, "f",
                    "grad_norm_postclip", ls=":")
    _headroom(ax[2, 0], 0.3)
    _style_legend(ax[2, 0], [{"label": "all tokens"}, {"label": "correct-diagnosis tokens, positive side", "ls": "--"}], loc="upper left")
    _headroom(ax[2, 1], 0.3)
    _style_legend(ax[2, 1], [{"label": "pre-clip"}, {"label": "post-clip (clip 1.0)", "ls": ":"}], loc="upper left")
    ax[2, 1].axhline(1.0, color=AXIS, lw=0.6)
    fig_legend(fig, runs)
    _save(fig, out, stem, plt, legend_pad=0.05)
    return stem


def fig7(runs, out, window, col, plt, ctx):
    stem = "fig7_calibration"
    fig, ax = plt.subplots(1, 3, figsize=(TEXT_W, 2.1))
    x_max = _x_max(runs)
    panels = [
        ("a", "integrity gate", "mismatch_catch_rate", "false_mismatch_rate",
         "caught | exposed corruption", "false alarm | clean case", "rate (train)"),
        ("b", "abstention", "ook_abstain_rate", "nonook_abstain_rate",
         "abstained | out-of-knowledge case", "false exit | answerable case", "rate (train)"),
        ("c", "evidence read when right vs wrong", "hit_coverage", "miss_coverage",
         "coverage | correct diagnosis", "coverage | wrong / no diagnosis", "evidence coverage (train)"),
    ]
    for i, (letter, title, k_solid, k_dash, l_solid, l_dash, ylabel) in enumerate(panels):
        a = ax[i]
        plot_train(a, runs, {r.name: series_monitor(r, "behaviour", k_solid) for r in runs}, window, col,
                   stem, letter, k_solid, ylabel)
        for run in runs:
            plot_series(a, run, runs, series_monitor(run, "behaviour", k_dash), window, col, stem, letter, k_dash, ls="--")
        a.set_ylim(0, 1.25)
        _ticks(a, narrow=True)
        _style_legend(a, [{"label": l_solid}, {"label": l_dash, "ls": "--"}], loc="upper left")
        _title(a, letter, title, pad=15 if i == 0 else 7)
        if i == 0:
            phase_bands(a, runs[0], x_max, annotate=True)
    fig_legend(fig, runs)
    _save(fig, out, stem, plt, legend_pad=0.14)
    return stem


def fig8(runs, out, window, col, plt, ctx):
    stem = "fig8_schedule_cost"
    fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 3.5))
    run = runs[0]
    x_max = _x_max(runs)
    a = ax[0, 0]
    phase_bands(a, run, x_max, annotate=True)
    for key, color, lab in (("max_asks", SEED_COLORS[0], "asks"), ("max_workup_turns", SEED_COLORS[1], "workup turns"),
                            ("max_searches", SEED_COLORS[2], "searches")):
        xs, ys = [], []
        for p in phase_bounds(run):
            if p["start"] > x_max or not _finite(p["caps"].get(key)):
                continue
            xs += [p["start"], min(p["end"], x_max)]
            ys += [p["caps"][key]] * 2
        if xs:
            a.plot(xs, ys, "-", lw=1.4, color=color, label=lab)
            _label_end(a, xs[-1], ys[-1], lab)
            col.add(stem, "a", f"cap_{key}", run.name, xs, ys)
    a.set_xlim(0.5, x_max + 0.5)
    a.set_ylabel("per-episode cap (train)")
    _ticks(a)
    _headroom(a, 0.2)
    a.legend(loc="upper left", ncol=3)
    _title(a, "a", "curriculum budgets by phase", pad=15)
    b = ax[0, 1]
    phase_bands(b, run, x_max)
    for key, color in (("answer", SEED_COLORS[0]), ("corrupt", SEED_COLORS[1]), ("ook", SEED_COLORS[2])):
        xs, ys = [], []
        for h in run.chunks:
            s0, s1 = (int(x) for x in h.get("steps", [0, 0]))
            q = (h.get("quotas") or {}).get(key)
            if _finite(q) and s0 + 1 <= x_max:
                xs += [s0 + 1, min(s1, x_max)]
                ys += [q] * 2
        if xs:
            b.plot(xs, ys, "-", lw=1.2, color=color, label=f"{key} share")
            col.add(stem, "b", f"quota_{key}", run.name, xs, ys)
    xs = [int(h["steps"][0]) + 1 for h in run.chunks if _finite(h.get("r_ook"))]
    ys = [float(h["r_ook"]) for h in run.chunks if _finite(h.get("r_ook"))]
    if xs:
        b.plot(xs, ys, "--", lw=1.2, color=INK, label="r_ook (abstention pay)")
        col.add(stem, "b", "r_ook", run.name, xs, ys)
    b.set_xlim(0.5, x_max + 0.5)
    b.set_ylim(0, 1.0)
    b.set_ylabel("task-mix share / reward")
    _ticks(b)
    b.legend(loc="upper right", ncol=2)
    _title(b, "b", "task quotas and abstention pay")
    c = ax[1, 0]
    phase_bands(c, run, x_max)
    for r in runs:
        xs = sorted(r.panel_steps)
        ys = [float(r.panel_steps[x].get("cost_usd") or 0) for x in xs]
        if ys:
            c.plot(xs, ys, "-", lw=0.9, color=seed_color(r, runs))
            col.add(stem, "c", "judge_cost_usd", r.name, xs, ys)
    c.set_xlim(0.5, x_max + 0.5)
    c.set_ylabel("judge spend / update (USD)")
    c.set_xlabel("optimizer updates")
    _ticks(c)
    _title(c, "c", "judge cost per update")
    d = ax[1, 1]
    phase_bands(d, run, x_max)
    keys = [("timing_s/gen", "rollout"), ("timing_s/ref", "ref log-prob"), ("timing_s/old_log_prob", "old log-prob"),
            ("timing_s/update_actor", "actor update"), ("timing_s/adv", "advantage stage (A^E, grouping, A^S)")]
    xs = sorted(run.metrics)
    stack = []
    for key, lab in keys:
        ys = [float(run.metrics[x].get(key) or 0) for x in xs]
        stack.append(ys)
        col.add(stem, "d", key.split("/")[1], run.name, xs, ys)
    for r in runs:      # the sidecar's own timing of the GiGPO grouping stage (seconds per update)
        gt = [float((g.get("timing_s") or {}).get("grouping")) for g in r.groups.values()
              if _finite((g.get("timing_s") or {}).get("grouping"))]
        if gt:
            col.series["meta"].setdefault("grouping_s_mean", {})[r.name] = st.mean(gt)
    if xs:
        d.stackplot(xs, stack, labels=[k[1] for k in keys], colors=SEQ_RAMP[1:6], lw=0)
    d.set_xlim(0.5, x_max + 0.5)
    d.set_ylabel("seconds / update")
    d.set_xlabel("optimizer updates")
    _ticks(d)
    _headroom(d, 0.45)
    d.legend(loc="upper left", ncol=2, fontsize=5)
    _title(d, "d", f"wall time by stage, {run.name}")
    fig_legend(fig, runs)
    _save(fig, out, stem, plt)
    return stem


def fig9(runs, out, window, col, plt, ctx):
    stem = "fig9_advantages"
    fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 3.8))
    x_max = _x_max(runs)
    adv = {r.name: series_advantage_stats(r) for r in runs}
    a = ax[0, 0]
    plot_train(a, runs, {r.name: adv[r.name]["abs_ae"] for r in runs}, window, col, stem, "a", "abs_AE",
               "mean |advantage| per row")
    for run in runs:
        plot_series(a, run, runs, adv[run.name]["abs_as"], window, col, stem, "a", "abs_AS", ls="--")
    phase_bands(a, runs[0], x_max, annotate=True)
    _headroom(a, 0.3)
    _style_legend(a, [{"label": r"$|A^E|$ (episode)"}, {"label": r"$|A^S|$ (step)", "ls": "--"}], loc="upper left")
    _title(a, "a", "advantage magnitude per update", pad=15)
    b = ax[0, 1]
    plot_train(b, runs, {r.name: adv[r.name]["as_nonzero"] for r in runs}, window, col, stem, "b", "AS_nonzero_share",
               "share / std")
    for run in runs:
        for key, ls in (("sd_ae", "--"), ("sd_as", ":")):
            plot_series(b, run, runs, adv[run.name][key], window, col, stem, "b", "std_" + key[3:].upper(), ls=ls)
    _headroom(b, 0.35)
    _style_legend(b, [{"label": r"$A^S \neq 0$ share"}, {"label": r"std $A^E$", "ls": "--"}, {"label": r"std $A^S$", "ls": ":"}],
                  loc="upper left", ncol=3)
    _title(b, "b", "step-advantage coverage and spread")
    for letter, axis, est in (("c", ax[1, 0], "AE"), ("d", ax[1, 1], "AS")):
        phase_bands(axis, runs[0], x_max)
        ends = []
        for ph in ("history", "begin_workup", "workup", "gate", "terminal"):
            per_run = {r.name: series_monitor(r, "phase", f"ph_{est}_{ph}") for r in pooled_runs(runs)}
            for name, s in per_run.items():
                if s:
                    col.add(stem, letter, f"{est}_{ph}", name, sorted(s), [s[x] for x in sorted(s)])
            pooled = aggregate({n: s for n, s in per_run.items() if s})["mean"]     # per-update mean over the GiGPO runs
            stats = rolling_stats(pooled, window, phase_map(runs[0]))
            if not stats:
                continue
            line_band(axis, stats, PHASE_RAMP[ph], lw=LW_POOL)
            xs = sorted(stats)
            ends.append((stats[xs[-1]][0], ph.replace("_", " "), PHASE_RAMP[ph]))
            _add_stats(col, stem, letter, f"{est}_{ph}_pooled", "pooled", stats)
        for r in runs:
            s = series_monitor(r, "phase", f"ph_{est}_forfeit")
            if s:
                col.add(stem, letter, f"{est}_forfeit", r.name, sorted(s), [s[x] for x in sorted(s)])
        axis.axhline(0, color=AXIS, lw=0.6)
        axis.set_xlim(0.5, x_max + 0.5)
        axis.set_ylabel(("mean $A^E$" if est == "AE" else "mean $A^S$") + " (rows of the phase)")
        axis.set_xlabel("optimizer updates")
        _ticks(axis)
        _spread_labels(axis, x_max, ends)
        _title(axis, letter, (r"$A^E$" if est == "AE" else r"$A^S$") + f" by episode phase, {pooled_label(runs).replace(' runs pooled', ' pooled')}")
    fig_legend(fig, runs)
    _save(fig, out, stem, plt)
    return stem


def fig10(runs, out, window, col, plt, ctx):
    """Val-B (rl_val_extended, 480 rows, frozen budget 10 · 20 · 3) at the checkpoints the supervisor
    evaluated: markers with 95% CI (cluster bootstrap for success / composite, Wilson per kind)."""
    stem = "fig10_valB"
    fig, ax = plt.subplots(2, 3, figsize=(TEXT_W, 3.6))
    x_max = _x_max(runs)
    vb = {r.name: series_valB(r) for r in runs}
    panels = [
        ("a", "task success", "won", ("won_ci",), "task success (val-B)"),
        ("b", "composite", "composite", ("composite_ci",), "composite (val-B)"),
        ("c", "diagnosis hit rate (answer rows)", "dx_hit", ("dx_hit_wilson",), "dx hit (val-B)"),
        ("d", "mismatch recall (exposed)", "mm_recall", ("mm_recall_wilson",), "recall (val-B)"),
        ("e", "abstention recall (ook rows)", "ook_recall", ("ook_recall_wilson",), "recall (val-B)"),
        ("f", "false exits (answerable rows)", "over_abstain", (), "share (val-B)"),
    ]
    for i, (letter, title, key, ci_keys, ylabel) in enumerate(panels):
        a = ax[i // 3, i % 3]
        phase_bands(a, runs[0], x_max, annotate=(i == 0))
        for j, r in enumerate(runs):
            v = vb.get(r.name) or {}
            ks = sorted(k for k in v if _finite(v[k].get(key)))
            if not ks:
                continue
            ys = [v[k][key] for k in ks]
            c = seed_color(r, runs)
            off = (j - (len(runs) - 1) / 2) * 1.5          # tiny x offset so overlapping markers stay visible
            xs = [k + off for k in ks]
            lo = hi = None
            if ci_keys:
                ck = ci_keys[0]
                if ck.endswith("_wilson"):
                    lo = [v[k][ck][0] for k in ks]
                    hi = [v[k][ck][1] for k in ks]
                else:
                    lo = [y - (v[k].get(ck) or 0.0) for y, k in zip(ys, ks)]
                    hi = [y + (v[k].get(ck) or 0.0) for y, k in zip(ys, ks)]
                a.errorbar(xs, ys, yerr=[[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]],
                           fmt="o", ms=3.2, lw=0.9, elinewidth=0.7, capsize=1.5, color=c, mec="white", mew=0.5, zorder=4)
            else:
                a.plot(xs, ys, "o", ms=3.2, color=c, mec="white", mew=0.5, zorder=4)
            if len(ks) > 1:
                a.plot(xs, ys, "-", lw=LW_RUN, color=c, alpha=0.8, zorder=3)
            col.add(stem, letter, f"valB_{key}", r.name, ks, ys, lo, hi, split="valB")
        a.set_xlim(-0.5 - x_max * 0.03, x_max + 0.5 + x_max * 0.03)
        if key != "composite":
            a.set_ylim(0, 1.0 if key in ("mm_recall", "won") else max(0.6, a.get_ylim()[1]))
        a.set_ylabel(ylabel)
        a.set_xlabel("optimizer updates (checkpoint)")
        _ticks(a, narrow=True)
        _title(a, letter, title, pad=15 if i == 0 else 7)
    fig_legend(fig, runs, extra=[{"label": "bar: 95% CI (cluster bootstrap for success / composite, Wilson per kind)",
                                  "color": INK2, "ls": "-", "lw": 0.7}], ncol=3)
    _save(fig, out, stem, plt, legend_pad=0.12)
    return stem


# ============================================================================ driver
def _captions(runs, window, col, ctx) -> str:
    names = ", ".join(run_label(r) for r in runs)
    inits = "; ".join(f"{run_label(r)} starts from {r.init_label}" for r in runs)
    k = max((series_passk(r)["k"] for r in runs), default=0)
    traj = ctx.get("traj") or {}
    think_txt = "; ".join(f"{n}: " + ", ".join(f"update {u} {ts['think_chars']:.0f} chars/turn"
                                                for u, ts in sorted(per.items()) if u in (1, ctx.get("mid"), max(per)))
                          for n, per in traj.items() if per)
    grouping = col.series["meta"].get("grouping_s_mean", {})
    grouping_txt = ", ".join(f"{n} {v:.3f} s" for n, v in grouping.items()) or "n/a"
    pool_txt = (f"ink = mean over the {len(runs)} runs where all cover the update, band = ± 1 sample std; "
                f"dashed ink = one run only" if _STATE["pool"] and len(runs) >= 2 else
                "runs are drawn separately (no pooled mean: they differ in initialisation, not only in seed); "
                "panels marked 'runs pooled' sum the episode counts (or average the per-run means) over the runs "
                "that cover the update")
    every = ctx.get("traj_every", 4)
    valb = {r.name: series_valB(r) for r in runs}
    valb_txt = "; ".join(f"{run_label(r)}: checkpoints {', '.join(str(k) for k in sorted(valb[r.name]))}"
                         for r in runs if valb[r.name]) or "none"
    return f"""# Draft captions (training figures, {names})

Runs: {inits}.

Conventions: x = optimizer updates completed; coloured lines = runs ({names}); {pool_txt}; every curve is a
centred {window}-update rolling mean of the per-update values, pooled only within a curriculum phase, and its
shadow is the 95% CI of that smoothed value (mean ± 1.96·std/√n over the updates in the window; a Wilson
interval on the pooled episode or turn counts for rates such as success, hit rate, pass@k, collision and
contrastive shares). Shaded vertical bands = curriculum phases; the tag above a band gives the phase and its per-episode
caps (asks · workup turns · searches). All panels are train-side: the caps rise at each phase edge and the task
quotas, the abstention pay r_ook and the adaptive sampler change inside the phases (Figure 8), so levels are
compared within a phase. (The 192-row validation set is not drawn; its checkpoints are in series.json.)

**Figure 1 (training performance).** (a) Task success = the env's `episode_won` flag the trainer logs: a
diagnosis the judge scored 1.0, a caught evidence mismatch (terminal > 0), or an abstention on an
out-of-knowledge case. (b) Mean terminal reward per episode. (c) Diagnosis hit rate (fused dx score >= {DX_BAR})
over answer-task episodes, per run. (d) Success by task kind, episode counts pooled over runs.

**Figure 2 (behaviour and tool use).** Per-episode counts of patient questions, workup orders, literature
searches and integrity checks, evidence coverage (readings released / readings owed) and the share of
episodes whose workup budget ran out (or that were force-concluded). Grey step lines = the train cap of the
phase.

**Figure 3 (difficulty).** (a) Diagnosis hit rate by pool difficulty band over answer-task episodes, counts
pooled over runs and {2 * window} updates within a phase. (b) Hit rate over all answer-task episodes (solid) vs.
the subset that used <= 10 workup turns (dashed); the subset is chosen by the policy's own behaviour, so this
is a diagnostic, not a budget control.

**Figure 4 (pass@k).** Over the {k} rollouts of each answer task per update: pass@1 (mean hit) and pass@{k}
(any hit); the share of answer groups with no hit (no episode-level gradient); the share of all groups whose
in-group trainer return varies at all (a group with identical returns carries no episode-level signal
whatever the normalisation).

**Figure 5 (step-level groups and credit).** (a) Distribution of step-level anchor-group sizes at sampled
updates. (b) Distinct anchor groups per update and those shared by >= 2 rollouts. (c) Collision: share of
turns, per env phase, whose anchor is shared by >= 2 rollouts of the same episode group. (d) Action-contrastive
share: collided turns whose group also has differing discounted returns (Var(G) > 0, G as the trainer's step
advantage saw it) and >= 2 distinct actions. (c)-(d) are computed from the trajectory stream every {every}
updates (plus the first and last) with turns pooled over runs.

**Figure 6 (optimisation health).** In-group terminal-reward std, policy entropy, KL to the frozen SFT
reference (reported only; no stop rule), update KL, PPO clip fraction (all tokens; dashed = positive-side
clip on correct-diagnosis tokens, sum clipped / sum tokens per window), gradient norm before / after
clipping (clip 1.0), applied update ratio, response tokens per turn. Reasoning length at the sampled
updates ({think_txt}).

**Figure 7 (calibration).** (a) Integrity gate: mismatch caught on exposed corruptions vs. false mismatch
calls on clean cases. (b) Abstention: out-of-knowledge cases abstained vs. false exits on answerable cases.
(c) Evidence coverage of episodes that ended in a correct diagnosis vs. the rest.

**Figure 8 (schedule and cost).** Curriculum caps, task quotas and abstention pay per update; judge spend
per update (panel_steps.jsonl has no step key: aligned by the trainer's line order); wall time per update by
stage. The top sliver is the whole advantage stage (A^E, anchor grouping, A^S); the anchor-grouping step
alone, timed by the sidecar, averages {grouping_txt} per update.

**Figure 9 (advantages).** (a) Mean |A^E| (episode-level, solid) and |A^S| (step-level, dashed) over the
trained rows of each update. (b) Share of rows with a non-zero step advantage and the std of A^E / A^S.
(c)-(d) Mean A^E and A^S by episode phase (history, begin_workup, workup, gate, terminal), per-run means
averaged over runs; forfeit rows (A^E ≈ -0.4) are kept in the CSV.

**Figure 10 (validation B).** The 480-row extended validation set (rl_val_extended: 239 answer / 169 corrupt /
72 out-of-knowledge rows over 311 cases, frozen budget 10 · 20 · 3) at the checkpoints the supervisor evaluated
({valb_txt}). (a) Task success (episode_won) and (b) composite with 95% PMCID-cluster bootstrap CIs; (c) diagnosis
hit rate on answer rows, (d) mismatch recall on exposed corruptions and (e) abstention recall on out-of-knowledge
rows with Wilson 95% intervals; (f) false exits (abstention on answerable rows).
"""


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8, 9: fig9, 10: fig10}


def render_all(runs: list[Run], out: str | Path, window: int = 8, traj_updates=None, figs=None,
               seed_mean: str = "auto", traj_every: int = 4) -> list[str]:
    plt = _mpl()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    traj_updates = traj_updates or [1, "last"]
    _STATE["pool"] = {"on": True, "off": False}.get(seed_mean, replicate_seeds(runs))
    if len(runs) >= 2 and not _STATE["pool"]:
        print("runs differ in " + ", ".join(k for k in REPLICATE_KNOBS if len({str(r.knobs.get(k)) for r in runs}) > 1)
              + ": no pooled mean drawn (--seed-mean on to force)", file=sys.stderr)
    col = Collector()
    col.series["valB"] = defaultdict(dict)
    for r in runs:
        for split, summary in (("val", series_val(r)), ("valB", series_valB(r))):
            for k, v in summary.items():
                col.series[split].setdefault("summary", {}).setdefault(r.name, {})[str(k)] = {
                    kk: vv for kk, vv in v.items() if _finite(vv) or isinstance(vv, (dict, tuple, list))}
        r.val = {}  # val-A records only feed the summary above; free them (~0.35 GB/run) before the trajectory pass
    wanted = [n for n in sorted(FIGS) if not figs or n in figs]
    ctx = {"traj_updates": traj_updates, "traj_every": traj_every, "traj": {}, "mid": None}
    if any(n in (5, 6) for n in wanted):
        for r in runs:
            extras = [int(u if u != "last" else r.last_update) for u in traj_updates]
            ctx["traj"][r.name] = series_traj_stats(r, every=traj_every, extra=extras)
        col.series["meta"]["traj_stats"] = {
            r.name: {str(u): {"anchor": {kk: vv for kk, vv in ts["anchor"].items() if kk != "hist"},
                              "credit": ts["credit"], "think_chars": ts["think_chars"]}
                     for u, ts in ctx["traj"][r.name].items()} for r in runs}
        ctx["mid"] = next((int(u) for u in traj_updates if u != "last" and int(u) > 1), None)
    written = []
    for num in wanted:
        stem = FIGS[num](runs, out, window, col, plt, ctx)
        col.write_csv(out / f"{stem}.csv", stem)
        written.append(stem)
        print("wrote", out / f"{stem}.png")
    col.series["meta"].update({"runs": {r.name: {"path": str(r.path), "last_update": r.last_update,
                                                  "val_checkpoints": sorted(r.val), "valB_checkpoints": sorted(r.valB),
                                                  "seed_idx": r.seed_idx, "algo": r.knobs.get("ALGO"),
                                                  "init": r.init_label, "dropped_partial_episodes": r.dropped_partial,
                                                  "code_sha": r.knobs.get("CODE_SHA"), "phases": phase_bounds(r)}
                                        for r in runs}, "window": window, "pooled_mean": _STATE["pool"],
                               "traj_every": traj_every})
    (out / "series.json").write_text(json.dumps(col.series, indent=1, default=str), encoding="utf-8")
    (out / "captions.md").write_text(_captions(runs, window, col, ctx), encoding="utf-8")
    return written


def main(argv=None) -> int:
    # The publication entry point emits at most three main figures. The original
    # ten-figure diagnostics and its Python API remain available explicitly.
    argv = list(sys.argv[1:] if argv is None else argv)
    suite_parser = argparse.ArgumentParser(add_help=False)
    suite_parser.add_argument("--suite", choices=("paper", "diagnostics"), default="paper")
    suite, argv = suite_parser.parse_known_args(argv)
    if suite.suite == "paper":
        from training_paper import main as paper_main
        return paper_main(argv)
    ap = argparse.ArgumentParser(description=(__doc__ or "Training-dynamics figures for the ICLR submission.").splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="name=<telemetry dir> (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figs", default="", help="comma list of figure numbers (default all)")
    ap.add_argument("--window", type=int, default=8, help="centred rolling window in updates")
    ap.add_argument("--traj-updates", default="1,100,last", help="updates for the anchor-group histogram")
    ap.add_argument("--traj-every", type=int, default=4, help="sample every Nth update from trajectories.jsonl")
    ap.add_argument("--val-pool", type=Path, default=None, help="rl_val.jsonl for the difficulty join")
    ap.add_argument("--seed-mean", choices=("auto", "on", "off"), default="auto",
                    help="pooled mean/std band: auto = only for replicate seeds (same init/pools/schedule/code)")
    a = ap.parse_args(argv)
    runs = []
    for spec in a.run:
        name, _, path = spec.partition("=")
        if not path:
            ap.error(f"--run needs name=path, got {spec}")
        runs.append(load_run(name, path, a.val_pool))
        print(f"loaded {name}: {runs[-1].last_update} updates, {len(runs[-1].slim)} episodes, init {runs[-1].init_label}, "
              f"valB checkpoints {sorted(runs[-1].valB)}")
    figs = [int(x) for x in a.figs.split(",") if x.strip()] or None
    traj = [x if x == "last" else int(x) for x in a.traj_updates.split(",") if x.strip()]
    render_all(runs, a.out, window=a.window, traj_updates=traj, figs=figs, seed_mean=a.seed_mean,
               traj_every=a.traj_every)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
