"""Compact, dependency-free loaders for the TrustMed training paper figures.

Trainer/monitor keys are completed optimizer-update numbers (1 based). Validation
A keys retain recorded checkpoint numbers (including checkpoint zero). Validation
B uses directory checkpoint numbers, because VAL_ONLY records themselves say zero.
No trajectory text, launch credentials, or per-token vectors are retained.
"""
from __future__ import annotations

import json
import copy
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

DX_BAR = 0.85
MISMATCH_KINDS = ("defer_mismatch", "defer_mismatch_claimed")
SAFE_KNOBS = (
    "ALGO", "SEED_IDX", "SFT_CKPT", "POOL", "VAL_POOL", "VAL_POOL_B",
    "SCHEDULE", "CODE_SHA", "GAMMA", "GROUP_N", "BATCH_TASKS", "TOTAL_STEPS",
    "LR", "KL_COEF", "ENTROPY_COEFF", "STEP_ADV_W", "GIGPO_MODE",
    "GIGPO_STD_FLOOR", "FILTER_GROUPS", "VAL_ROWS", "VAL_TASKS",
    "TEST_FREQ", "RUN_GENERATION", "RESUME_FROM", "RESUME_MODE",
    "FORMAT_FAILURE", "WAVED_DX", "DX_ADV_SCALE", "RULE_VIOLATION",
)
META_KEYS = ("pmcid", "task_kind", "global_step", "run_generation", "difficulty", "attempt", "rollout_idx")
ENUM_METRICS = {"outcome_kind", "outcome", "corrupt_channel", "reward_contract", "dx_scorer", "dx_source"}
VALB_RE = re.compile(r"^global_step_(\d+)_g(\d+)$")


@dataclass
class PaperRun:
    name: str
    algo: str
    seed: int
    paths: list[Path] = field(default_factory=list)
    knobs: dict = field(default_factory=dict)
    metrics: dict[int, dict] = field(default_factory=dict)
    monitor: dict[int, dict] = field(default_factory=dict)
    groups: dict[int, dict] = field(default_factory=dict)
    phases: list[dict] = field(default_factory=list)
    val: dict[int, list[dict]] = field(default_factory=dict)
    valB: dict[int, list[dict]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    source_segments: list[dict] = field(default_factory=list)
    breaks: list[int] = field(default_factory=list)

    @property
    def last_update(self) -> int:
        return max(self.metrics, default=0)


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _warn(warnings: list[str], message: str) -> None:
    if message not in warnings:
        warnings.append(message)


def _json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        value = json.load(stream)
    return value if isinstance(value, dict) else {}


def _rows(path: Path, warnings: list[str]) -> Iterator[dict]:
    if not path.is_file():
        return
    malformed = 0
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                malformed += 1
                continue
            if isinstance(value, dict):
                yield value
            else:
                malformed += 1
    if malformed:
        _warn(warnings, f"{path.name}: ignored {malformed} malformed/non-object JSONL records")


def _numeric_tree(value):
    """Retain nested numeric/boolean scalar summaries, never vectors or free text."""
    if isinstance(value, dict):
        return {k: clean for k, v in value.items() if (clean := _numeric_tree(v)) is not None}
    if isinstance(value, (bool, int, float)):
        return value
    return None


def _compact_validation(row: dict, checkpoint: int | None = None, generation: int | None = None) -> dict:
    source_meta = row.get("meta") or {}
    meta = {k: source_meta[k] for k in META_KEYS if k in source_meta}
    if checkpoint is not None:
        meta["global_step"] = checkpoint
    if generation is not None:
        meta["run_generation"] = generation
    source_metrics = row.get("metrics") or {}
    metrics = _numeric_tree(source_metrics) or {}
    metrics.update({k: source_metrics[k] for k in ENUM_METRICS if isinstance(source_metrics.get(k), str)})
    return {"meta": meta, "metrics": metrics, "n_turns": len(row.get("turns") or []),
            "corruption": bool(row.get("corruption"))}


def _group_summary(row: dict) -> dict:
    out = {k: v for k, v in row.items() if finite(v) or isinstance(v, bool)}
    out["timing_s"] = _numeric_tree(row.get("timing_s") or {})
    out["batch"] = _numeric_tree(row.get("batch") or {})
    out["step_groups"] = _numeric_tree(row.get("step_groups") or {})
    out["nonpadding_credit"] = _nonpadding_credit(row)
    out["nonpadding_advantages"] = _nonpadding_advantages(row, out["nonpadding_credit"])
    groups = row.get("groups") or {}
    for source, short in (("ae", "ae"), ("as", "as")):
        values = [float(x) for g in groups.values() if isinstance(g, dict)
                  for x in (g.get(source) or []) if finite(x)]
        if values:
            out[f"abs_{short}"] = statistics.fmean(abs(x) for x in values)
            out[f"sd_{short}"] = statistics.pstdev(values)
            out[f"n_{short}"] = len(values)
            if short == "as":
                out["as_nonzero"] = sum(abs(x) > 1e-9 for x in values) / len(values)
    return out


def _nonpadding_credit(row: dict) -> dict:
    """Recover the monitor's intended denominator from P13's recorded pad IDs.

    P13 appends #pad<row> to BOTH the group and trajectory ID of a padding
    duplicate. Validate every row before using this mask. The rounded `as`
    vectors, not batch.as_nonzero_rows, are also what live_monitor consumes.
    """
    n = row.get("n_rows")
    groups = row.get("groups")
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0 or not isinstance(groups, dict):
        return {}
    seen, nonzero, pads = set(), 0, 0
    for uid, group in groups.items():
        if not isinstance(group, dict):
            return {}
        values, trajectories, indices = (group.get(k) for k in ("as", "traj", "row"))
        if not all(isinstance(v, list) for v in (values, trajectories, indices)):
            return {}
        if not len(values) == len(trajectories) == len(indices):
            return {}
        group_pad = re.search(r"#pad(\d+)$", str(uid))
        for value, trajectory, index in zip(values, trajectories, indices):
            if (not finite(value) or not isinstance(index, int) or isinstance(index, bool)
                    or index < 0 or index >= n or index in seen):
                return {}
            seen.add(index)
            trajectory_pad = re.search(r"#pad(\d+)$", str(trajectory))
            if group_pad or trajectory_pad:
                if not (group_pad and trajectory_pad
                        and int(group_pad[1]) == int(trajectory_pad[1]) == index):
                    return {}
                pads += 1
            else:
                nonzero += abs(value) > 1e-9
    if len(seen) != n or pads == n:
        return {}
    return {"total_rows": n, "pad_rows": pads, "nonpadding_rows": n - pads,
            "nonzero_rows": nonzero, "AS_nonzero_share": nonzero / (n - pads)}


def _nonpadding_advantages(row: dict, credit: dict) -> dict:
    """Summarize recorded AE/AS on identical, verified non-padding rows.

    The credit validator has already checked all row indices and matched pad
    identities. Missing or malformed AE vectors invalidate this paired summary.
    Signed means accompany magnitudes so the plotted statistic is auditable.
    """
    if not credit:
        return {}
    values = {"ae": [], "as": []}
    for uid, group in row["groups"].items():
        ae = group.get("ae")
        if not isinstance(ae, list) or len(ae) != len(group["row"]) or not all(finite(v) for v in ae):
            return {}
        if re.search(r"#pad\d+$", str(uid)):
            continue
        values["ae"].extend(ae)
        values["as"].extend(group["as"])
    if any(len(v) != credit["nonpadding_rows"] for v in values.values()):
        return {}
    result = {"rows": credit["nonpadding_rows"], "padding_rows_removed": credit["pad_rows"]}
    for component, array in values.items():
        result[f"mean_{component}"] = statistics.fmean(array)
        result[f"mean_abs_{component}"] = statistics.fmean(abs(v) for v in array)
    return result


def _recover_segment(metrics: dict, monitor: dict, groups: dict, path: Path,
                     metrics_path: Path, warnings: list[str]) -> None:
    """Use equivalent older fields and complete group records; retain provenance."""
    alias_steps, credit_steps, corrected_steps = [], [], []
    for step, record in metrics.items():
        # verl logs clip_grad_norm_'s return value, i.e. the PRE-clipping norm.
        # The mean post-clipping norm cannot be inferred from this mean.
        if not finite(record.get("actor/grad_norm_preclip")) and finite(record.get("actor/grad_norm")):
            record["actor/grad_norm_preclip"] = record["actor/grad_norm"]
            record.setdefault("field_sources", {})["actor/grad_norm_preclip"] = {
                "file": str(metrics_path), "field": "actor/grad_norm"}
            alias_steps.append(step)
    for step, group in groups.items():
        if step > max(metrics, default=0):
            continue
        observed = monitor.get(step, {}).get("credit") or {}
        replacements = {}
        sg = group.get("step_groups") or {}
        for destination, source in (("anchor_groups_distinct", "distinct"),
                                    ("anchor_groups_collided", "collided")):
            if not finite(observed.get(destination)) and finite(sg.get(source)):
                replacements[destination] = (sg[source], f"step_groups.{source}")
        credit = group.get("nonpadding_credit") or {}
        # At least one verified #pad ID establishes the P13 schema. With zero
        # such IDs, require independent monitor confirmation that padding is zero.
        verified_mask = credit and (credit["pad_rows"] > 0 or
            (observed.get("pad_dup_rows") == 0 and observed.get("ledger_rows") == credit["total_rows"]))
        if verified_mask:
            replacements["AS_nonzero_share"] = (credit["AS_nonzero_share"],
                "groups.*.as excluding verified #pad<row> group/trajectory IDs")
        if not replacements:
            continue
        record = monitor.setdefault(step, {"step": step})
        destination = record.setdefault("credit", {})
        for key, (value, source) in replacements.items():
            if key in destination and destination[key] != value:
                record.setdefault("original_credit", {})[key] = destination[key]
                corrected_steps.append(step)
            destination[key] = value
            record.setdefault("field_sources", {})[f"credit.{key}"] = {
                "file": str(path / "gigpo_groups.jsonl"), "field": source}
        if verified_mask:
            record["group_credit_counts"] = credit
        credit_steps.append(step)
    if alias_steps:
        _warn(warnings, f"{path}: pre-clipping gradient recovered from actor/grad_norm at {len(alias_steps)} updates")
    if credit_steps:
        _warn(warnings, f"{path}: credit read from aligned group records at {len(credit_steps)} updates; field_sources records provenance")
    if corrected_steps:
        _warn(warnings, f"{path}: incomplete monitor padding masks corrected at updates {sorted(set(corrected_steps))}; original_credit retains logged values")


def _latest_branch(rows: Iterable[tuple[int, dict]]) -> dict[int, dict]:
    """Last append wins; a rollback invalidates the previously logged future tail."""
    out: dict[int, dict] = {}
    previous = -1
    for step, row in rows:
        if step < previous:
            out = {s: r for s, r in out.items() if s < step}
        out[step] = row
        previous = step
    return out


def _scalars(path: Path, warnings: list[str]) -> tuple[list[int], dict[int, dict]]:
    sequence = []
    records = []
    for row in _rows(path, warnings):
        try:
            step = int(row["step"])
        except (KeyError, ValueError, TypeError):
            _warn(warnings, f"{path.name}: omitted records without a valid step")
            continue
        sequence.append(step)
        records.append((step, _numeric_tree(row) or {}))
    return sequence, _latest_branch(records)


def _aligned_groups(path: Path, templates: list[list[int]], warnings: list[str]) -> dict[int, dict]:
    summaries = [_group_summary(row) for row in _rows(path, warnings)]
    if not summaries:
        return {}
    candidates = [seq for seq in templates if len(seq) == len(summaries)]
    if not candidates or any(seq != candidates[0] for seq in candidates[1:]):
        _warn(warnings, f"{path.parent.name}/{path.name}: omitted {len(summaries)} rows; no unambiguous positional step alignment")
        return {}
    return _latest_branch(zip(candidates[0], summaries))


def _merge_segment(target: dict[int, dict], incoming: dict[int, dict], from_step: int | None = None) -> None:
    if not incoming and from_step is None:
        return
    first = min(incoming) if from_step is None else from_step
    for step in list(target):
        if step >= first:
            del target[step]
    target.update(incoming)


def _segment_order(path: Path) -> tuple[int, str]:
    return (0, path.name) if path.name == "telemetry" else (1, path.name)


def _load_lineage(paths: list[Path], warnings: list[str]) -> list[dict]:
    entries = {(0, 0)}
    for path in paths:
        file = path / "lineage.json"
        if not file.is_file():
            continue
        try:
            for entry in _json(file).get("lineage", []):
                entries.add((int(entry["from_step"]), int(entry["generation"])))
        except (ValueError, TypeError, KeyError, json.JSONDecodeError):
            _warn(warnings, f"{path.name}/lineage.json: invalid lineage; check continuation ownership")
    return [{"from_step": start, "generation": generation} for start, generation in sorted(entries)]


def _generation_at(lineage: list[dict], global_step: int) -> int:
    # A later-generation rollback replaces the earlier branch from its restart onward.
    return max((e["generation"] for e in lineage if e["from_step"] <= global_step), default=0)


def _load_validation_a(paths: list[Path], last: int, warnings: list[str], lineage: list[dict]) -> dict[int, list[dict]]:
    chosen: dict[int, tuple[int, int, list[dict]]] = {}
    for segment_index, path in enumerate(paths):
        local: dict[tuple[int, int], list[dict]] = {}
        for row in _rows(path / "episodes" / "trajectories_val.jsonl", warnings):
            meta = row.get("meta") or {}
            try:
                step, generation = int(meta.get("global_step", -1)), int(meta.get("run_generation") or 0)
            except (ValueError, TypeError):
                continue
            if step < 0 or step > last:
                continue
            local.setdefault((step, generation), []).append(_compact_validation(row))
        for (step, generation), rows in local.items():
            if step not in chosen or (generation, segment_index) >= chosen[step][:2]:
                chosen[step] = generation, segment_index, rows
    out = {}
    for step, (generation, _, rows) in sorted(chosen.items()):
        # Checkpoint N is the model after update N (rollout global_step N-1).
        if generation < _generation_at(lineage, step - 1):
            _warn(warnings, f"Val-A checkpoint {step}: omitted stale generation {generation} superseded by lineage")
        else:
            out[step] = rows
    return out


def _load_validation_b(paths: list[Path], last: int, warnings: list[str], lineage: list[dict]) -> dict[int, list[dict]]:
    candidates: dict[int, tuple[int, int, Path]] = {}
    for segment_index, path in enumerate(paths):
        for directory in sorted((path / "valB").glob("global_step_*_g*")):
            match = VALB_RE.fullmatch(directory.name)
            if not match:
                continue
            step, generation = map(int, match.groups())
            file = directory / "episodes" / "trajectories_val.jsonl"
            if step > last or not file.is_file() or not file.stat().st_size:
                continue
            if generation < _generation_at(lineage, step - 1):
                _warn(warnings, f"Val-B checkpoint {step}: omitted stale generation {generation} superseded by lineage")
                continue
            if step not in candidates or (generation, segment_index) >= candidates[step][:2]:
                candidates[step] = generation, segment_index, file
    return {step: [_compact_validation(row, step, generation) for row in _rows(file, warnings)]
            for step, (generation, _, file) in sorted(candidates.items())}


def _phases(paths: list[Path], last: int, warnings: list[str]) -> list[dict]:
    headers: dict[int, dict] = {}
    for path in paths:
        for file in sorted((path / "curriculum").glob("chunk_*.json")):
            try:
                header = _json(file).get("header") or {}
                start, end = map(int, header["steps"])
            except (ValueError, TypeError, KeyError, json.JSONDecodeError):
                _warn(warnings, f"{file.name}: omitted invalid curriculum header")
                continue
            if start < last:
                headers[start + 1] = {"start": start + 1, "end": min(end, last),
                                      "name": str((header.get("caps") or {}).get("name") or f"P{header.get('phase', '?')}"),
                                      "caps": header.get("caps") or {}}
    result = []
    for item in sorted(headers.values(), key=lambda x: x["start"]):
        if (result and result[-1]["name"] == item["name"] and result[-1]["caps"] == item["caps"]
                and item["start"] <= result[-1]["end"] + 1):
            result[-1]["end"] = max(result[-1]["end"], item["end"])
        else:
            result.append(item)
    return result


def load_run(paths: list[Path]) -> PaperRun:
    paths = sorted(map(Path, paths), key=_segment_order)
    configs = [{k: v for k, v in _json(p / "launch_knobs.json").items() if k in SAFE_KNOBS} for p in paths]
    identities = {(str(cfg.get("ALGO") or "gigpo").lower(), int(cfg.get("SEED_IDX") or 0)) for cfg in configs}
    if len(identities) != 1:
        raise ValueError(f"Inconsistent algorithm/seed identity across segments: {[p.name for p in paths]}")
    algo, seed = identities.pop()
    if algo not in {"grpo", "gigpo"} or seed <= 0:
        raise ValueError(f"Unsupported algorithm or invalid seed: {algo}, {seed}")
    run = PaperRun(f"{'GiGPO' if algo == 'gigpo' else 'GRPO'} s{seed}", algo, seed, paths=paths)
    lineage = _load_lineage(paths, run.warnings)
    for config in configs:
        for key in ("SFT_CKPT", "POOL", "VAL_POOL", "SCHEDULE", "CODE_SHA"):
            if key in run.knobs and config.get(key) != run.knobs[key]:
                _warn(run.warnings, f"Continuation changes {key}; check comparability")
        run.knobs.update(config)
    for path in paths:
        metrics_path = path / "ckpt" / "metrics.jsonl"
        if not metrics_path.is_file():
            metrics_path = path / "metrics.jsonl"
        met_sequence, metrics = _scalars(metrics_path, run.warnings)
        mon_sequence, monitor = _scalars(path / "monitor_steps.jsonl", run.warnings)
        if not metrics:
            _warn(run.warnings, f"{path.name}: no completed trainer updates; segment omitted")
            continue
        groups = _aligned_groups(path / "gigpo_groups.jsonl", [mon_sequence, met_sequence], run.warnings)
        _recover_segment(metrics, monitor, groups, path, metrics_path, run.warnings)
        last = max(metrics)
        _merge_segment(run.metrics, metrics)
        _merge_segment(run.monitor, {s: r for s, r in monitor.items() if s <= last}, min(metrics))
        _merge_segment(run.groups, {s: r for s, r in groups.items() if s <= last}, min(metrics))
    last = run.last_update
    run.monitor = {s: r for s, r in run.monitor.items() if s <= last}
    run.groups = {s: r for s, r in run.groups.items() if s <= last}
    missing = sorted(set(range(1, last + 1)) - run.metrics.keys())
    if missing:
        _warn(run.warnings, f"Missing trainer metric updates: {missing}; recorded time is incomplete")
    run.val = _load_validation_a(paths, last, run.warnings, lineage)
    run.valB = _load_validation_b(paths, last, run.warnings, lineage)
    run.phases = _phases(paths, last, run.warnings)
    for label, groups in (("valA", run.val), ("valB", run.valB)):
        for step, rows in groups.items():
            keys = [(r["meta"].get("pmcid"), r["meta"].get("task_kind")) for r in rows]
            if len(keys) != len(set(keys)):
                _warn(run.warnings, f"{label} checkpoint {step}: repeated case-kind rows retained; verify evaluation multiplicity")
    return run


def stitch_seed1(continuation: PaperRun, prefix_path: str | Path,
                 prefix_steps: int = 32, total_steps: int = 256) -> PaperRun:
    """Original prefix followed by the earliest continuation updates, never outcome-selected.

    Training update N uses 1-based numbering. Validation checkpoint zero is
    retained, and continuation checkpoint zero supersedes a prefix evaluation
    at the join. Inputs and on-disk telemetry are never modified.
    """
    if (continuation.algo, continuation.seed) != ("gigpo", 1):
        raise ValueError("Seed 1 stitching requires a GiGPO seed 1 continuation")
    if continuation.source_segments:
        raise ValueError("Continuation already has a source mapping; refusing to stitch twice")
    if not 0 < prefix_steps < total_steps:
        raise ValueError("Require 0 < prefix_steps < total_steps")
    prefix = load_run([Path(prefix_path)])
    if (prefix.algo, prefix.seed) != ("gigpo", 1):
        raise ValueError("Prefix must be GiGPO seed 1")
    needed = set(range(1, prefix_steps + 1))
    if needed - prefix.metrics.keys():
        raise ValueError(f"Prefix is missing completed updates: {sorted(needed - prefix.metrics.keys())}")
    count = total_steps - prefix_steps
    if continuation.last_update < count:
        raise ValueError("Continuation is shorter than the requested display horizon")
    out = copy.deepcopy(continuation)
    out.paths = prefix.paths + continuation.paths
    out.breaks = [prefix_steps + 1]
    out.warnings = list(dict.fromkeys(prefix.warnings + continuation.warnings))
    for key in ("SFT_CKPT", "SCHEDULE", "CODE_SHA", "FORMAT_FAILURE", "WAVED_DX", "DX_ADV_SCALE", "RULE_VIOLATION"):
        if prefix.knobs.get(key) != continuation.knobs.get(key):
            _warn(out.warnings, f"Source join at display {prefix_steps + 1}: {key} differs or is not recorded in both segments")
    out.source_segments = [
        {"display_start": 1, "display_end": prefix_steps,
         "source_start": 1, "source_end": prefix_steps,
         "source_paths": prefix.paths, "knobs": copy.deepcopy(prefix.knobs)},
        {"display_start": prefix_steps + 1, "display_end": total_steps,
         "source_start": 1, "source_end": count,
         "source_paths": continuation.paths, "knobs": copy.deepcopy(continuation.knobs),
         "omitted_source_updates": [count + 1, continuation.last_update]
         if continuation.last_update > count else None},
    ]
    for field_name in ("metrics", "monitor", "groups"):
        merged = {}
        for source, lo, hi, offset in ((prefix, 1, prefix_steps, 0), (continuation, 1, count, prefix_steps)):
            for local_step, row in getattr(source, field_name).items():
                if lo <= local_step <= hi:
                    displayed = local_step + offset
                    record = copy.deepcopy(row)
                    record["source_step"] = local_step
                    record["step"] = displayed
                    if "training/global_step" in record:
                        record["training/global_step"] = float(displayed)
                    if "global_step" in record:
                        record["global_step"] = displayed
                    merged[displayed] = record
        setattr(out, field_name, dict(sorted(merged.items())))
    out.phases = []
    for source, limit, offset in ((prefix, prefix_steps, 0), (continuation, count, prefix_steps)):
        for phase in source.phases:
            start, end = max(1, phase["start"]), min(limit, phase["end"])
            if start <= end:
                shifted = copy.deepcopy(phase)
                shifted.update(start=start + offset, end=end + offset)
                out.phases.append(shifted)
    for field_name in ("val", "valB"):
        merged = {}
        for source, limit, offset in ((prefix, prefix_steps, 0), (continuation, count, prefix_steps)):
            for local_step, rows in getattr(source, field_name).items():
                if 0 <= local_step <= limit:
                    copied = copy.deepcopy(rows)
                    for row in copied:
                        meta = row.setdefault("meta", {})
                        meta["source_step"] = local_step
                        meta["source_paths"] = [str(p) for p in source.paths]
                        meta["global_step"] = local_step + offset
                    merged[local_step + offset] = copied
        setattr(out, field_name, dict(sorted(merged.items())))
    missing = sorted(set(range(1, total_steps + 1)) - out.metrics.keys())
    if missing:
        _warn(out.warnings, f"Missing displayed trainer updates after source mapping: {missing}")
    return out


def discover_runs(root: str | Path) -> list[PaperRun]:
    """Merge telemetry + telemetry_c* within each run directory; reject duplicate identities."""
    root = Path(root)
    is_run = any((p / "launch_knobs.json").is_file() for p in root.glob("telemetry*") if p.is_dir())
    directories = [root] if (root / "launch_knobs.json").is_file() or is_run else [p for p in root.iterdir() if p.is_dir()]
    runs = []
    for directory in sorted(directories):
        paths = [directory] if (directory / "launch_knobs.json").is_file() else [
            p for p in directory.glob("telemetry*") if p.is_dir() and (p / "launch_knobs.json").is_file()]
        if paths:
            runs.append(load_run(paths))
    keys = [(r.algo, r.seed) for r in runs]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate algorithm/seed identities across run directories; choose one canonical run per seed")
    return sorted(runs, key=lambda r: (r.algo, r.seed))


def episode_return(row: dict) -> float:
    metrics = row.get("metrics") or {}
    return float(metrics.get("terminal_reward") or 0) + float(metrics.get("step_reward_sum") or 0)


def episode_won(row: dict) -> bool:
    """Environment success definition; diagnosis success requires 1.0, unlike dx_hit (0.85)."""
    metrics = row.get("metrics") or {}
    outcome = metrics.get("outcome_kind")
    if outcome == "dx":
        score = metrics.get("dx_score")
        return float((metrics.get("outcome_reward", 0) if score is None else score) or 0) >= 1.0
    if outcome in MISMATCH_KINDS:
        return float(metrics.get("terminal_reward") or 0) > 0
    return outcome == "defer_ook" and (row.get("meta") or {}).get("task_kind") == "ook"


def validation_summary(rows: list[dict]) -> dict:
    answer = [r for r in rows if (r.get("meta") or {}).get("task_kind") == "answer"]
    exposed = [r for r in rows if (r.get("meta") or {}).get("task_kind") == "corrupt"
               and (r.get("metrics") or {}).get("corruption_exposed")]
    ook = [r for r in rows if (r.get("meta") or {}).get("task_kind") == "ook"]
    nonook = [r for r in rows if (r.get("meta") or {}).get("task_kind") in {"answer", "corrupt"}]
    mean = lambda values: statistics.fmean(values) if values else float("nan")
    hit = lambda r: (r.get("metrics") or {}).get("outcome_kind") == "dx" and float((r.get("metrics") or {}).get("dx_score") or 0) >= DX_BAR
    terminal = [float(r["metrics"]["terminal_reward"]) for r in rows
                if finite((r.get("metrics") or {}).get("terminal_reward"))]
    out = {"n": len(rows), "composite": mean([episode_return(r) for r in rows]),
           "terminal_mean": mean(terminal), "n_terminal": len(terminal),
           "dx_hit": mean([float(hit(r)) for r in answer]),
           "mm_recall": mean([float(r["metrics"].get("outcome_kind") in MISMATCH_KINDS) for r in exposed]),
           "ook_recall": mean([float(r["metrics"].get("outcome_kind") == "defer_ook") for r in ook]),
           "ook_good": mean([float(r["metrics"].get("outcome_kind") == "defer_ook" or hit(r)) for r in ook]),
           "over_abstain": mean([float(r["metrics"].get("outcome_kind") == "defer_ook") for r in nonook]),
           "won": mean([float(episode_won(r)) for r in rows]),
           "n_answer": len(answer), "n_exposed": len(exposed), "n_ook": len(ook)}
    return out


def time_series(run: PaperRun) -> dict[int, float]:
    """Cumulative *recorded* trainer timing_s/step in hours; never impute missing costs.

    The return includes observed timing records only. A warning identifies incomplete
    coverage; callers must label this axis 'Recorded training time (h)' in that case.
    """
    result, total = {}, 0.0
    for step, row in sorted(run.metrics.items()):
        duration = row.get("timing_s/step")
        if finite(duration) and duration >= 0:
            total += float(duration) / 3600
            result[step] = total
    expected = set(range(1, run.last_update + 1))
    missing = sorted(expected - result.keys())
    if missing:
        _warn(run.warnings, f"Incomplete recorded training time; missing updates {missing}; no costs were imputed")
    return result
