"""Validation rows for SpConsultValDataset -- torch-free so it can be unit-tested anywhere.

A validation pool (tools/build_rl_pool.py --tag ...) is a jsonl of task rows with their TRUE
task_kind (answer | corrupt | ook); corrupt rows carry a fixed `corrupt_seed`. Every row is
evaluated under the schedule's FROZEN eval budgets, r_ook at the ramp end, greedy decoding.

Contract (2026-08-29, plan docs/2026-08-28-gigpo-8b-rerun-v2.plan.md WI-3.2 + the full-run plan):
- the dataset holds ALL rows (no truncation to the batch size) and the row count must be a
  multiple of `val_batch_size`: the validator runs one batch of `val_batch_size` concurrent
  sessions per dataloader batch and envs.py asserts every batch is full;
- task_kind is preserved (the 08-27/28 runs forced every val row to "answer" and priced ook
  cases as answerable, E13);
- `global_step` is stamped per eval by the trainer (Patch 17 -> SpConsultValDataset.set_step) so
  trajectories_val.jsonl records are attributable to the checkpoint that produced them.
"""
from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


VAL_BATCH_MOST, VAL_BATCH_LEAST = 96, 32


def val_batch_size(n_rows: int, most: int = VAL_BATCH_MOST, least: int = VAL_BATCH_LEAST) -> int:
    """Rows per validation batch (= concurrent validation envs) for a pool of `n_rows`. Every batch
    must be full, so the size divides the pool: the largest such size of at most `most` rows (192 and
    480 rows -> 96, the size every run so far validated at; 120 -> 60; 310 -> 62). A pool of at most
    `most` rows is one batch. ValueError when no size from `least` to `most` divides it -- the caller
    trims the pool (tools/pool_no_check.py --val) or pins a size."""
    n = int(n_rows)
    if n <= 0:
        raise ValueError(f"a validation pool of {n} rows has no batch size")
    if n <= most:
        return n
    for size in range(most, least - 1, -1):
        if n % size == 0:
            return size
    raise ValueError(f"a validation pool of {n} rows has no batch size from {least} to {most} rows that divides it")


def eval_kwargs(sched: dict) -> dict:
    ev = sched["eval_budgets"]
    return {"max_asks": int(ev["max_asks"]), "max_workup_turns": int(ev["max_workup_turns"]),
            "max_searches": int(ev["max_searches"]),
            "search_enabled": bool(ev.get("max_searches", 0) > 0),
            "r_ook": float(sched["r_ook"]["end"])}


def load_val_rows(pool_path: Path, sched: dict, batch_size: int, integrity_check: bool | None = None) -> list[dict]:
    """-> rows with `task_kind`, `pmcid`, `env_kwargs` (eval budgets + corruption for corrupt rows).

    `integrity_check=False` (2026-12-07): a run without the integrity check cannot play a corrupt
    row, and it is REFUSED rather than skipped -- the checkpoint pickers count a validation step as
    complete only when its records cover every (pmcid, task_kind) of the pool FILE, so a row dropped
    here would leave every step incomplete and no checkpoint selectable."""
    rows = read_jsonl(pool_path)
    if not rows:
        raise ValueError(f"validation pool {pool_path} is empty")
    if sched.get("integrity_check") is False:
        if integrity_check is True:
            raise ValueError("The diagnostic validation curriculum requires INTEGRITY_CHECK=0")
        integrity_check = False
    if integrity_check is False:
        n_corrupt = sum(1 for r in rows if str(r.get("task_kind") or "answer") == "corrupt")
        if n_corrupt:
            raise ValueError(f"validation pool {pool_path} holds {n_corrupt} corrupt rows, which need the "
                             "integrity check; this run is without it (INTEGRITY_CHECK=0) -- point it at a "
                             "pool without corrupt rows (tools/pool_no_check.py writes one)")
    if batch_size <= 0 or len(rows) % int(batch_size) != 0:
        raise ValueError(f"validation pool {pool_path} has {len(rows)} rows, not a multiple of "
                         f"val_batch_size={batch_size} (every val batch must be full)")
    base = eval_kwargs(sched)
    out = []
    for i, r in enumerate(rows):
        kind = str(r.get("task_kind") or "answer")
        if kind not in ("answer", "corrupt", "ook"):
            raise ValueError(f"row {i} of {pool_path}: task_kind {kind!r}")
        kw = dict(base, pmcid=r["pmcid"], task_kind=kind)
        if sched.get("integrity_check") is not False:
            kw.update(corrupt_rate=1.0 if kind == "corrupt" else 0.0,
                      corrupt_seed=str(r.get("corrupt_seed") or f"val-{r['pmcid']}") if kind == "corrupt" else "0")
        out.append({"pmcid": r["pmcid"], "task_kind": kind, "env_kwargs": kw})
    return out


def assert_disjoint(val_path: Path, train_path: Path) -> None:
    v = {r["pmcid"] for r in read_jsonl(val_path)}
    t = {r["pmcid"] for r in read_jsonl(train_path)}
    if v & t:
        raise ValueError(f"validation pool {val_path} shares {len(v & t)} cases with the train pool "
                         f"{train_path}: {sorted(v & t)[:5]}")
