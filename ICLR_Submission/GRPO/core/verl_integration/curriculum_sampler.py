"""In-process dynamic curriculum for verl-agent: Sampler + plan-backed Dataset.

Design (research-verified against langfengQ/verl-agent @ master):
- `RayPPOTrainer(train_dataset=…, train_sampler=…)` are real constructor args;
  the dataloader is a torchdata StatefulDataLoader over (dataset, sampler)
  with batch = `data.train_batch_size` TASK rows; the collector then repeats
  each row `env.rollout.n` times (the GiGPO group) and per-row `env_kwargs`
  flows verbatim into `envs.reset(kwargs=…)` (search-env pattern).
- Therefore: a dataset whose row *i* IS "the i-th task-visit of the run" plus
  a sequential sampler IS the curriculum. All adaptivity lives in
  `curriculum.emit_chunk`, called lazily at chunk boundaries after ingesting
  the slim records the env package appended.

Contract (hard requirements, see PATCHES.md):
- `data.dataloader_num_workers=0` — a prefetching worker would materialize
  rows for future steps before their chunk was emitted (stale priorities).
- `trainer.total_training_steps` set explicitly (the fork recomputes
  len(dataloader)×epochs otherwise).
- On resume, DELETE `data.pt` from the checkpoint dir: the sampler is rebuilt
  deterministically by re-ingesting the records log up to the resumed step
  (curriculum state is a pure fold — asserted by tests/test_curriculum_loop),
  and StatefulDataLoader's naive fast-forward against a regenerated dataset
  would silently skip rows.

The dataset emits, per row:
    {"pmcid", "task_kind", "env_kwargs": {...}, "prompt": <dummy>,
     "data_source": "sp_consult", "global_step", "replay"}
Tokenized model inputs are NOT built here — sp_consult renders every prompt
inside the env (the collector uses env observations, search-env style); the
"prompt" field only satisfies RLHFDataset-shaped plumbing.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset, Sampler

# see schedulers.py: SP_CONSULT_HOME wins over the staging-relative shim
LH_ROOT = Path(os.environ.get("SP_CONSULT_HOME") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(LH_ROOT))

import curriculum as cur                                     # noqa: E402
# sibling helpers travel with this file (patch_fork.py copies them into the fork's
# agent_system/curriculum/); the package dir is what is on sys.path, so import from here
sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_store as ps                                      # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).open(encoding="utf-8")
            if l.strip()]


class CurriculumPlan:
    """Owns curriculum state + the materialized visit plan, grown chunk by
    chunk. `row(i)` for i in [0, total_steps*tasks_per_step); emitting chunk k
    first ingests every slim record the env package has appended since the
    last emit (pre-DAPO-filter records included — an all-same group is strong
    mastery evidence)."""

    def __init__(self, pool_path: str | Path, schedule_path: str | Path,
                 records_path: str | Path, state_dir: str | Path,
                 seed: int, total_steps: int, integrity_check: bool | None = None):
        # 2026-12-07: a run without the integrity check plans no corrupt task. The fork's
        # dataset hook builds this object from config keys it already knows, so the switch
        # comes from the launcher's environment (INTEGRITY_CHECK) unless a caller passes it.
        # Resolved FIRST: the schedule is read for that same consultation, not for the one
        # the shell names when a caller passes the other.
        self.integrity_check = (cur.integrity_check_from_env() if integrity_check is None
                                else bool(integrity_check))
        self.sched = cur.load_schedule(Path(schedule_path), self.integrity_check)
        self.records_path = Path(records_path)
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.state = cur.init_state(_read_jsonl(Path(pool_path)), self.sched,
                                    seed, total_steps, integrity_check=self.integrity_check)
        self._records_seen = 0
        self._plan: list[dict] = []          # one entry per task-visit row
        self._emitted_chunks = 0
        self.per_step = self.sched["tasks_per_step"]
        self.total_rows = total_steps * self.per_step
        import hashlib as _h
        _sha = lambda p: _h.sha256(Path(p).read_bytes()).hexdigest()
        self.contract = {"pool_sha256": _sha(pool_path), "schedule_sha256": _sha(schedule_path), "seed": int(seed),
                         "total_steps": int(total_steps), "tasks_per_step": int(self.per_step),
                         "chunk_steps": int(self.sched["chunk_steps"]),
                         # only when off: the contract of every stored chunk stays as it was, and a
                         # resume that flips the switch fails resync's contract comparison
                         **({} if self.integrity_check else {"integrity_check": False})}

    # -- resume: reload the persisted plans, ingest only the resumed trajectory ----------
    def resync_to(self, global_step: int) -> None:
        """Resume at `global_step` (the trainer's checkpoint step): RELOAD the persisted plans
        of every chunk the run had consumed (byte-identical to what it trained on; FATAL if
        one is missing) and rebuild the curriculum state from the records of steps < global_step
        only -- records after it belong to a segment being rolled back and are never read
        (2026-08-29, parent plan WI-4.2 / review F10)."""
        recs = _read_jsonl(self.records_path) if self.records_path.exists() else []
        lineage = ps.load_lineage(self.state_dir.parent / "lineage.json")   # written by the supervisor
        res = ps.resync(self.state, self.state_dir, recs, int(global_step), self.sched, lineage,
                        cur.ingest, cur.emit_chunk, contract=self.contract)
        self._records_seen = len(recs)          # the stale tail is never read again
        self._plan.extend(res["plan"])
        self._emitted_chunks = res["chunks"]
        self.resumed = {"step": int(global_step), "lineage": lineage, **{k: res[k] for k in ("chunks", "records", "stale")}}
        print(f"[curriculum] resumed at step {global_step} (lineage {lineage}): {res['chunks']} chunks reloaded, "
              f"{res['records']} records ingested, {res['stale']} stale records ignored", flush=True)

    def _ingest_new(self) -> None:
        if not self.records_path.exists():
            return
        recs = _read_jsonl(self.records_path)
        if len(recs) > self._records_seen:
            # only the run's lineage feeds the sampler: a relaunched segment (rollback / confirm)
            # ignores the records of the segment it replaced, even on a fresh SFT restart
            lineage = ps.load_lineage(self.state_dir.parent / "lineage.json")
            fresh = recs[self._records_seen:]
            keep, _ = ps.split_records(fresh, self.state["total_steps"] + 1, lineage)
            if keep:
                cur.ingest(self.state, keep)
            self._records_seen = len(recs)

    def _emit_next(self) -> None:
        k = self._emitted_chunks
        out = cur.emit_chunk(self.state, k)
        ps.save_chunk(self.state_dir, k, out["header"], out["plan"], self.contract)   # header + plan + contract: resume reloads it
        self._plan.extend(out["plan"])
        self._emitted_chunks += 1

    def row(self, i: int) -> dict:
        assert 0 <= i < self.total_rows, i
        step = i // self.per_step
        while len(self._plan) <= i:
            # crossing into an un-emitted chunk: fold in fresh records first
            self._ingest_new()
            self._emit_next()
        r = self._plan[i]
        assert r["step"] == step, (r["step"], step, "plan/step misalignment")
        return r


class SpConsultRLDataset(Dataset):
    """Plan-backed dataset. Construct with an explicit CurriculumPlan; the
    fork's `create_rl_dataset` custom_cls hook passes (data_paths, tokenizer,
    processor, config) — the thin adapter in PATCHES.md builds the plan from
    config keys and calls this."""

    def __init__(self, plan: CurriculumPlan, tokenizer=None,
                 max_prompt_length: int = 16):
        self.plan = plan
        self.tokenizer = tokenizer
        self.max_prompt_length = int(max_prompt_length)

    def __len__(self) -> int:
        return self.plan.total_rows

    def __getitem__(self, i: int) -> dict:
        r = self.plan.row(i)
        # The tensors here are a THROWAWAY placeholder: the collector repeats the
        # row env.rollout.n times and then REBUILDS the real model input from the
        # env's observation (preprocess_batch(obs)); these only carry batch size
        # and satisfy the RLHFDataset-shaped fields the fork pops
        # (input_ids/attention_mask/position_ids/raw_prompt_ids/raw_prompt). Kept
        # short and LEFT-padded, matching verl's left_pad convention.
        L = self.max_prompt_length
        pad = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        marker = f'sp_consult:{r["task_kind"]}'
        if self.tokenizer is not None:
            ids = list(self.tokenizer.encode(marker, add_special_tokens=False))
        else:
            ids = [1, 2, 3]
        ids = (ids or [1])[: max(1, L - 1)]        # >=1 pad slot -> genuinely left-padded
        k = len(ids)
        input_ids = torch.tensor([pad] * (L - k) + ids, dtype=torch.long)
        attention_mask = torch.tensor([0] * (L - k) + [1] * k, dtype=torch.long)
        position_ids = torch.clamp(torch.cumsum(attention_mask, dim=0) - 1, min=0).long()
        ekw = dict(r["env_kwargs"], pmcid=r["pmcid"], task_kind=r["task_kind"],
                   global_step=r["step"])
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "position_ids": position_ids, "raw_prompt_ids": list(ids),
                "raw_prompt": [{"role": "user", "content": marker}],
                "data_source": "sp_consult", "index": i,
                "pmcid": r["pmcid"], "task_kind": r["task_kind"],
                "global_step": r["step"], "replay": r.get("replay", False),
                "env_kwargs": ekw}


class SpConsultValDataset(Dataset):
    """STATIC validation set (codex P1: validation must never iterate the
    adaptive training plan — pulling future rows would emit later chunks from
    early records and freeze the curriculum). 2026-08-29 (E13, ultra review
    F1/F9): ALL rows of a PMCID-disjoint validation pool, each with its TRUE
    task_kind (corrupt rows live, fixed corrupt_seed) at the schedule's FROZEN
    eval budgets, r_ook at the ramp end; the row count must be a multiple of
    the val batch size (`n`); `set_step` stamps the trainer step (Patch 17) so
    trajectories_val.jsonl records name the checkpoint that produced them.
    Same tensor placeholders as the train dataset."""

    def __init__(self, pool_path, schedule_path, n: int = 64,
                 tokenizer=None, max_prompt_length: int = 16,
                 integrity_check: bool | None = None):
        from val_rows import load_val_rows
        self.batch_size = int(n)
        # same source as CurriculumPlan: the launcher's INTEGRITY_CHECK unless passed (2026-12-07),
        # resolved before the schedule is read for it
        self.integrity_check = (cur.integrity_check_from_env() if integrity_check is None
                                else bool(integrity_check))
        self.sched = cur.load_schedule(Path(schedule_path), self.integrity_check)
        self.rows = load_val_rows(Path(pool_path), self.sched, self.batch_size,
                                  integrity_check=self.integrity_check)
        self.current_step = -1
        self.tokenizer = tokenizer
        self.max_prompt_length = int(max_prompt_length)

    def set_step(self, step: int) -> None:
        self.current_step = int(step)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        L = self.max_prompt_length
        pad = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        marker = f'sp_consult_val:{r.get("task_kind", "answer")}'
        ids = (list(self.tokenizer.encode(marker, add_special_tokens=False))
               if self.tokenizer is not None else [1, 2, 3])[: max(1, L - 1)] or [1]
        k = len(ids)
        input_ids = torch.tensor([pad] * (L - k) + ids, dtype=torch.long)
        attention_mask = torch.tensor([0] * (L - k) + [1] * k, dtype=torch.long)
        position_ids = torch.clamp(torch.cumsum(attention_mask, dim=0) - 1, min=0).long()
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "position_ids": position_ids, "raw_prompt_ids": list(ids),
                "raw_prompt": [{"role": "user", "content": marker}],
                "data_source": "sp_consult", "index": i,
                "pmcid": r["pmcid"], "task_kind": r["task_kind"],
                "global_step": self.current_step, "replay": False,
                "env_kwargs": dict(r["env_kwargs"], global_step=self.current_step)}


class CurriculumSequentialSampler(Sampler):
    """Row i at position i — the plan already IS the schedule. Kept as its
    own class (vs torch SequentialSampler) so resume can start mid-run:
    `start_row = resumed_global_step * tasks_per_step`."""

    def __init__(self, plan: CurriculumPlan, start_row: int = 0):
        self.plan = plan
        self.start_row = int(start_row)

    def __iter__(self):
        return iter(range(self.start_row, self.plan.total_rows))

    def __len__(self) -> int:
        return self.plan.total_rows - self.start_row
