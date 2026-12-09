"""Phase scheduler — AgentGym-RL's `StepRoundsScheduler` pattern, made
stateless and multi-budget.

AgentGym-RL (arXiv:2509.08755, `agent_trainer/ppo/ray_trainer.py`) raises ONE
scalar (max rounds) on a fixed-step staircase and re-syncs from the checkpoint
folder's step on resume. We schedule the full cap vector (max_asks,
max_workup_turns, max_searches, search on/off) from schedule_v1.json, as a
PURE FUNCTION of global_step — nothing to checkpoint, nothing to drift: after
a crash-resume, `caps_at(global_steps)` is already correct (their
`set_global_steps` re-sync, for free).

Trainer consult points (see PATCHES.md):
    sched = PhaseScheduler(schedule_path, total_training_steps)
    caps = sched.caps_at(self.global_steps)          # top of the batch loop
    gen_batch.meta_info["phase_caps"] = caps
    gen_batch.meta_info["max_policy_calls"] = sched.loop_guard(self.global_steps)
    metrics["train/phase"] = caps["phase"]

The rollout loop guard bounds POLICY CALLS, not workup turns: worst case is
max_asks + 1 (begin_workup) + max_workup_turns evidence actions + up to
MAX_BATCHES_PER_ORDER gate turns per image-returning action (chunked delivery,
2026-09-07: a later batch is its own gate turn with no doctor action between;
legacy = 1) + slack — the env's own `must_end` always fires first, so the guard
never truncates a live episode.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# After the PATCHES.md copy this file lives under agent_system/, so the
# relative shim would point at the wrong root; the launcher exports
# SP_CONSULT_HOME (codex v4 finding 1)
LH_ROOT = Path(os.environ.get("SP_CONSULT_HOME") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(LH_ROOT))

import curriculum as cur                                     # noqa: E402


class PhaseScheduler:
    def __init__(self, schedule_path: str | Path, total_steps: int,
                 max_batches_per_order: int | None = None):
        self.sched = cur.load_schedule(Path(schedule_path))
        assert total_steps % self.sched["chunk_steps"] == 0, \
            "total_training_steps must be a chunk multiple"
        self.total_steps = int(total_steps)
        # gate turns one order may produce (chunked delivery); the launcher
        # exports MAX_BATCHES_PER_ORDER, the trainer patch passes nothing
        b = max_batches_per_order if max_batches_per_order is not None \
            else os.environ.get("MAX_BATCHES_PER_ORDER") or 1
        self.max_batches_per_order = max(1, int(b))

    def phase_at(self, step: int) -> int:
        """1-based phase index."""
        return cur.phase_at(self.sched, self.total_steps, step) + 1

    def caps_at(self, step: int) -> dict:
        p = cur.phase_at(self.sched, self.total_steps, step)
        caps = dict(self.sched["phases"][p])
        caps["phase"] = p + 1
        caps["r_ook"] = cur.r_ook_at(self.sched, self.total_steps, step)
        return caps

    def loop_guard(self, step: int) -> int:
        c = self.caps_at(step)
        # + 2 (2026-09-09): the conclude turn and its one retry once the workup budget is spent
        return (c["max_asks"] + 1
                + (1 + self.max_batches_per_order) * c["max_workup_turns"] + 2 + 2)

    def chunk_of(self, step: int) -> int:
        return step // self.sched["chunk_steps"]

    def is_chunk_boundary(self, step: int) -> bool:
        return step % self.sched["chunk_steps"] == 0
