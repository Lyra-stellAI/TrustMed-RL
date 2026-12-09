import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import replay_distributional_reward as replay


def test_last_checkpoint_pass_excludes_replaced_complete_and_partial_steps(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    # The sampler-off archive resumed from checkpoint 38 with the same run_generation.
    steps = [37, 37, 38, 38, 39, 38, 38, 39, 39, 40, 40]
    path.write_text("".join(json.dumps({"meta": {"global_step": s}}) + "\n" for s in steps))
    starts, rewinds = replay.final_step_blocks(path)
    assert starts == {37: 0, 38: 5, 39: 7, 40: 9}
    assert rewinds == [{"line": 6, "from_step": 39, "restart_step": 38}]


@pytest.mark.parametrize("local", [False, True])
def test_replay_keeps_step_rewards_and_local_charges_on_the_right_action(local):
    rec = {"meta": {"pmcid": "PMC1", "task_kind": "answer"}, "budgets": {"local_penalty": local},
           "metrics": {"outcome_kind": "dx", "outcome_reward": .6, "terminal_reward": .25,
                       "step_reward_sum": .04, "reward_matrix": {"ook": .15}},
           "turns": [{"phase": "history", "reward": .05}, {"phase": "workup", "reward": -.01},
                     {"phase": "gate", "reward": 0}, {"phase": "conclude", "reward": 0}]}
    row = {}
    replay.replay_episode(rec, None, row, .1, .01, Counter())
    assert row["status"] == "scored" and row["evidence_status"] == "no_case_reference"
    assert row["coverage"] is None and row["v6_terminal"] == .6
    assert row["kept_turn_indices"] == [0, 1, 3]
    assert row["v6_env_rewards"] == [.05, 0 if local else -.01, .6]
    assert row["local_action_penalties"] == [0, -.01 if local else 0, 0]
    assert row["v6_episode_return"] == pytest.approx(.64)
