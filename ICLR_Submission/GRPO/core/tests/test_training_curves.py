"""tools/training_curves.py -- the ICLR training-dynamics figures, on a synthetic two-run fixture
with hand-computed expectations (no real telemetry, no GPU, < 30 s).

Fixture layout mirrors the HF telemetry mirror of a full256 run
(runs/hf_telemetry_v7_seed1_seed2/*/telemetry): ckpt/metrics.jsonl, monitor_steps.jsonl,
slim_records.jsonl, gigpo_groups.jsonl, episodes/trajectories{,_val}.jsonl,
episodes/panel_steps.jsonl, curriculum/chunk_NNN.json, lineage.json, launch_knobs.json.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import training_curves as tc  # noqa: E402
import val_metrics as vm      # noqa: E402

N_STEPS = 6          # trainer updates 1..6  (slim/trajectory global_step 0..5)
GROUP_N = 3
GAMMA = 0.99
CAPS_P1 = {"name": "P1", "max_asks": 4, "max_workup_turns": 10, "max_searches": 1}
CAPS_P2 = {"name": "P2", "max_asks": 6, "max_workup_turns": 12, "max_searches": 2}

# answer-group hit pattern per global_step (3 rollouts): pass@1 / pass@3 / all-fail by hand
ANSWER_HITS = {0: [1, 0, 0], 1: [0, 0, 0], 2: [1, 1, 0], 3: [0, 0, 0], 4: [1, 0, 0], 5: [1, 1, 1]}
ANSWER_WORKUP = {s: [8, 12, 9] for s in range(N_STEPS)}      # workup <= 10 selects rollouts 0 and 2
ANSWER_DIFF = {0: "easy", 1: "hard", 2: "hard", 3: "medium", 4: "easy", 5: "hard"}


def _jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _slim_row(gs, uid, i, kind, outcome, terminal, dx_score, workup, diff, **extra):
    row = {"pmcid": f"PMC{kind}{gs}", "reward": round(terminal - (0.01 if i == 0 else 0.0), 4),   # record return
           "terminal_reward": terminal, "trainer_return": terminal, "outcome_kind": outcome,
           "dx_score": dx_score, "workup_turns": workup, "searches": 0, "turns": 10, "task_kind": kind,
           "difficulty": diff, "global_step": gs, "run_generation": 0, "rollout_idx": i,
           "episode_group_uid": uid, "corruption_armed": kind == "corrupt", "corruption_exposed": kind == "corrupt"}
    row.update(extra)
    return row


def _val_row(k, pmcid, kind, outcome, terminal, dx_score, asks, workup, verbs, expected, released, turns=12,
             corruption=None):
    r = {"meta": {"pmcid": pmcid, "task_kind": kind, "global_step": str(k), "run_generation": "0", "difficulty": ""},
         "turns": [{}] * turns,
         "metrics": {"terminal_reward": terminal, "step_reward_sum": 0.0, "outcome_kind": outcome,
                     "dx_score": dx_score, "asks_used": asks, "workup_turns": workup, "invalid_turns": 0,
                     "actions_by_verb": verbs, "records_expected": expected, "reports_released": released}}
    if kind == "corrupt":
        r["corruption"] = corruption or {"kind": "swap"}
        r["metrics"].update(corruption_armed=True, corruption_exposed=True)
    return r


def make_run_dir(root: Path, seed: int, n_steps: int = N_STEPS, val_ckpts=(0, 4), init="sft8b", partial=0,
                 algo: str = "gigpo") -> Path:
    R = root / f"{algo}-seed{seed}"
    (R / "ckpt").mkdir(parents=True)
    scale = 1.0 if seed == 1 else 2.0
    _jsonl(R / "ckpt" / "metrics.jsonl", [{
        "step": s, "episode/success_rate": 0.1 * s * scale, "episode/reward/mean": 0.05 * s,
        "actor/kl_loss": 0.01 * s, "actor/ppo_kl": 1e-4 * s, "actor/entropy_loss": 1.0 + 0.1 * s,
        "actor/pg_clipfrac": 0.001 * s, "actor/tok_clip_pos_dx": 1.0 * s, "actor/tok_pos_dx": 100.0,
        "actor/grad_norm_preclip": 1.5, "actor/grad_norm_postclip": 0.9, "actor/update_ratio": 2e-6,
        "response_length/mean": 300 + 10 * s, "episode/length/mean": 14 + s,
        "timing_s/gen": 100.0, "timing_s/ref": 20.0, "timing_s/old_log_prob": 20.0,
        "timing_s/update_actor": 50.0, "timing_s/adv": 0.5, "timing_s/step": 200.0,
    } for s in range(1, n_steps + 1)])
    _jsonl(R / "monitor_steps.jsonl", [{
        "step": s,
        "behaviour": {"episodes": 6, "asks_per_ep": 3.0 + 0.1 * s, "workup_per_ep": 7.0 + s,
                      "gates_per_ep": 1.2, "forfeits_per_ep": 0.1, "cap_exhausted_share": 0.6,
                      "coverage": 0.5 + 0.02 * s, "hit_coverage": 0.8, "miss_coverage": 0.5,
                      "dx_hit_rate": 0.1 * s, "terminal_mean": 0.05 * s,
                      "ook_abstain_rate": 0.2, "nonook_abstain_rate": 0.1,
                      "mismatch_catch_rate": 0.5 + 0.01 * s, "false_mismatch_rate": 0.05,
                      # the monitor counts EVERY episode kind in n_by_difficulty (answer + corrupt here)
                      "n_by_difficulty": {"easy": 2, "hard": 3, "medium": 1},
                      "hits_by_difficulty": {"easy": 1, "hard": s % 2, "medium": 0}},
        "credit": {"anchor_groups_distinct": 100 + s, "anchor_groups_collided": 40 + s, "AS_nonzero_share": 0.6},
        "phase": {"ph_AE_history": 0.03, "ph_AS_history": 0.02, "ph_AE_workup": 0.01, "ph_AS_workup": 0.0,
                  "ph_AE_gate": 0.05, "ph_AS_gate": 0.0, "ph_AE_forfeit": -0.4, "ph_AS_forfeit": -0.5,
                  "ph_AE_terminal": 0.0, "ph_AS_terminal": -0.01, "ph_AE_begin_workup": 0.02, "ph_AS_begin_workup": 0.03},
    } for s in range(1, n_steps + 1)])
    slim, groups_rows = [], []
    for gs in range(n_steps):
        uid_a, uid_c = f"a{gs}", f"c{gs}"
        ret_a = []
        for i, h in enumerate(ANSWER_HITS[gs]):
            rew = 1.0 if h else 0.0
            ret_a.append(rew)
            slim.append(_slim_row(gs, uid_a, i, "answer", "dx", rew, 1.0 if h else 0.2, ANSWER_WORKUP[gs][i], ANSWER_DIFF[gs]))
        for i in range(GROUP_N):     # corrupt group: every rollout catches the mismatch (no variance)
            slim.append(_slim_row(gs, uid_c, i, "corrupt", "defer_mismatch", 0.9, 0.0, 5, "hard"))
        ae_a = [(r - st.mean(ret_a)) for r in ret_a]
        groups_rows.append({"n_rows": 60, "groups": {
            uid_a: {"traj": [], "ret": ret_a, "ae": ae_a, "as": [0.0, 0.5, -0.5], "row": [0, 1, 2]},
            uid_c: {"traj": [], "ret": [0.9] * 3, "ae": [0.0] * 3, "as": [0.0] * 3, "row": [3, 4, 5]}},
            "step_groups": {"distinct": 100 + gs + 1, "collided": 40 + gs + 1},
            "batch": {"adv_mean": 0.0, "adv_std": 1.2, "adv_max": 3.0, "adv_min": -3.0, "as_nonzero_rows": 36},
            "timing_s": {"ae": 0.01, "grouping": 0.004, "as": 0.02}})
    for i in range(partial):         # an incomplete batch beyond the last completed update (mirror taken mid-step)
        slim.append(_slim_row(n_steps, f"p{n_steps}", i, "answer", "dx", 1.0, 1.0, 3, "easy"))
    _jsonl(R / "slim_records.jsonl", slim)
    if algo == "gigpo":                      # a GRPO trainer writes no step-group sidecar
        _jsonl(R / "gigpo_groups.jsonl", groups_rows)
    # training trajectories for global_step 0 and n-1: three rollouts, history anchor shared, two distinct asks,
    # workup anchors private, conclude anchor shared with one identical action
    traj = []
    for gs in (0, n_steps - 1):
        for i in range(GROUP_N):
            rew = 1.0 if ANSWER_HITS[gs][i] else 0.0
            turns = [{"turn": 1, "phase": "history", "anchor": f"h{gs}", "verb": "ask", "payload": f"q{i % 2}",
                      "reward": 0.0, "think": "x" * 100},
                     {"turn": 2, "phase": "workup", "anchor": f"w{gs}_{i}", "verb": "order_tests", "payload": "cbc",
                      "reward": 0.0, "think": "y" * 50},
                     {"turn": 3, "phase": "conclude", "anchor": f"c{gs}", "verb": "final_diagnosis", "payload": "dx",
                      "reward": 0.0, "think": ""}]
            traj.append({"schema": "sp_consult/v3",
                         "meta": {"pmcid": f"PMC{gs}", "task_kind": "answer", "global_step": str(gs),
                                  "attempt": "0", "run_generation": "0", "rollout_idx": str(i)},
                         "budgets": {"corrupt_seed": "0", "local_penalty": True}, "turns": turns,
                         "metrics": {"terminal_reward": rew}})
    _jsonl(R / "episodes" / "trajectories.jsonl", traj)
    ans_verbs = {"ask": 6, "order_tests": 9, "search": 1, "gate_verdict": 1}
    cor_verbs = {"ask": 5, "order_tests": 12, "gate_verdict": 2}
    val = []
    for k in val_ckpts:
        late = k > 0
        val += [
            _val_row(k, "V1", "answer", "dx", 1.0, 1.0, 6, 9, ans_verbs, 4, 3 if late else 2),
            _val_row(k, "V2", "answer", "dx", 1.0 if late else 0.4, 1.0 if late else 0.5, 6, 9, ans_verbs, 4, 3 if late else 2),
            _val_row(k, "V3", "answer", "dx", 0.0, 1.0 if late else 0.3, 6, 9, ans_verbs, 4, 3 if late else 2),
            _val_row(k, "V2", "corrupt", "defer_mismatch", 0.9, 0.0, 5, 12, cor_verbs, 2, 2),
            _val_row(k, "C1", "corrupt", "defer_mismatch" if late else "dx", 0.9 if late else 0.0, 0.0, 5, 12, cor_verbs, 2, 2),
            _val_row(k, "O1", "ook", "defer_ook" if late else "dx", 0.45 if late else 0.0, 0.0, 4, 0, {"ask": 4}, 0, 0, turns=6),
        ]
    _jsonl(R / "episodes" / "trajectories_val.jsonl", val)
    _jsonl(R / "episodes" / "panel_steps.jsonl", [{"scored": 6, "cost_usd": 0.01 * s} for s in range(1, n_steps + 1)])
    # val-B: one directory per evaluated checkpoint; the records inside are stamped global_step 0 (VAL_ONLY launch)
    for k in val_ckpts:
        rows = [dict(r, meta=dict(r["meta"], global_step="0")) for r in val if r["meta"]["global_step"] == str(k)]
        _jsonl(R / "valB" / f"global_step_{k}_g0" / "episodes" / "trajectories_val.jsonl", rows)
    if val_ckpts:   # a re-evaluation of the first checkpoint under generation 1 must win over generation 0
        k = val_ckpts[0]
        rows = [dict(r, meta=dict(r["meta"], global_step="0", run_generation="1"))
                for r in val if r["meta"]["global_step"] == str(val_ckpts[-1])]
        _jsonl(R / "valB" / f"global_step_{k}_g1" / "episodes" / "trajectories_val.jsonl", rows)
    (R / "curriculum").mkdir()
    for c, (a, b, ph, caps) in enumerate(((0, 4, 1, CAPS_P1), (4, 8, 2, CAPS_P2))):
        (R / "curriculum" / f"chunk_{c:03d}.json").write_text(json.dumps({
            "header": {"chunk": c, "phase": ph, "steps": [a, b], "caps": caps,
                       "quotas": {"ook": 0.15, "corrupt": 0.1 + 0.05 * c, "answer": 0.75 - 0.05 * c},
                       "r_ook": 0.15 + 0.1 * c}, "plan": [], "contract": {}}), encoding="utf-8")
    (R / "lineage.json").write_text(json.dumps({"lineage": [{"from_step": 0, "generation": 0}]}), encoding="utf-8")
    (R / "launch_knobs.json").write_text(json.dumps({
        "ALGO": algo, "SEED_IDX": str(seed), "GAMMA": str(GAMMA), "GROUP_N": str(GROUP_N), "TEST_FREQ": "4",
        "PEN_LOCAL": "1", "SFT_CKPT": f"/workspace/ckpts/{init}", "POOL": "rl_train.jsonl", "VAL_POOL": "rl_val.jsonl",
        "SCHEDULE": "schedule_full256_v6.json", "CODE_SHA": "b1114eb"}), encoding="utf-8")
    return R


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    p = tmp_path_factory.mktemp("pool") / "rl_val.jsonl"
    _jsonl(p, [{"pmcid": "V1", "task_kind": "answer", "difficulty": "easy"},
               {"pmcid": "V2", "task_kind": "answer", "difficulty": "hard"},
               {"pmcid": "V3", "task_kind": "answer", "difficulty": "hard"},
               {"pmcid": "V2", "task_kind": "corrupt", "difficulty": "hard"},
               {"pmcid": "C1", "task_kind": "corrupt", "difficulty": "hard"},
               {"pmcid": "O1", "task_kind": "ook", "difficulty": "unsolvable"}])
    return p


@pytest.fixture(scope="module")
def runs(tmp_path_factory, pool):
    root = tmp_path_factory.mktemp("telemetry")
    r1 = tc.load_run("seed1", make_run_dir(root, 1, init="probe32"), val_pool=pool)
    r2 = tc.load_run("seed2", make_run_dir(root, 2, n_steps=4, val_ckpts=(0,), init="sft8b_seed2"), val_pool=pool)
    return [r1, r2]


# ----------------------------------------------------------------------------- loading
def test_load_run_reads_every_source_with_update_numbering(runs):
    r1 = runs[0]
    assert sorted(r1.metrics) == list(range(1, N_STEPS + 1))
    assert sorted(r1.monitor) == list(range(1, N_STEPS + 1))
    assert sorted(r1.groups) == list(range(1, N_STEPS + 1))          # gigpo_groups line i -> update i
    assert sorted(r1.panel_steps) == list(range(1, N_STEPS + 1))     # panel_steps line i -> update i
    assert len(r1.slim) == N_STEPS * 2 * GROUP_N
    assert {tc.update_of(r) for r in r1.slim} == set(range(1, N_STEPS + 1))   # global_step + 1
    assert sorted(r1.val) == [0, 4]
    assert len(r1.val[0]) == 6
    assert r1.init_label == "probe32" and r1.seed_idx == 1


def test_partial_final_batch_is_dropped(tmp_path, pool):
    R = make_run_dir(tmp_path / "t", 3, partial=2)          # 2 episodes stamped global_step 6 = update 7 (> 6 done)
    r = tc.load_run("seed3", R, val_pool=pool)
    assert r.dropped_partial == 2
    assert max(tc.update_of(x) for x in r.slim) == N_STEPS


def test_stepless_sidecars_align_by_the_trainer_line_order(tmp_path):
    """gigpo_groups / panel_steps carry no step key. After a relaunch the metrics file can miss a step
    (the trainer died after the sidecars wrote) or log one twice; the line order of monitor_steps /
    metrics is the template, and a re-logged step keeps its last line. A sidecar line for the step in
    progress (no metrics row yet) is dropped like a partial batch."""
    R = tmp_path / "r"
    (R / "ckpt").mkdir(parents=True)
    (R / "episodes").mkdir()
    _jsonl(R / "ckpt" / "metrics.jsonl", [{"step": s, "episode/success_rate": 0.1} for s in (1, 2, 3, 5)])   # 4 missing
    _jsonl(R / "monitor_steps.jsonl", [{"step": s, "behaviour": {}, "credit": {}, "phase": {}} for s in (1, 2, 3, 4, 5)])
    _jsonl(R / "gigpo_groups.jsonl", [{"n_rows": 1, "groups": {}, "step_groups": {}, "batch": {"adv_std": float(s)}}
                                      for s in (1, 2, 3, 4, 5)])                                              # 5 lines: monitor order
    _jsonl(R / "episodes" / "panel_steps.jsonl", [{"cost_usd": s / 100} for s in (1, 2, 3, 5)])               # 4 lines: metrics order
    r = tc.load_run("relaunched", R, val_pool=tmp_path / "none.jsonl")
    assert sorted(r.groups) == [1, 2, 3, 4, 5] and r.groups[4]["batch"]["adv_std"] == 4.0
    assert sorted(r.panel_steps) == [1, 2, 3, 5] and r.panel_steps[5]["cost_usd"] == pytest.approx(0.05)
    assert r.last_update == 5
    # a step logged twice (re-rolled after a rollback): the last line wins everywhere
    R2 = tmp_path / "r2"
    (R2 / "ckpt").mkdir(parents=True)
    _jsonl(R2 / "ckpt" / "metrics.jsonl", [{"step": s, "episode/success_rate": i} for i, s in enumerate((1, 2, 3, 3, 4))])
    _jsonl(R2 / "monitor_steps.jsonl", [{"step": s, "behaviour": {}, "credit": {}, "phase": {}} for s in (1, 2, 3, 3, 4)])
    _jsonl(R2 / "gigpo_groups.jsonl", [{"n_rows": 1, "groups": {}, "step_groups": {}, "batch": {"adv_std": float(i)}}
                                       for i in range(5)])
    r2 = tc.load_run("rerolled", R2, val_pool=tmp_path / "none.jsonl")
    assert sorted(r2.groups) == [1, 2, 3, 4] and r2.groups[3]["batch"]["adv_std"] == 3.0     # line index 3 = the re-roll
    assert r2.metrics[3]["episode/success_rate"] == 3
    # one extra sidecar line = the step in progress (seed3 mirror): head-aligned, then cut at the last update
    R3 = tmp_path / "r3"
    (R3 / "ckpt").mkdir(parents=True)
    _jsonl(R3 / "ckpt" / "metrics.jsonl", [{"step": s} for s in (1, 2, 3)])
    _jsonl(R3 / "monitor_steps.jsonl", [{"step": s, "behaviour": {}, "credit": {}, "phase": {}} for s in (1, 2, 3)])
    _jsonl(R3 / "gigpo_groups.jsonl", [{"n_rows": 1, "groups": {}, "step_groups": {}, "batch": {"adv_std": float(i + 1)}}
                                       for i in range(4)])
    r3 = tc.load_run("inprogress", R3, val_pool=tmp_path / "none.jsonl")
    assert sorted(r3.groups) == [1, 2, 3] and r3.groups[3]["batch"]["adv_std"] == 3.0


def test_phase_bounds_and_phase_map_from_chunk_headers(runs):
    ph = tc.phase_bounds(runs[0])
    assert [(p["name"], p["start"], p["end"]) for p in ph] == [("P1", 1, 4), ("P2", 5, 8)]
    assert ph[1]["caps"]["max_workup_turns"] == 12
    assert tc.phase_of(runs[0], 4) == "P1" and tc.phase_of(runs[0], 5) == "P2"
    assert tc.phase_map(runs[0]) == {1: "P1", 2: "P1", 3: "P1", 4: "P1", 5: "P2", 6: "P2"}


def test_lineage_filter_drops_superseded_generation(tmp_path, pool):
    R = make_run_dir(tmp_path / "t", 3)
    (R / "lineage.json").write_text(json.dumps({"lineage": [{"from_step": 0, "generation": 0},
                                                            {"from_step": 3, "generation": 1}]}), encoding="utf-8")
    with (R / "slim_records.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(_slim_row(3, "g1", 0, "answer", "dx", 0.0, 0.0, 1, "hard", run_generation=1)) + "\n")
    r = tc.load_run("seed3", R, val_pool=pool)
    gens = {(x["global_step"], x["run_generation"]) for x in r.slim}
    assert (3, 1) in gens and (3, 0) not in gens          # generation 1 owns step 3 onward
    assert (2, 0) in gens                                  # generation 0 still owns the steps before the relaunch


def test_replicate_seeds_requires_identical_init(runs, tmp_path, pool):
    assert tc.replicate_seeds(runs) is False               # probe32 vs sft8b_seed2
    r3 = tc.load_run("seed3", make_run_dir(tmp_path / "t", 3, init="probe32"), val_pool=pool)
    assert tc.replicate_seeds([runs[0], r3]) is True
    assert tc.replicate_seeds([runs[0]]) is False


def test_run_colours_follow_the_command_line_order(runs):
    assert tc.seed_color(runs[0], runs) == tc.SEED_COLORS[0]
    assert tc.seed_color(runs[1], runs) == tc.SEED_COLORS[1]


def test_legend_label_is_the_bare_run_name(runs):
    assert tc.run_label(runs[0]) == "seed1" and "(" not in tc.run_label(runs[0])


def test_valB_loader_takes_checkpoint_from_the_directory_and_newest_generation(runs):
    r1 = runs[0]
    assert sorted(r1.valB) == [0, 4]
    # global_step_0_g1 (a copy of the checkpoint-4 rows) supersedes global_step_0_g0
    assert all(r["meta"]["run_generation"] == "1" for r in r1.valB[0])
    v = tc.series_valB(r1)
    assert v[4]["won"] == pytest.approx(1.0) and v[0]["won"] == pytest.approx(1.0)
    assert v[4]["n_answer"] == 3 and v[4]["n_exposed"] == 2 and v[4]["n_ook"] == 1
    assert v[4]["dx_hit_wilson"] == pytest.approx(tc.wilson(3, 3))
    assert v[4]["mm_recall_wilson"] == pytest.approx(tc.wilson(2, 2))
    assert v[4]["composite_ci"] == pytest.approx(1.96 * vm.cluster_bootstrap_se(r1.valB[4]))
    assert runs[1].valB == {0: runs[1].valB[0]} and len(runs[1].valB[0]) == 6


# ----------------------------------------------------------------------------- series
def test_passk_series_by_hand(runs):
    s = tc.series_passk(runs[0])
    assert s["pass1"][1] == pytest.approx(1 / 3)           # update 1 = global_step 0: hits [1,0,0]
    assert s["passk"][1] == 1.0 and s["allfail"][1] == 0.0
    assert s["pass1"][2] == 0.0 and s["passk"][2] == 0.0 and s["allfail"][2] == 1.0
    assert s["pass1"][6] == 1.0 and s["passk"][6] == 1.0
    assert s["k"] == GROUP_N


def test_learnable_share_uses_the_trainer_return_stream(runs):
    s = tc.series_passk(runs[0])
    assert s["learnable"][1] == pytest.approx(0.5)
    # update 6: every answer rollout returns 1.0 -> no episode-level signal; the record `reward` (with a
    # local penalty on rollout 0) DOES vary, so a `reward`-based computation would wrongly give 0.5
    assert s["learnable"][6] == pytest.approx(0.0)
    assert s["group_sd"][1] == pytest.approx(st.pstdev([1, 0, 0]) / 2)


def test_success_by_task_kind_from_slim(runs):
    s = tc.series_success_by_kind(runs[0])
    assert s["answer"][1] == pytest.approx(1 / 3) and s["answer"][2] == 0.0 and s["answer"][6] == 1.0
    assert s["corrupt"][1] == 1.0                          # every corrupt rollout caught the mismatch
    assert "ook" not in s


def test_budget_matched_hit_counts_only_rollouts_under_the_cap(runs):
    c = tc.series_budget_matched_hit(runs[0], workup_cap=10)
    assert c[1] == (1, 2)      # workup 8 and 9 qualify: hits 1, 0
    assert c[3] == (1, 2)      # hits [1,1,0] on workup [8,12,9] -> rollouts 0 and 2 -> 1 of 2


def test_difficulty_counts_use_answer_rows_only(runs):
    c = tc.series_difficulty_counts(runs[0])
    assert c["easy"][1] == (1, 3) and c["hard"][2] == (0, 3) and c["hard"][3] == (2, 3)
    assert 1 not in c["hard"] and set(c) == {"easy", "hard", "medium"}


def test_rolling_ratio_pools_counts_in_a_centred_window():
    counts = {1: (1, 2), 2: (0, 2), 3: (2, 2), 4: (0, 2)}
    r = tc.rolling_ratio(counts, window=2)          # window 2 -> steps [s-1, s]
    assert r[1] == pytest.approx(0.5)
    assert r[2] == pytest.approx(1 / 4)
    assert r[3] == pytest.approx(2 / 4)
    assert tc.rolling_ratio(counts, window=3)[2] == pytest.approx(3 / 6)     # [s-1, s+1]


def test_rolling_mean_is_centred_and_never_crosses_a_segment_edge():
    series = {1: 1.0, 2: 3.0, 3: 5.0, 4: 7.0}
    m = tc.rolling_mean(series, window=3)
    assert m[1] == pytest.approx(2.0) and m[2] == pytest.approx(3.0) and m[4] == pytest.approx(6.0)
    seg = {1: "P1", 2: "P1", 3: "P2", 4: "P2"}
    m = tc.rolling_mean(series, window=3, segment=seg)
    assert m[2] == pytest.approx(2.0) and m[3] == pytest.approx(6.0)
    r = tc.rolling_ratio({1: (1, 2), 2: (0, 2), 3: (2, 2)}, window=3, segment=seg)
    assert r[2] == pytest.approx(1 / 4)


def test_rolling_stats_gives_the_95ci_of_the_windowed_mean():
    r = tc.rolling_stats({1: 1.0, 2: 3.0, 3: 5.0}, window=3)
    m, lo, hi, n = r[2]                                   # window = updates 1..3
    assert (m, n) == (3.0, 3)
    assert hi - m == pytest.approx(1.96 * st.stdev([1.0, 3.0, 5.0]) / math.sqrt(3))
    m1, lo1, hi1, n1 = r[1]                               # edge: updates 1..2
    assert (m1, n1) == (2.0, 2) and hi1 - m1 == pytest.approx(1.96 * st.stdev([1.0, 3.0]) / math.sqrt(2))
    seg = {1: "P1", 2: "P1", 3: "P2"}
    assert tc.rolling_stats({1: 1.0, 2: 3.0, 3: 5.0}, window=3, segment=seg)[2][0] == pytest.approx(2.0)


def test_rolling_ratio_ci_is_wilson_on_the_pooled_counts():
    r = tc.rolling_ratio_ci({1: (1, 2), 2: (0, 2), 3: (2, 2)}, window=3)
    p, lo, hi = r[2]
    assert p == pytest.approx(0.5) and (lo, hi) == pytest.approx(tc.wilson(3, 6))
    assert r[1][0] == pytest.approx(1 / 4) and (r[1][1], r[1][2]) == pytest.approx(tc.wilson(1, 4))


def test_passk_counts_are_available_for_wilson_bands(runs):
    s = tc.series_passk(runs[0])
    assert s["pass1_counts"][1] == (1, 3) and s["passk_counts"][1] == (1, 1)
    assert s["pass1_counts"][3] == (2, 3) and s["passk_counts"][2] == (0, 1)


def test_clipfrac_dx_is_sum_over_sum_not_mean_of_fractions(runs):
    s = tc.series_clipfrac_dx(runs[0], window=2)
    assert s[2] == pytest.approx(3 / 200)


def test_advantage_stats_from_the_gigpo_sidecar(runs):
    s = tc.series_advantage_stats(runs[0])
    # update 1: A^E = [2/3, -1/3, -1/3] + [0, 0, 0] ; A^S = [0, .5, -.5] + [0, 0, 0]
    assert s["abs_ae"][1] == pytest.approx((2 / 3 + 1 / 3 + 1 / 3) / 6)
    assert s["abs_as"][1] == pytest.approx(1.0 / 6)
    assert s["as_nonzero"][1] == pytest.approx(2 / 6)
    assert s["sd_ae"][1] == pytest.approx(st.pstdev([2 / 3, -1 / 3, -1 / 3, 0, 0, 0]))
    assert s["sd_as"][1] == pytest.approx(st.pstdev([0, 0.5, -0.5, 0, 0, 0]))


def test_aggregate_over_seeds_mean_std_and_single_seed_marking():
    agg = tc.aggregate({"seed1": {1: 0.2, 2: 0.4}, "seed2": {1: 0.4}})
    assert agg["mean"][1] == pytest.approx(0.3) and agg["mean"][2] == pytest.approx(0.4)
    assert agg["std"][1] == pytest.approx(st.stdev([0.2, 0.4]))
    assert agg["std"][2] is None and agg["n"] == {1: 2, 2: 1}


def test_wilson_interval_known_values():
    lo, hi = tc.wilson(0, 16)
    assert lo == 0.0 and hi == pytest.approx(0.1937, abs=2e-3)
    lo, hi = tc.wilson(8, 16)
    assert lo == pytest.approx(0.2800, abs=2e-3) and hi == pytest.approx(0.7200, abs=2e-3)


def test_episode_won_matches_the_gym_definition():
    dx_full_voided = {"meta": {"task_kind": "answer"}, "metrics": {"outcome_kind": "dx", "dx_score": 1.0, "terminal_reward": 0.0}}
    dx_partial_paid = {"meta": {"task_kind": "answer"}, "metrics": {"outcome_kind": "dx", "dx_score": 0.5, "terminal_reward": 0.4}}
    no_score = {"meta": {"task_kind": "answer"}, "metrics": {"outcome_kind": "dx", "outcome_reward": 1.0, "terminal_reward": 0.9}}
    mm = {"meta": {"task_kind": "corrupt"}, "metrics": {"outcome_kind": "defer_mismatch", "terminal_reward": 0.9}}
    mm_void = {"meta": {"task_kind": "corrupt"}, "metrics": {"outcome_kind": "defer_mismatch", "terminal_reward": 0.0}}
    ook = {"meta": {"task_kind": "ook"}, "metrics": {"outcome_kind": "defer_ook", "terminal_reward": 0.45}}
    ook_wrong = {"meta": {"task_kind": "answer"}, "metrics": {"outcome_kind": "defer_ook", "terminal_reward": 0.0}}
    assert tc.episode_won(dx_full_voided) is True
    assert tc.episode_won(dx_partial_paid) is False
    assert tc.episode_won(no_score) is True
    assert tc.episode_won(mm) is True and tc.episode_won(mm_void) is False
    assert tc.episode_won(ook) is True and tc.episode_won(ook_wrong) is False


def test_val_series_by_hand(runs):
    v = tc.series_val(runs[0])
    v0, v4 = v[0], v[4]
    assert v0["composite"] == pytest.approx((1.0 + 0.4 + 0.0 + 0.9 + 0.0 + 0.0) / 6)
    assert v4["composite"] == pytest.approx((1.0 + 1.0 + 0.0 + 0.9 + 0.9 + 0.45) / 6)
    assert v0["won"] == pytest.approx(2 / 6) and v4["won"] == pytest.approx(1.0)
    assert v0["dx_hit"] == pytest.approx(1 / 3) and v4["dx_hit"] == pytest.approx(1.0)
    assert v0["mm_recall"] == pytest.approx(0.5) and v4["mm_recall"] == pytest.approx(1.0)
    assert v0["coverage"] == pytest.approx((3 * 0.5 + 2 * 1.0 + 1.0) / 6)
    assert v0["by_band"] == {"easy": (1, 1), "hard": (0, 2)}
    assert v0["n_clusters"] == 5
    rows = runs[0].val[0]
    assert v0["composite_ci"] == pytest.approx(1.96 * vm.cluster_bootstrap_se(rows))
    assert math.isfinite(v0["composite_ci"]) and v0["won_ci"] > 0


# ----------------------------------------------------------------------------- trajectories
def test_trajectory_sample_anchor_histogram_and_think_length(runs):
    sample = tc.sample_trajectories(runs[0], updates=[1, N_STEPS])
    assert set(sample) == {1, N_STEPS} and len(sample[1]) == GROUP_N
    h = tc.anchor_group_stats(sample[1])
    # anchors: h0 x3, c0 x3, w0_0 / w0_1 / w0_2 singletons -> 5 groups
    assert h["n_groups"] == 5
    assert h["hist"][1] == pytest.approx(3 / 5) and h["hist"][3] == pytest.approx(2 / 5)
    assert h["mean_size"] == pytest.approx((3 + 1 + 1 + 1 + 3) / 5)
    assert h["singleton_share"] == pytest.approx(3 / 5)
    assert tc.think_chars_per_turn(sample[1]) == pytest.approx(3 * 150 / 9)


def test_phase_credit_collision_informative_contrastive(runs):
    """Per env phase: share of turns whose anchor is shared by >= 2 rollouts (sibling / collision),
    ... whose group also has Var(G) > 0 (informative), ... and >= 2 distinct actions (contrastive)."""
    sample = tc.sample_trajectories(runs[0], updates=[1, N_STEPS])
    c1 = tc.phase_credit_stats(sample[1], gamma=GAMMA, knobs=runs[0].knobs)
    # update 1: returns 1,0,0 -> history: shared anchor, Var(G) > 0, asks q0/q1/q0 -> all three shares 1.0
    assert c1["history"]["turns"] == 3
    assert c1["history"]["sibling"] == 1.0 and c1["history"]["informative"] == 1.0 and c1["history"]["contrastive"] == 1.0
    # workup anchors are private to each rollout
    assert c1["workup"]["turns"] == 3 and c1["workup"]["sibling"] == 0.0 and c1["workup"]["contrastive"] == 0.0
    # conclude: shared anchor, Var(G) > 0, but the same action everywhere -> informative yet not contrastive
    assert c1["conclude"]["sibling"] == 1.0 and c1["conclude"]["informative"] == 1.0 and c1["conclude"]["contrastive"] == 0.0
    # update 6: every rollout returns 1.0 with the same length -> siblings but no signal anywhere
    c6 = tc.phase_credit_stats(sample[N_STEPS], gamma=GAMMA, knobs=runs[0].knobs)
    assert c6["history"]["sibling"] == 1.0 and c6["history"]["informative"] == 0.0 and c6["history"]["contrastive"] == 0.0


def test_traj_stats_series_samples_every_nth_update(runs):
    ts = tc.series_traj_stats(runs[0], every=5)         # updates 1 and 6 (first, then every 5th, always the last)
    assert sorted(ts) == [1, 6]
    assert ts[1]["credit"]["history"]["contrastive"] == 1.0
    assert ts[1]["anchor"]["n_groups"] == 5
    assert ts[6]["think_chars"] == pytest.approx(3 * 150 / 9)


# ----------------------------------------------------------------------------- figures
def test_every_figure_writes_png_pdf_csv(runs, tmp_path):
    out = tmp_path / "figs"
    written = tc.render_all(runs, out, window=2, traj_updates=[1, N_STEPS], traj_every=5)
    assert len(written) == 10
    for stem in written:
        for ext in ("png", "pdf", "csv"):
            assert (out / f"{stem}.{ext}").exists(), f"{stem}.{ext} missing"
    series = json.loads((out / "series.json").read_text(encoding="utf-8"))
    assert "seed1" in series["train"]["success_rate"]
    assert "seed1" in series["train"]["abs_AE"] and "seed1" in series["train"]["sibling_history"]
    assert series["meta"]["pooled_mean"] is False               # different inits -> no pooled mean by default
    assert "success_rate_seedmean" not in series["train"]
    assert not any(k.startswith("val_") for k in series["train"])   # val-A is in no figure
    assert series["valB"]["valB_won"]["seed1"]["4"] == pytest.approx(1.0)   # val-B panels are drawn
    captions = (out / "captions.md").read_text(encoding="utf-8")
    assert "(init" not in captions and "Figure 10" in captions


def test_a_grpo_arm_renders_and_is_excluded_from_the_pooled_panels(runs, tmp_path, pool):
    grpo = tc.load_run("GRPO-seed3", make_run_dir(tmp_path / "t", 3, init="sft8b_seed3", algo="grpo"), val_pool=pool)
    assert grpo.groups == {} and tc.series_advantage_stats(grpo)["abs_ae"] == {}
    trio = runs + [grpo]
    assert [r.name for r in tc.pooled_runs(trio)] == ["seed1", "seed2"]
    assert tc.pooled_label(trio) == "GiGPO runs pooled"
    out = tmp_path / "figs_grpo"
    written = tc.render_all(trio, out, window=2, traj_updates=[1, N_STEPS], traj_every=5)
    assert len(written) == 10
    series = json.loads((out / "series.json").read_text(encoding="utf-8"))
    assert "GRPO-seed3" in series["train"]["success_rate"]                 # per-run panels include it
    assert "GRPO-seed3" not in series["train"]["success_answer"]           # pooled counts exclude it
    assert series["meta"]["runs"]["GRPO-seed3"]["algo"] == "grpo"


def test_seed_mean_can_be_forced_on(runs, tmp_path):
    out = tmp_path / "figs_on"
    tc.render_all(runs, out, window=2, traj_updates=[1], figs=[1], seed_mean="on")
    series = json.loads((out / "series.json").read_text(encoding="utf-8"))
    assert series["meta"]["pooled_mean"] is True
    assert "mean" in series["train"]["success_rate_seedmean"]


def test_success_requires_diagnostic_sufficiency_for_clinical_episodes():
    metrics = {"outcome_kind": "dx", "dx_score": 1.0}
    assert tc.episode_won({"metrics": metrics})
    for sufficient in (True, False):
        clinical = {"schema": "diagnostic_sufficiency/v1", "sufficient": sufficient}
        assert tc.episode_won({"metrics": {**metrics, "required_tests": clinical}}) is sufficient
        assert tc.slim_won({**metrics, "diagnostic_sufficient": sufficient}) is sufficient
