"""Tests for errors that materially change the training-paper evidence."""
import json
import math
import tempfile
import unittest
import sys
from pathlib import Path

repo_tools = Path(__file__).resolve().parents[2] / "tools"
if repo_tools.is_dir():
    sys.path.insert(0, str(repo_tools))
from training_paper_data import discover_runs, load_run, time_series, validation_summary, stitch_seed1


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def validation(step, generation=0, case="case", kind="answer", **metrics):
    return {"meta": {"global_step": step, "run_generation": generation, "pmcid": case, "task_kind": kind},
            "metrics": {"terminal_reward": 0.5, "step_reward_sum": -0.1, "outcome_kind": "dx", "dx_score": 1.0,
                        "final_answer": "private text must not be copied", **metrics}, "turns": [{"text": "private"}]}


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def segment(self, relative, steps, seed=1, algo="gigpo", **extra):
        path = self.root / relative
        write_json(path / "launch_knobs.json", {"ALGO": algo, "SEED_IDX": seed, "API_TOKEN": "secret", **extra})
        write_rows(path / "ckpt/metrics.jsonl", [{"step": step, "timing_s/step": 3600} for step in steps])
        write_rows(path / "monitor_steps.jsonl", [{"step": step, "credit": {"AS_nonzero_share": 0.5}} for step in steps])
        return path

    def test_continuation_overrides_shared_updates_and_honors_finalized_horizon(self):
        first = self.segment("run/telemetry", [1, 2, 3])
        later = self.segment("run/telemetry_c256", [3, 4])
        write_rows(later / "monitor_steps.jsonl", [{"step": 3, "x": 9}, {"step": 4}, {"step": 5}])
        write_rows(first / "episodes/trajectories_val.jsonl", [validation(0), validation(3, 0)])
        write_rows(later / "episodes/trajectories_val.jsonl", [validation(3, 1, terminal_reward=0.9), validation(5, 1)])
        run = discover_runs(self.root)[0]
        self.assertEqual(list(run.metrics), [1, 2, 3, 4])
        self.assertEqual(run.monitor[3]["x"], 9)
        self.assertNotIn(5, run.monitor)
        self.assertEqual(set(run.val), {0, 3})
        self.assertEqual(run.val[3][0]["metrics"]["terminal_reward"], 0.9)
        self.assertNotIn("API_TOKEN", run.knobs)
        self.assertNotIn("final_answer", run.val[3][0]["metrics"])
        self.assertNotIn("turns", run.val[3][0])

    def test_root_metrics_layout_is_supported(self):
        path = self.segment("prefix/telemetry", [1, 2])
        (path / "ckpt/metrics.jsonl").rename(path / "metrics.jsonl")
        self.assertEqual(set(load_run([path]).metrics), {1, 2})

    def test_legacy_gradient_is_preclip_only_and_explicit_field_wins(self):
        path = self.segment("prefix/telemetry", [1, 2])
        write_rows(path / "ckpt/metrics.jsonl", [
            {"step": 1, "actor/grad_norm": 1.8},
            {"step": 2, "actor/grad_norm": 1.9, "actor/grad_norm_preclip": 1.7}])
        run = load_run([path])
        self.assertEqual(run.metrics[1]["actor/grad_norm_preclip"], 1.8)
        self.assertEqual(run.metrics[2]["actor/grad_norm_preclip"], 1.7)
        self.assertNotIn("actor/grad_norm_postclip", run.metrics[1])
        self.assertEqual(run.metrics[1]["field_sources"]["actor/grad_norm_preclip"]["field"], "actor/grad_norm")

    def padded_group(self):
        return {"n_rows": 3, "step_groups": {"distinct": 2, "collided": 1},
                "batch": {"as_nonzero_rows": 3},
                "groups": {"real": {"as": [0.0, 0.4], "ae": [0.0, 0.2],
                                    "traj": ["a", "b"], "row": [0, 1]},
                           "real#pad2": {"as": [0.8], "ae": [0.2],
                                         "traj": ["a#pad2"], "row": [2]}}}

    def test_group_records_recover_credit_excluding_verified_padding(self):
        path = self.segment("prefix/telemetry", [1])
        write_rows(path / "monitor_steps.jsonl", [{"step": 1, "credit": {}}])
        write_rows(path / "gigpo_groups.jsonl", [self.padded_group()])
        run = load_run([path])
        credit = run.monitor[1]["credit"]
        self.assertEqual(credit, {"anchor_groups_distinct": 2, "anchor_groups_collided": 1,
                                  "AS_nonzero_share": .5})
        self.assertEqual(run.monitor[1]["group_credit_counts"]["nonpadding_rows"], 2)
        self.assertIn("gigpo_groups.jsonl", run.monitor[1]["field_sources"]["credit.AS_nonzero_share"]["file"])
        self.assertEqual(json.loads((path / "monitor_steps.jsonl").read_text())["credit"], {})
        self.assertNotIn("groups", run.groups[1])

    def test_advantage_magnitudes_exclude_padding_and_do_not_cancel_signed_values(self):
        path = self.segment("run/telemetry", [1])
        row = self.padded_group()
        row['groups']['real'].update(ae=[-2., 2.], **{'as': [-.4, .4]})
        row['groups']['real#pad2'].update(ae=[90.], **{'as': [80.]})
        write_rows(path / 'gigpo_groups.jsonl', [row])
        result = load_run([path]).groups[1]['nonpadding_advantages']
        self.assertEqual(result, {'rows': 2, 'padding_rows_removed': 1,
                                  'mean_ae': 0., 'mean_abs_ae': 2.,
                                  'mean_as': 0., 'mean_abs_as': .4})

    def test_advantage_pair_requires_complete_finite_ae_and_valid_padding_mask(self):
        path = self.segment("run/telemetry", [1])
        for change in ('missing', 'short', 'nonfinite', 'invalid_padding'):
            with self.subTest(change=change):
                row = self.padded_group()
                if change == 'missing':
                    del row['groups']['real']['ae']
                elif change == 'short':
                    row['groups']['real']['ae'] = [.2]
                elif change == 'nonfinite':
                    row['groups']['real']['ae'] = [.2, float('nan')]
                else:
                    row['groups']['real#pad2']['traj'] = ['a#pad1']
                write_rows(path / 'gigpo_groups.jsonl', [row])
                self.assertEqual(load_run([path]).groups[1]['nonpadding_advantages'], {})

    def test_incomplete_monitor_mask_is_corrected_with_original_preserved(self):
        path = self.segment("run/telemetry", [1])
        write_rows(path / "monitor_steps.jsonl", [{"step": 1, "credit": {
            "AS_nonzero_share": 2 / 3, "ledger_rows": 1, "pad_dup_rows": 0,
            "anchor_groups_distinct": 9, "anchor_groups_collided": 4}}])
        write_rows(path / "gigpo_groups.jsonl", [self.padded_group()])
        record = load_run([path]).monitor[1]
        self.assertEqual(record["credit"]["AS_nonzero_share"], .5)
        self.assertEqual(record["original_credit"]["AS_nonzero_share"], 2 / 3)
        self.assertEqual(record["credit"]["ledger_rows"], 1)
        self.assertEqual(record["credit"]["anchor_groups_distinct"], 9)
        self.assertEqual(record["credit"]["anchor_groups_collided"], 4)

    def test_invalid_group_row_or_padding_identity_cannot_recover_as(self):
        path = self.segment("run/telemetry", [1])
        write_rows(path / "monitor_steps.jsonl", [{"step": 1, "credit": {}}])
        for change in ("missing_row", "duplicate_row", "pad_id", "nonfinite"):
            with self.subTest(change=change):
                row = self.padded_group()
                if change == "missing_row":
                    row["n_rows"] = 4
                elif change == "duplicate_row":
                    row["groups"]["real"]["row"] = [0, 0]
                elif change == "pad_id":
                    row["groups"]["real#pad2"]["traj"] = ["a#pad1"]
                else:
                    row["groups"]["real"]["as"][0] = float("nan")
                write_rows(path / "gigpo_groups.jsonl", [row])
                self.assertNotIn("AS_nonzero_share", load_run([path]).monitor[1]["credit"])

    def test_zero_padding_requires_independent_monitor_confirmation(self):
        path = self.segment("run/telemetry", [1])
        row = self.padded_group()
        row["n_rows"] = 2
        del row["groups"]["real#pad2"]
        write_rows(path / "gigpo_groups.jsonl", [row])
        write_rows(path / "monitor_steps.jsonl", [{"step": 1, "credit": {}}])
        self.assertNotIn("AS_nonzero_share", load_run([path]).monitor[1]["credit"])
        write_rows(path / "monitor_steps.jsonl", [{"step": 1, "credit": {"ledger_rows": 2, "pad_dup_rows": 0}}])
        self.assertEqual(load_run([path]).monitor[1]["credit"]["AS_nonzero_share"], .5)

    def test_stitch_preserves_sources_shifts_all_series_and_cuts_tail(self):
        prefix = self.segment("prefix/telemetry", range(1, 33), SCHEDULE="prefix")
        path = self.segment("continuation/telemetry", range(1, 257), SCHEDULE="continuation")
        write_rows(prefix / "ckpt/metrics.jsonl", [{"step": s, "x": -s} for s in range(1, 33)])
        write_rows(path / "ckpt/metrics.jsonl", [{"step": s, "x": s} for s in range(1, 257)])
        write_rows(prefix / "gigpo_groups.jsonl", [{"n_rows": 2}] * 32)
        write_rows(path / "gigpo_groups.jsonl", [{"n_rows": 3}] * 256)
        run = load_run([path])
        result = stitch_seed1(run, prefix)
        self.assertEqual(set(result.metrics), set(range(1, 257)))
        self.assertEqual([result.metrics[s]["x"] for s in (1, 32, 33, 256)], [-1, -32, 1, 224])
        self.assertEqual(result.metrics[33]["source_step"], 1)
        self.assertEqual(result.monitor[256]["source_step"], 224)
        self.assertEqual(result.groups[256]["n_rows"], 3)
        self.assertEqual(result.breaks, [33])
        self.assertEqual(result.source_segments[1]["omitted_source_updates"], [225, 256])
        self.assertEqual(run.metrics[256]["x"], 256)
        self.assertFalse(run.source_segments)
        result.metrics[256]["x"] = 999
        self.assertEqual(run.metrics[224]["x"], 224)

    def test_stitch_remaps_validation_join_and_preserves_phase_boundary(self):
        prefix = self.segment("prefix/telemetry", range(1, 33))
        path = self.segment("continuation/telemetry", range(1, 257))
        write_rows(prefix / "episodes/trajectories_val.jsonl", [validation(0), validation(32, terminal_reward=.2)])
        write_rows(path / "episodes/trajectories_val.jsonl", [validation(0, terminal_reward=.8), validation(224), validation(256)])
        write_json(prefix / "curriculum/chunk_000.json", {"header": {"steps": [0, 32], "caps": {"name": "P1"}}})
        write_json(path / "curriculum/chunk_000.json", {"header": {"steps": [0, 40], "caps": {"name": "P1"}}})
        result = stitch_seed1(load_run([path]), prefix)
        self.assertEqual(set(result.val), {0, 32, 256})
        self.assertEqual(result.val[32][0]["metrics"]["terminal_reward"], .8)
        self.assertEqual(result.val[32][0]["meta"]["source_step"], 0)
        self.assertEqual(result.val[32][0]["meta"]["source_paths"], [str(path)])
        self.assertEqual([(p['start'], p['end']) for p in result.phases], [(1, 32), (33, 72)])

    def test_stitch_rejects_missing_prefix_or_wrong_identity(self):
        prefix = self.segment("prefix/telemetry", [1, 32])
        path = self.segment("continuation/telemetry", range(1, 257))
        run = load_run([path])
        with self.assertRaisesRegex(ValueError, "missing completed"):
            stitch_seed1(run, prefix)
        run.seed = 2
        with self.assertRaisesRegex(ValueError, "GiGPO seed 1"):
            stitch_seed1(run, prefix)

    def test_step_less_sidecar_requires_unambiguous_exact_alignment(self):
        path = self.segment("run/telemetry", [1, 3])
        write_rows(path / "monitor_steps.jsonl", [{"step": 1}, {"step": 2}, {"step": 3}])
        row = {"n_rows": 3, "groups": {"g": {"ae": [1, 2, 3], "as": [-1, 0, 1]}}}
        write_rows(path / "gigpo_groups.jsonl", [row, row, row])
        run = load_run([path])
        self.assertEqual(set(run.groups), {1, 2, 3})
        self.assertAlmostEqual(run.groups[2]["as_nonzero"], 2 / 3)
        self.assertNotIn("groups", run.groups[2])
        write_rows(path / "gigpo_groups.jsonl", [row])
        run = load_run([path])
        self.assertEqual(run.groups, {})
        self.assertTrue(any("no unambiguous" in w for w in run.warnings))

    def test_same_length_disagreeing_templates_omit_sidecar(self):
        path = self.segment("run/telemetry", [1, 2])
        write_rows(path / "monitor_steps.jsonl", [{"step": 1}, {"step": 3}])
        write_rows(path / "gigpo_groups.jsonl", [{"n_rows": 1}, {"n_rows": 2}])
        self.assertEqual(load_run([path]).groups, {})

    def test_unaligned_continuation_does_not_retain_superseded_groups(self):
        first = self.segment("run/telemetry", [1, 2, 3])
        later = self.segment("run/telemetry_c256", [2, 3, 4])
        write_rows(first / "gigpo_groups.jsonl", [{"n_rows": 1}] * 3)
        write_rows(later / "gigpo_groups.jsonl", [{"n_rows": 9}])
        run = discover_runs(self.root / "run")[0]
        self.assertEqual(set(run.groups), {1})

    def test_rollback_invalidates_old_future_and_last_duplicate_wins(self):
        path = self.segment("run/telemetry", [1, 2, 3, 4, 2, 3])
        run = load_run([path])
        self.assertEqual(set(run.metrics), {1, 2, 3})
        self.assertEqual(run.last_update, 3)

    def test_valb_uses_directory_checkpoint_and_latest_generation(self):
        path = self.segment("run/telemetry", [1, 2, 3])
        write_rows(path / "valB/global_step_3_g0/episodes/trajectories_val.jsonl", [validation(0, 0)])
        write_rows(path / "valB/global_step_3_g2/episodes/trajectories_val.jsonl", [validation(0, 0, terminal_reward=0.8)])
        run = load_run([path])
        self.assertEqual(run.valB[3][0]["meta"]["global_step"], 3)
        self.assertEqual(run.valB[3][0]["meta"]["run_generation"], 2)
        self.assertEqual(run.valB[3][0]["metrics"]["terminal_reward"], 0.8)

    def test_duplicate_run_identity_rejected(self):
        self.segment("run1/telemetry", [1])
        self.segment("run2/telemetry", [1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            discover_runs(self.root)

    def test_lineage_excludes_superseded_future_validation(self):
        path = self.segment("run/telemetry", [1, 2, 3, 4])
        write_json(path / "lineage.json", {"lineage": [{"from_step": 0, "generation": 0},
                                                         {"from_step": 2, "generation": 1}]})
        write_rows(path / "episodes/trajectories_val.jsonl", [validation(2, 0), validation(3, 0), validation(4, 1)])
        run = load_run([path])
        self.assertEqual(set(run.val), {2, 4})
        self.assertTrue(any("superseded by lineage" in w for w in run.warnings))

    def test_missing_timing_not_imputed(self):
        path = self.segment("run/telemetry", [1, 3])
        run = load_run([path])
        self.assertEqual(time_series(run), {1: 1.0, 3: 2.0})
        self.assertTrue(any("Incomplete recorded training time" in w for w in run.warnings))

    def test_validation_denominators_and_distinct_success_threshold(self):
        rows = [validation(0, kind="answer", dx_score=0.9),
                validation(0, kind="corrupt", corruption_exposed=True, outcome_kind="defer_mismatch", terminal_reward=0.9),
                validation(0, kind="corrupt", corruption_exposed=False, outcome_kind="dx", dx_score=0),
                validation(0, kind="ook", outcome_kind="defer_ook")]
        summary = validation_summary(rows)
        self.assertEqual((summary["n"], summary["n_answer"], summary["n_exposed"], summary["n_ook"]), (4, 1, 1, 1))
        self.assertEqual(summary["dx_hit"], 1)
        self.assertEqual(summary["mm_recall"], 1)
        self.assertEqual(summary["won"], 0.5)
        self.assertAlmostEqual(summary["composite"], 0.5)
        self.assertTrue(math.isnan(validation_summary([])["composite"]))

    def test_terminal_reward_excludes_step_rewards_and_missing_terminal_values(self):
        rows = [{"metrics": {"terminal_reward": .8, "step_reward_sum": -.2}},
                {"metrics": {"terminal_reward": .2, "step_reward_sum": -.4}},
                {"metrics": {"step_reward_sum": -.1}},
                {"metrics": {"terminal_reward": None}}]
        summary = validation_summary(rows)
        self.assertAlmostEqual(summary["terminal_mean"], .5)
        self.assertEqual(summary["n_terminal"], 2)
        self.assertNotAlmostEqual(summary["terminal_mean"], summary["composite"])
        self.assertTrue(math.isnan(validation_summary([])["terminal_mean"]))


if __name__ == "__main__":
    unittest.main()
