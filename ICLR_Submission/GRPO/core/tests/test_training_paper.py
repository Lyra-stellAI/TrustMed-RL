"""Renderer regression checks: truthful time-series transforms and artifact coverage."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

repo_tools = Path(__file__).resolve().parents[2] / "tools"
if repo_tools.is_dir():
    sys.path.insert(0, str(repo_tools))
from training_paper import Paper, segments, smooth, mean_ci95, aggregate_series, aggregate_segments, RUN_COLORS, Y_LIMITS, group_size_distribution, aggregate_group_distributions, metric, DEFAULT_GROUP_STEPS
from training_paper_data import PaperRun

HERE = Path(__file__).resolve().parent


def run_fixture(seed=1, algo='gigpo'):
    r = PaperRun(f'{algo} s{seed}', algo, seed)
    r.phases = [dict(start=1, end=4, name='P1', caps={}),
                dict(start=5, end=10, name='P2', caps={})]
    r.knobs = {'ALGO': algo, 'SEED_IDX': str(seed), 'SFT_CKPT': 'fixture'}
    for step in range(1, 11):
        if seed == 2 and step == 6:
            continue
        r.metrics[step] = {
            'step': step, 'episode/success_rate': .2 + step / 100,
            'episode/reward/mean': .1 + step / 100,
            'actor/entropy_loss': 1 + step / 100,
            'actor/ppo_kl': .001 + step / 100000,
            'actor/kl_loss': .01 + step / 1000,
            'actor/pg_clipfrac': .002,
            'actor/grad_norm_preclip': 1.2,
            'actor/grad_norm_postclip': .9,
            'actor/step_skipped_nonfinite': 0,
            'timing_s/gen': 5.0, 'timing_s/old_log_prob': 1.0,
            'timing_s/ref': 1.0, 'timing_s/update_actor': 3.0,
            'timing_s/adv': .02 * step, 'timing_s/step': 10.0 * step,
        }
        r.monitor[step] = {'step': step, 'behaviour': {
            'episodes': 2, 'terminal_mean': .3 + .01 * seed + .001 * step,
            'record_return': .3 - .01 * seed}, 'credit': {
            'AS_nonzero_share': .55 + seed / 20,
            'anchor_groups_distinct': 100, 'anchor_groups_collided': 30 + 5 * seed,
        }}
        r.groups[step] = {'n_rows': 20,
                          'step_groups': {'distinct': 9, 'sizes': {'1': 5, '2': 3, '9': 1}},
                          'nonpadding_credit': {'total_rows': 20, 'pad_rows': 2, 'nonpadding_rows': 18},
                          'nonpadding_advantages': {'rows': 18, 'padding_rows_removed': 2,
                                                    'mean_abs_as': .1 * seed, 'mean_abs_ae': .2 * seed,
                                                    'mean_as': -.01 * seed, 'mean_ae': .02 * seed}}
    # Independent monitor data can exist when the trainer's metrics are absent.
    if seed == 2:
        r.monitor[6] = {'step': 6, 'behaviour': {
            'episodes': 2, 'terminal_mean': .326, 'record_return': .28}}
    rows = [
        {'meta': {'pmcid': 'a', 'task_kind': 'answer'},
         'metrics': {'outcome_kind': 'dx', 'dx_score': 1.0,
                     'terminal_reward': 1.0, 'step_reward_sum': -.1}},
        {'meta': {'pmcid': 'b', 'task_kind': 'answer'},
         'metrics': {'outcome_kind': 'defer_ook', 'terminal_reward': 0.0}},
        {'meta': {'pmcid': 'a', 'task_kind': 'corrupt'},
         'metrics': {'outcome_kind': 'defer_mismatch', 'corruption_exposed': True,
                     'terminal_reward': .5}},
        {'meta': {'pmcid': 'c', 'task_kind': 'ook'},
         'metrics': {'outcome_kind': 'defer_ook', 'terminal_reward': .2}},
    ]
    r.val = {0: rows, 10: rows}
    r.valB = {0: rows, 10: rows}
    return r


class SmoothingTests(unittest.TestCase):
    def test_source_join_resets_smoothing_even_within_one_phase(self):
        r = run_fixture()
        r.breaks = [3]
        values = {1: 1., 2: 2., 3: 30., 4: 40.}
        self.assertEqual(smooth(r, values, 8), {1: 1., 2: 1.5, 3: 30., 4: 35.})
        self.assertEqual(segments(r, values), [[1, 2, 3, 4]])

    def test_trailing_mean_restarts_at_phase_and_missing_update(self):
        r = run_fixture()
        values = {1: 1., 2: 2., 3: 3., 4: 4., 5: 100., 7: 7., 8: 8.}
        original = dict(values)
        out = smooth(r, values, window=3)
        self.assertEqual(out, {1: 1., 2: 1.5, 3: 2., 4: 3., 5: 100., 7: 7., 8: 7.5})
        self.assertEqual(values, original)
        self.assertEqual(set(out), set(values))

    def test_lines_connect_available_values_across_phase_and_missing_update(self):
        r = run_fixture()
        self.assertEqual(segments(r, {1: 1, 2: 2, 4: 4, 5: 5, 7: 7, 8: 8}),
                         [[1, 2, 4, 5, 7, 8]])

    def test_unsorted_input_is_chronological_and_window_one_is_identity(self):
        r = run_fixture()
        values = {8: 8., 3: 3., 2: 2., 1: 1.}
        out = smooth(r, values, window=1)
        self.assertEqual(list(out), [1, 2, 3, 8])
        self.assertEqual(out, values)


class ConfidenceIntervalTests(unittest.TestCase):
    def test_three_run_t_interval_uses_runs_and_preserves_unbounded_limits(self):
        summary = mean_ci95([1., 2., 3.])
        self.assertEqual(summary['mean'], 2.)
        self.assertEqual(summary['std'], 1.)
        self.assertEqual(summary['n'], 3)
        self.assertEqual(summary['df'], 2)
        self.assertAlmostEqual(summary['t_critical'], 4.302652729749, places=10)
        self.assertAlmostEqual(summary['ci_high'] - 2., 2.484137711719, places=9)
        self.assertLess(summary['ci_low'], 0)  # no cosmetic clipping

    def test_smoothing_precedes_aggregation_and_partial_coverage_stays_missing(self):
        runs = [run_fixture(i) for i in (1, 2, 3)]
        runs[2].breaks = [3]
        values = [{1: 0., 2: 2., 3: 4., 4: 6.},
                  {1: 2., 3: 6., 4: 8.},
                  {1: 4., 2: 6., 3: 80., 4: 100.}]
        prepared, summary = aggregate_series(runs, values, 2)
        self.assertEqual([series[3] for series in prepared], [3., 6., 80.])
        self.assertEqual(set(summary), {1, 3, 4})
        self.assertAlmostEqual(summary[3]['mean'], 89/3)
        self.assertEqual(summary[3]['n'], 3)

    def test_aggregate_paths_connect_without_adding_missing_estimates(self):
        runs = [run_fixture(i) for i in (1, 2, 3)]
        runs[2].breaks = [3]
        self.assertEqual(aggregate_segments(runs, dict.fromkeys([1, 2, 3, 4, 5, 7, 8])),
                         [[1, 2, 3, 4, 5, 7, 8]])

    def test_single_run_has_no_ci_and_two_runs_use_df_one(self):
        self.assertIsNone(mean_ci95([2.])['ci_low'])
        self.assertAlmostEqual(mean_ci95([1., 3.])['ci_high'], 14.706204736175, places=9)
        with self.assertRaises(ValueError):
            mean_ci95([1., float('nan'), 3.])


class TerminalRewardTests(unittest.TestCase):
    def test_terminal_reward_uses_monitor_and_survives_missing_trainer_metrics(self):
        run = run_fixture(seed=2)
        self.assertNotIn(6, run.metrics)
        values = metric(run, 'terminal_reward')
        self.assertAlmostEqual(values[6], .326)
        self.assertAlmostEqual(values[1], .321)
        self.assertNotAlmostEqual(values[1], run.metrics[1]['episode/reward/mean'])
        self.assertNotAlmostEqual(values[1], run.monitor[1]['behaviour']['record_return'])
        del run.monitor[1]['behaviour']['terminal_mean']
        self.assertNotIn(1, metric(run, 'terminal_reward'))

    def test_requested_default_distribution_checkpoints(self):
        self.assertEqual(DEFAULT_GROUP_STEPS, (10, 75, 140, 256))


class RendererArtifactTests(unittest.TestCase):
    def test_three_main_and_three_optional_figures_export_raw_and_display_data(self):
        runs = [run_fixture(seed, algo) for algo in ('gigpo', 'grpo') for seed in (1, 2, 3)]
        runs[0].source_segments = [{"display_start": 1, "display_end": 10,
                                    "source_start": 1, "source_end": 10,
                                    "source_paths": [Path("fixture/telemetry")]}]
        with tempfile.TemporaryDirectory(prefix='renderer_test_', dir=HERE) as tmp, \
                patch.dict(Y_LIMITS['main_01_learning'], {'a': (24, 29)}):
            p = Paper(runs, Path(tmp), 3, group_steps=(2, 5, 10))
            layouts = []
            original_save = p.save

            def inspect_save(fig, stem, *args, **kwargs):
                layouts.append((stem, len(fig.axes)))
                from matplotlib.container import ErrorbarContainer, BarContainer
                for ax in fig.axes:
                    self.assertEqual(len(ax.collections), 0)  # no confidence ribbons
                    self.assertFalse(any(isinstance(c, ErrorbarContainer) for c in ax.containers))
                    self.assertTrue(all(c.errorbar is None for c in ax.containers if isinstance(c, BarContainer)))
                if stem == 'main_02_step_credit':
                    for ax in fig.axes[:2]:
                        self.assertEqual(len(ax.lines), 1)  # three-seed mean only
                        self.assertEqual(list(ax.lines[0].get_xdata()), [1, 2, 3, 4, 5, 7, 8, 9, 10])
                    bars = [c for c in fig.axes[2].containers if hasattr(c, 'patches')]
                    self.assertEqual([len(c) for c in bars], [11, 11, 11])
                if stem != 'main_02_step_credit':
                    colors = {c for palette in RUN_COLORS.values() for c in palette.values()}
                    for index, ax in enumerate(fig.axes):
                        lines = [line for line in ax.lines if line.get_color() in colors]
                        self.assertTrue(lines)
                        self.assertTrue(all(line.get_linestyle() == '-' for line in lines))
                        self.assertTrue(all(line.get_marker() in (None, 'None', '') for line in lines))
                        expected_lines = 2 if stem.startswith('main_') else 6
                        self.assertEqual(len(lines), expected_lines)
                        if stem.startswith('main_'):
                            for line in lines:
                                expected_steps = list(range(1, 11)) if stem == 'main_01_learning' and index == 1 else [1, 2, 3, 4, 5, 7, 8, 9, 10]
                                self.assertEqual(list(line.get_xdata()), expected_steps)
                return original_save(fig, stem, *args, **kwargs)

            with patch.object(p, 'save', side_effect=inspect_save):
                for fn in (p.learning, p.credit, p.stability):
                    fn()
                self.assertEqual(len(p.written), 3)
                p.validation('val')
                p.validation('valB')
                p.comparisons()
            p.export()
            manifest = json.loads((Path(tmp) / 'manifest.json').read_text())
            self.assertEqual(manifest['main_figure_count'], 3)
            self.assertEqual(len(manifest['figures']), 6)
            self.assertEqual([n for _, n in layouts], [2, 3, 2, 6, 6, 6])
            self.assertEqual(len(manifest['axis_limits']), 25)
            self.assertNotIn('training_advantages', manifest)
            first_axis = manifest['axis_limits'][0]
            self.assertEqual((first_axis['y_min'], first_axis['y_max']), (24., 29.))
            self.assertEqual(first_axis['mode'], 'manual')
            self.assertTrue(first_axis['clips_plotted_extent'])
            self.assertIn('zoomed views', (Path(tmp) / 'captions.md').read_text())
            self.assertEqual(manifest['step_credit']['seeds'], [1, 2, 3])
            self.assertFalse(manifest['uncertainty']['shown'])
            self.assertFalse(manifest['uncertainty']['error_bars'])
            self.assertEqual(manifest['line_width_pt'], .95)
            self.assertFalse(any('cost' in stem for stem in manifest['figures']))
            self.assertFalse((Path(tmp) / 'main_02_credit_cost.pdf').exists())
            self.assertNotIn('warm', (Path(tmp) / 'main_01_learning.svg').read_text().lower())
            self.assertNotIn('Seed 1', (Path(tmp) / 'main_01_learning.svg').read_text())
            with (Path(tmp) / 'main_01_learning_summary.csv').open(newline='') as f:
                summaries = list(csv.DictReader(f))
            self.assertEqual(len(summaries), 38)
            self.assertEqual({r['algorithm'] for r in summaries}, {'GiGPO', 'GRPO'})
            self.assertTrue(all(int(r['n']) == 3 for r in summaries))
            self.assertEqual({r['panel_metric'] for r in summaries}, {'episode/success_rate', 'terminal_reward'})
            terminal = [r for r in summaries if r['panel_metric'] == 'terminal_reward']
            self.assertEqual(len(terminal), 20)
            self.assertAlmostEqual(float(next(r['mean'] for r in terminal if r['step'] == '1')), .321)
            self.assertFalse(any(r['panel_metric'] in ('mean_abs_as', 'mean_abs_ae') for r in summaries))
            self.assertFalse((Path(tmp) / 'main_01_learning_step_reward_sources.csv').exists())
            self.assertFalse((Path(tmp) / 'main_01_learning_advantage_sources.csv').exists())
            with (Path(tmp) / 'main_03_optimization_summary.csv').open(newline='') as f:
                optimization = list(csv.DictReader(f))
            self.assertEqual(len(optimization), 36)
            self.assertEqual({r['algorithm'] for r in optimization}, {'GiGPO', 'GRPO'})
            self.assertEqual({r['unit'] for r in optimization if r['panel_metric'] == 'actor/ppo_kl'}, {'native x 1000'})
            with (Path(tmp) / 'main_02_step_credit.csv').open(newline='') as f:
                credit = list(csv.DictReader(f))
                self.assertEqual({row['run'] for row in credit}, {'gigpo s1', 'gigpo s2', 'gigpo s3'})
                self.assertEqual({row['panel_metric'] for row in credit}, {'AS_nonzero_share', 'shared_anchor_group_fraction'})
                self.assertEqual(len(credit), 58)
            with (Path(tmp) / 'main_02_step_credit_summary.csv').open(newline='') as f:
                summaries = list(csv.DictReader(f))
                self.assertEqual(len(summaries), 18)
                self.assertTrue(all(int(row['n']) == 3 for row in summaries))
                for row in summaries:
                    expected = 65 if row['panel_metric'] == 'AS_nonzero_share' else 40
                    self.assertAlmostEqual(float(row['mean']), expected)
                    self.assertLess(float(row['ci_low']), expected)
                    self.assertGreater(float(row['ci_high']), expected)
            with (Path(tmp) / 'main_02_step_credit_group_sizes.csv').open(newline='') as f:
                distribution = list(csv.DictReader(f))
                self.assertEqual(len(distribution), 99)
                self.assertEqual({row['step'] for row in distribution}, {'2', '5', '10'})
                self.assertEqual({row['run'] for row in distribution}, {'gigpo s1', 'gigpo s2', 'gigpo s3'})
                for step in ('2', '5', '10'):
                    for run in ('gigpo s1', 'gigpo s2', 'gigpo s3'):
                        self.assertAlmostEqual(sum(float(row['percentage']) for row in distribution
                                                   if row['step'] == step and row['run'] == run), 100)
            with (Path(tmp) / 'main_02_step_credit_group_sizes_summary.csv').open(newline='') as f:
                summaries = list(csv.DictReader(f))
                self.assertEqual(len(summaries), 33)
                self.assertTrue(all(int(row['n']) == 3 for row in summaries))
                for step in ('2', '5', '10'):
                    self.assertAlmostEqual(sum(float(row['mean']) for row in summaries if row['step'] == step), 100)
            for stem in manifest['figures']:
                svg = (Path(tmp) / f'{stem}.svg').read_text(encoding='utf-8')
                self.assertNotIn('95%', svg)
                self.assertNotIn('Episode reward', svg)
                self.assertNotIn('Episode return', svg)
                for extension in ('pdf', 'svg', 'png', 'csv'):
                    f = Path(tmp) / f'{stem}.{extension}'
                    self.assertTrue(f.exists(), f)
                    self.assertGreater(f.stat().st_size, 50)
            with (Path(tmp) / 'main_01_learning.csv').open(newline='') as f:
                rows = list(csv.DictReader(f))
            a = {int(r['step']): r for r in rows
                 if r['run'] == 'gigpo s2' and r['panel_metric'] == 'episode/success_rate'}
            self.assertNotIn(6, a)
            self.assertAlmostEqual(float(a[5]['value']), 25.)
            self.assertAlmostEqual(float(a[5]['display_value']), 25.)  # phase reset
            self.assertAlmostEqual(float(a[7]['display_value']), 27.)  # gap reset
            self.assertIn('source_update', a[5])
            terminal_rows = [r for r in rows if r['panel_metric'] == 'terminal_reward']
            self.assertTrue(all(r['source_field'] == 'monitor_steps.jsonl:behaviour.terminal_mean' for r in terminal_rows))
            for split in ('A', 'B'):
                with (Path(tmp) / f'appendix_0{1 if split == "A" else 2}_validation_{split}.csv').open(newline='') as f:
                    vals = list(csv.DictReader(f))
                false_exits = [float(r['value']) for r in vals if r['panel_metric'] == 'over_abstain']
                self.assertEqual(len(false_exits), 12)
                terminal_vals = [float(r['value']) for r in vals if r['panel_metric'] == 'terminal_mean']
                self.assertEqual(len(terminal_vals), 12)
                for value in terminal_vals:
                    self.assertAlmostEqual(value, .425)  # terminal sum 1.7 / 4, excluding -.1 step reward
                for value in false_exits:
                    self.assertAlmostEqual(value, 100/3)


class GroupDistributionTests(unittest.TestCase):
    def test_three_seeds_have_equal_weight_despite_different_group_counts(self):
        runs = [run_fixture(i) for i in (1, 2, 3)]
        for run, singles, pairs in zip(runs, (1, 20, 3), (1, 0, 7)):
            n_rows = singles + 2 * pairs
            run.groups[2] = {'n_rows': n_rows,
                             'step_groups': {'distinct': singles + pairs, 'sizes': {'1': singles, '2': pairs}},
                             'nonpadding_credit': {'total_rows': n_rows, 'pad_rows': 0, 'nonpadding_rows': n_rows}}
        raw, summary = aggregate_group_distributions(runs, [2])
        self.assertEqual(len(raw), 33)
        self.assertEqual(len(summary), 11)
        self.assertAlmostEqual(summary[0]['mean'], 60.)  # (50 + 100 + 30) / 3
        self.assertNotAlmostEqual(summary[0]['mean'], 100 * 24 / 32)  # not pooled
        expected = mean_ci95([50., 100., 30.])
        for key in ('mean', 'ci_low', 'ci_high', 'n'):
            self.assertEqual(summary[0][key], expected[key])
        del runs[2].groups[2]
        with self.assertRaisesRegex(ValueError, 'required'):
            aggregate_group_distributions(runs, [2])

    def test_group_weighted_denominator_excludes_padding_and_preserves_original_counts(self):
        r = run_fixture()
        rows = group_size_distribution(r, 2)
        self.assertEqual(rows[0]['group_count'], 3)
        self.assertEqual(rows[0]['total_groups'], 7)
        self.assertAlmostEqual(rows[0]['percentage'], 100 * 3 / 7)
        self.assertEqual(rows[0]['padding_groups_removed'], 2)
        self.assertEqual(r.groups[2]['step_groups']['sizes']['1'], 5)
        self.assertAlmostEqual(sum(row['percentage'] for row in rows), 100)

    def test_tail_bins_include_all_groups_and_missing_snapshots_fail(self):
        r = run_fixture()
        r.groups[2] = {'n_rows': 109, 'step_groups': {'distinct': 3, 'sizes': {'10': 1, '49': 1, '50': 1}},
                       'nonpadding_credit': {'total_rows': 109, 'pad_rows': 0, 'nonpadding_rows': 109}}
        rows = group_size_distribution(r, 2)
        self.assertEqual([row['group_count'] for row in rows[-2:]], [2, 1])
        with self.assertRaisesRegex(ValueError, 'required'):
            group_size_distribution(r, 11)
        r.groups[2]['step_groups']['distinct'] = 4
        with self.assertRaisesRegex(ValueError, 'reconcile'):
            group_size_distribution(r, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
