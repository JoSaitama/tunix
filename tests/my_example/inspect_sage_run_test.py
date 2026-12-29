"""Checks for read-only SAGE diagnostic extraction and decision invariants."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    'inspect_sage_run', ROOT / 'my_example/rebuttal/inspect_sage_run.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def record():
    return dict(method='sage', edit='flip', ema_beta=.5, frequency=1,
                budget='fraction', quota_policy='batch_nearest_even', configured_fraction=.5,
                sage_enabled=True, sage_ema_step=1, sage_quota=2, sage_count=2,
                sage_cumulative_fraction=.5, valid=[True]*4, weights=[-1, 1, -1, 1],
                selected_indices=[0, 2], scores=[-3., 1., -1., 2.],
                sage_raw_mean_norm=1., sage_reference_norm=2., sage_nonfinite_scores=0)


class InspectSageRunTest(unittest.TestCase):
    def test_valid_decisions_and_cosine(self):
        result = audit.summarize_decisions([record()])
        self.assertEqual(result['invariant_violation_count'], 0)
        self.assertEqual(result['actual_edit_fraction'], .5)
        self.assertEqual(result['most_opposed_batches'][0]['raw_mean_reference_cosine'], -.125)

    def test_score_objective_and_mixed_runs(self):
        first = dict(record(), score_objective='policy', edit_application='full')
        second = dict(first, sage_ema_step=2, score_objective='total')
        result = audit.summarize_decisions([first, second])
        self.assertEqual(result['configuration']['score_objective'], 'policy')
        self.assertIn('method/configuration changed', str(result['first_violations']))

    def test_group_reference_does_not_imply_batch_cosine(self):
        result = audit.summarize_decisions([dict(record(), ema_type='group')])
        self.assertEqual(result['configuration']['ema_type'], 'group')
        self.assertEqual(result['most_opposed_batches'], [])

    def test_wrong_ema_weight_and_ranking_are_reported(self):
        row = record()
        row.update(sage_ema_step=2, weights=[1]*4, selected_indices=[0, 1])
        result = audit.summarize_decisions([row])
        messages = str(result['first_violations'])
        for text in ('EMA step', 'weight/sign mismatch', 'ranking mismatch'):
            self.assertIn(text, messages)

    def test_inactive_step_keeps_ema_progression(self):
        first = record()
        first['frequency'] = 2
        second = copy.deepcopy(first)
        second.update(sage_enabled=False, sage_ema_step=2, sage_quota=0,
                      sage_count=0, selected_indices=[], weights=[1]*4, scores=None,
                      sage_cumulative_fraction=.25)
        self.assertEqual(audit.summarize_decisions([first, second])['invariant_violation_count'], 0)

    def test_complete_run_metadata_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            results = run / 'results'
            results.mkdir()
            (run / 'nohup.log').write_text('Reward rank reversal enabled: fraction=0.2 seed=42\nTraining complete.\n')
            (results / 'sage__decisions.jsonl').write_text(json.dumps(record())+'\n')
            (results / 'sage__global_eval_rewards_sum.csv').write_text('step,value\n0,-1\n32,2\n')
            report = audit.inspect(run)
            self.assertTrue(report['training_complete'])
            self.assertIn('fraction=0.2 seed=42', report['metadata'][0])
            self.assertEqual(report['validation_reward']['sage__global_eval_rewards_sum.csv'], [[0,-1.],[32,2.]])
            self.assertEqual(report['decisions']['sage__decisions.jsonl']['observed_updates'], 1)


if __name__ == '__main__':
    unittest.main()
