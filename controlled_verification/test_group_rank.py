"""Regression tests for prompt-local filtering and the clean evaluation target."""
import importlib.util
import unittest

import numpy as np

from . import group_rank as group, toy_grpo as toy


class GroupRankTest(unittest.TestCase):
    def test_binary_matches_all_original_groups(self):
        pi = group.policies([.5]*4)
        actions, rewards, _ = toy.enumerate_groups(pi[0], "rank", np.array([.2]))
        g, raw = toy.policy_gradients(actions, rewards, np.full(4, 50))
        keep, loo, _ = toy.selectors(raw)
        for table, expected in zip(group.group_table(pi, group.EXACT), (g, keep, loo)):
            for prompt in table:
                np.testing.assert_allclose(prompt.reshape(expected.shape), expected, atol=1e-14)

    def test_local_scores(self):
        pi = group.policies([.2, .4, .6, .8])
        g, keep, loo = group.group_table(pi, group.SHAPED)
        for j in range(4):
            own = group.group_table(pi[j:j+1], group.SHAPED)
            for values, expected in zip((g, keep, loo), own):
                np.testing.assert_array_equal(values[j], expected[0])
        self.assertTrue(keep.any(-1).all() and loo.any(-1).all())
        refs = np.stack([np.delete(g, i, axis=-2).mean(-2) for i in range(4)], axis=-2)
        scores = (g*refs).sum(-1).round(12)
        expected = scores >= 0
        empty = ~expected.any(-1)
        expected[empty] = np.eye(4, dtype=bool)[scores[empty].argmax(-1)]
        np.testing.assert_array_equal(loo, expected)
        dot = (g*g.mean(-2, keepdims=True)).sum(-1)
        np.testing.assert_array_equal(keep, dot >= -1e-12)

    def test_population_gradient(self):
        for _, probs in group.SETTINGS.values():
            pi = group.policies(probs)
            eps = np.eye(4)*1e-5
            self.assertAlmostEqual(group.objective(pi, np.zeros(4)), .5)
            fd = (group.objective(pi, eps)-group.objective(pi, -eps))/2e-5
            np.testing.assert_allclose(group.target_gradient(pi), fd, atol=1e-10, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("my_example"), "training source unavailable")
    def test_shaped_reward_templates(self):
        from my_example import rewards
        fmt = "<reasoning>100</reasoning><answer>{}</answer>"
        responses = [fmt.format(100), "<answer>100</answer>", fmt.format(105), fmt.format(150)]
        scores = [func([""]*4, responses, answer=["100"]*4)
                  for func in (rewards.format_integrity_reward, rewards.numeric_relative_reward,
                               rewards.check_numbers)]
        np.testing.assert_array_equal(np.sum(scores, axis=0), group.SHAPED)
        np.testing.assert_array_equal(np.array(scores[-1]) > 0, group.EXACT)


if __name__ == "__main__":
    unittest.main()
