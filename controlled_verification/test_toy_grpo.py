"""CPU checks for the fixed-checkpoint, exact-expectation experiment."""
import unittest
import numpy as np

if __package__:
    from . import toy_grpo as toy
else:
    import toy_grpo as toy


class ToyGRPOTest(unittest.TestCase):
    def test_stable_rank_ties(self):
        # Keep reward multiset even when the majority receives zero.
        r = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]])
        np.testing.assert_array_equal(toy.reverse_ranks(r),
                                      [[1, 0, 0, 0], [0, 1, 0, 1], [1, 1, 1, 1]])

    def test_gradients_and_masks(self):
        for p in (20, 50, 80):
            nums = np.array([p, p, 100-p, 100-p])
            pi = nums/200
            a, r, _ = toy.enumerate_groups(pi, "flip", np.array([.2]))
            grad, raw = toy.policy_gradients(a, r, nums)
            adv = (r-r.mean(1, keepdims=True))/(r.std(1, ddof=1, keepdims=True)+1e-4)
            np.testing.assert_allclose(grad, adv[..., None]*(np.eye(4)[a]-pi), atol=1e-14)
            dtv, loo, capped = toy.selectors(raw)
            for j in range(4):
                ref = np.delete(grad, j, axis=1).mean(1)
                explicit = (grad[:, j]*ref).sum(1)
                np.testing.assert_array_equal(loo[~capped, j], explicit[~capped] >= -1e-12)
                dot = (grad[:, j]*grad.mean(1)).sum(1)
                np.testing.assert_array_equal(dtv[:, j], dot >= -1e-12)
            self.assertTrue(np.all(loo[capped].sum(1) == 1))
            self.assertTrue(dtv[~grad.any((1, 2))].all())
            # Independent finite-difference check of the clean logit gradient.
            eps = 1e-5*np.eye(4)
            fd = (toy.success(pi, eps)-toy.success(pi, -eps))/(2e-5)
            np.testing.assert_allclose(fd, pi*([1, 1, 0, 0]-pi[:2].sum()), atol=1e-10)

    def test_empty_loo_is_capped(self):
        # Vertices of a centered simplex have all-negative cross terms.
        raw = (4*np.eye(4, dtype=int)-1)[None, ...]
        dtv, loo, capped = toy.selectors(raw)
        self.assertTrue(capped[0] and dtv.all())
        np.testing.assert_array_equal(loo[0], [True, False, False, False])

    def test_exact_expectations(self):
        rates = np.array([0., .2, .5])
        flip = toy.experiment(50, "flip", rates)
        rank = toy.experiment(50, "rank", rates)
        for key in flip:
            np.testing.assert_allclose(flip[key][0], rank[key][0], atol=1e-13)
        np.testing.assert_allclose(flip["zero"][0], .125)
        np.testing.assert_allclose(rank["changed_group_rate"], np.tile(.875*rates[:, None], (1, 4)))
        np.testing.assert_allclose(flip["changed_group_rate"], np.tile(1-(1-rates[:, None])**4, (1, 4)))
        np.testing.assert_allclose(flip["gain"][1, :2], [.5246652, .5591312], atol=1e-7)
        np.testing.assert_allclose(rank["gain"][1, :2], [.5871272, .5480803], atol=1e-7)
        np.testing.assert_allclose(flip["projection"][-1], 0, atol=1e-13)
        self.assertTrue(np.all(rank["cancellation"][1, 1] < rank["cancellation"][1, 0]))


if __name__ == "__main__":
    unittest.main()
