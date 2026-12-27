"""Invariance tests using synthetic features only."""
import itertools
import unittest
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from imvfc import fit
from imvfc import solver
from imvfc.canonical import order_independent_centers


class TestIndependentStart(unittest.TestCase):
    def test_order_and_empty_slots(self):
        x = torch.tensor([[4., 0.], [4., 1.], [3., 1.], [3., 1.],
                          [7., 0.], [2., 7.]], dtype=torch.float64)
        config = solver.ObservedStructureConfig(
            n_clusters=4, device="cpu", dtype="float64", seed=0
        )
        groups = ([0, 0, 1, 2, 3, 3], [0, 0, 3, 3, 3, 3],
                  [2, 2, 2, 2, 2, 2], [0, 0, 1, 2, 3, 2])
        for assignments in groups:
            ids = torch.tensor(assignments)
            centers = [x[ids == i].mean(0) for i in torch.unique(ids)]
            centers.extend(x[:4 - len(centers)])
            # Use Python's tuple ordering as an independent reference.
            expected = torch.tensor(sorted(z.tolist() for z in centers),
                                    dtype=x.dtype)
            for order in itertools.permutations(range(4)):
                with self.subTest(ids=assignments, order=order):
                    renamed = torch.tensor(order)[ids]
                    with patch.object(solver, "_torch_kmeans", return_value=renamed):
                        actual = solver.initial_centers(x, 4, 0, config)
                    self.assertTrue(torch.equal(actual, expected))

    def test_invalid_centers(self):
        cases = (torch.tensor([[1., np.nan]]), torch.tensor([[np.inf]]),
                 torch.empty(2, 0), torch.zeros(4))
        for x in cases:
            with self.assertRaises(ValueError):
                order_independent_centers(x)

    def test_reverse_identifiers(self):
        generator = np.random.default_rng(0)
        mask = np.ones((42, 2), dtype=bool)
        mask[::4, 1] = False
        mask[2::4, 0] = False
        views = [generator.normal(size=(len(mask), k)) for k in (3, 7)]
        for j, x in enumerate(views):
            x[~mask[:, j]] = 0
        kmeans = solver._torch_kmeans

        def reverse(x, c, *args, **kwargs):
            return c - 1 - kmeans(x, c, *args, **kwargs)

        with threadpool_limits(limits=2):
            first = fit(views, mask, 4, strategy="independent_view")
            with patch.object(solver, "_torch_kmeans", reverse):
                second = fit(views, mask, 4, strategy="independent_view")
            np.testing.assert_array_equal(first.membership, second.membership)
            # Leave the public UCI example on the original shared path.
            default = fit(views, mask, 4)
            self.assertEqual(default.diagnostics["executed_strategy"], "shared_cluster")
            dual = fit(views, mask, 4, strategy="objective_dual")
            self.assertFalse(dual.diagnostics["labels_used_for_initialization_selection"])
            self.assertEqual(dual.diagnostics["executed_strategy"], "objective_dual")


if __name__ == "__main__":
    unittest.main()
