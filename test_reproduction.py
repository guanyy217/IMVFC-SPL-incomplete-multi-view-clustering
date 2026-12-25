"""Small offline invariants. The full integration test is python reproduce.py."""

import json
import unittest

import numpy as np
from evaluation import evaluate_labels
from imvfc import fit
from imvfc.stream import KMeansStream
from imvfc.transfer import readout
from reproduce import DATA, RATES, load_case, summarize
from scipy.sparse import csr_matrix


class TestReproduction(unittest.TestCase):
    def test_data(self):
        spec = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
        for rate in RATES:
            for seed in range(5):
                views, mask = load_case(rate, seed, spec)
                self.assertEqual(len(views), 3)
                self.assertEqual((~mask.all(1)).sum(), int(rate * 2000))

    def test_stream(self):
        a, b = KMeansStream(0).words(1)
        self.assertEqual((int(a[0]), int(b[0])), (0x6627E8D5, 0xE169C58D))

    def test_hidden_rows_rejected(self):
        x = np.ones((3, 2))
        with self.assertRaisesRegex(ValueError, "hidden features"):
            fit([x, x], np.array([[1, 0], [1, 1], [1, 1]], dtype=bool), 2)

    def test_permuted_labels(self):
        scores = evaluate_labels([0, 0, 1, 1], [1, 1, 0, 0])
        np.testing.assert_allclose(list(scores.values()), 1.0)

    def test_transfer_conserves_mass(self):
        p = csr_matrix([[0.0, 0.8, 0.2], [0.6, 0.0, 0.4], [0.0, 1.0, 0.0]])
        u = np.array([[1.0, 0.0], [0.3, 0.7], [0.0, 1.0]])
        z = readout(p, u)
        np.testing.assert_allclose(z.sum(0), u.sum(0))
        np.testing.assert_allclose(z.sum(1), 1.0)
        self.assertFalse(np.allclose(u, z))

    def test_no_partial_or_duplicate_folds(self):
        for seeds in ([0, 1, 2, 3], [0, 1, 1, 3, 4]):
            with self.assertRaisesRegex(ValueError, "each mask"):
                summarize([dict(rate=0.1, mask_seed=s) for s in seeds], (0.1,))


if __name__ == "__main__":
    unittest.main()
