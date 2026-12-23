import unittest

import numpy as np

from COPOD.copod import MODELS, REVERSAL, SHIFT, CopodModel, evaluate, generate, rank


class ExperimentTests(unittest.TestCase):
    def test_paired_draws(self):
        sample = generate(0)
        self.assertEqual(sample.train.shape, (2000, 2))
        self.assertEqual(sample.normal.shape, (900, 2))
        self.assertEqual(sample.shifted.shape, (100, 2))
        self.assertFalse(np.shares_memory(sample.train, sample.normal))
        np.testing.assert_allclose(sample.shifted - 3, sample.reversed_pair * [1, -1])
        self.assertGreater(np.corrcoef(sample.shifted.T)[0, 1], 0.9)
        self.assertLess(np.corrcoef(sample.reversed_pair.T)[0, 1], -0.9)

    def test_seed_is_local_and_repeatable(self):
        np.testing.assert_array_equal(generate(7).train, generate(7).train)
        self.assertFalse(np.array_equal(generate(7).train, generate(8).train))

    def test_score_direction_and_shape(self):
        sample = generate(0)
        for case, count, scores in rank(sample, 0):
            self.assertEqual(set(scores), set(MODELS))
            for vector in scores.values():
                self.assertEqual(vector.shape, (len(sample.normal) + count,))
                self.assertTrue(np.isfinite(vector).all())
                if case == SHIFT:
                    self.assertGreater(vector[-count:].mean(), vector[:-count].mean())

    def test_metrics(self):
        rows = list(evaluate(0))
        self.assertEqual(len(rows), 6)
        keys = {(row["scenario"], row["model"]) for row in rows}
        self.assertEqual(keys, {(s, m) for s in (SHIFT, REVERSAL) for m in MODELS})
        for row in rows:
            for metric in ("average_precision", "roc_auc"):
                self.assertTrue(0 <= row[metric] <= 1)

    def test_legacy_adapter(self):
        sample = generate(0)
        model = CopodModel(sample.train, sample.normal)
        self.assertEqual(model.train().shape, (2000,))
        self.assertEqual(model.test().shape, (900,))
        self.assertEqual(model.predict(sample.shifted).shape, (100,))
