"""Checks for physical invariants, information flow and paired scoring."""
import unittest

import numpy as np

from diagnosis import (PLANS, TEST_PER_CLASS, batch, ceiling, device, effects,
                       fit, predict)


class Diagnosis(unittest.TestCase):
    def test_worlds(self):
        kinds = np.arange(3)[:, None]
        states = np.array([[True, False, False, True]] * 3)
        for observed in device(kinds, states):
            np.testing.assert_array_equal(observed, states)
        np.testing.assert_array_equal(effects(np.arange(3)), [[1, 0], [0, 1], [0, 0]])

    def test_limits(self):
        for plan, clean, noisy in [((), 1/3, 1/3), ((0,), 2/3, .6),
                                   ((1,), 2/3, .6), ((0, 1), 1, .84),
                                   ((0, 1) * 3, 1, .960336)]:
            self.assertAlmostEqual(ceiling(plan, 0), clean)
            self.assertAlmostEqual(ceiling(plan, .1), noisy)
            self.assertAlmostEqual(ceiling(plan, .5), 1/3)

    def test_personal_labels(self):
        # Two learners receive different names for the same three signatures.
        labels = np.array([[0, 1, 2], [2, 0, 1]])
        readings = np.repeat(effects(np.arange(3))[None], 2, axis=0)
        rates = fit(labels, readings)
        for i in range(3):
            answer = predict(rates, "both", lambda t, a: readings[:, i, t],
                             None, np.zeros((2, 3)))
            np.testing.assert_array_equal(answer, labels[:, i])

    def test_matching_and_scores(self):
        matrices = batch(12301, 80)
        self.assertEqual(set(matrices), set(PLANS))
        for name, m in matrices.items():
            np.testing.assert_array_equal(m.sum(axis=1), np.full(3, 80 * TEST_PER_CLASS))
        for name, left, right in (("observe", 0, 1), ("observe", 0, 2),
                                  ("light", 1, 2), ("prop", 0, 2)):
            np.testing.assert_array_equal(matrices[name][left], matrices[name][right])
        for name, expected in [("both", .84), ("balanced6", .960336)]:
            m = matrices[name]
            self.assertAlmostEqual(m.trace() / m.sum(), expected, delta=.025)


if __name__ == "__main__":
    unittest.main()
