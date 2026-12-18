import unittest
import numpy as np

from bridge import Reader, RATE, ALPHA, evaluate, next_bad, stream, interval
from learn import Association, WINDOW, initial


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.models = [initial(seed, 2) for seed in (1, 2)]
        self.weights = tuple(np.stack(x, axis=1).astype(float) for x in zip(*[
            (np.tanh(WINDOW @ c[:, :3] + c[:, 3:]), m, v[:, :, 0])
            for c, m, v in self.models]))
        self.rows = np.arange(2)

    def test_original_readout_and_moving_mean(self):
        reader = Reader(self.weights)
        fruit = np.arange(6).reshape(2, 3)
        door = np.array([[1, 1, 1, 0], [0, 1, 0, 1]], bool)
        for t in range(4):
            eat = self.rows if t < 3 else self.rows[:0]
            reader.observe(eat, ((fruit[eat] >> (2 - t)) & 1).astype(bool),
                           self.rows, door[:, t])
        for j, params in enumerate(self.models):
            for a in range(3):
                good = WINDOW[fruit[:, a]] > 0
                original = Association(params, good)
                original.hist[:, 0] = 2 * door - 1
                np.testing.assert_allclose(reader.predict_jam(self.rows)[:, j, a],
                                           1 - original.values()[:, 0], atol=1e-7)
        before = reader.z.copy()
        reader.observe(self.rows[:1], np.ones((1, 3), bool), self.rows[:0], door[:0, 0])
        np.testing.assert_array_equal(reader.z[1], before[1])
        for a in range(3):
            code = (2 * fruit[0, a] + 1) % 8
            expected = (1 - ALPHA) * before[0, :, a] + ALPHA * self.weights[0][0, :, code]
            np.testing.assert_allclose(reader.z[0, :, a], expected)

    def test_same_tick_cannot_affect_prediction(self):
        def sample(last):
            for t in range(5):
                yield (self.rows, np.full((2, 3), True if t < 4 else last),
                       self.rows, np.full(2, t < 3 or (last and t == 4)))
        count, jam, p, *_ = evaluate(self.weights, sample(False))
        other = evaluate(self.weights, sample(True))
        np.testing.assert_array_equal(count, 1)
        np.testing.assert_array_equal(jam, 1)
        np.testing.assert_array_equal(other[1], 0)
        np.testing.assert_array_equal(p, other[2])

    def test_stationary_and_interleaved(self):
        draws = (np.arange(3900) + .5) / 3900
        for mode in (True, False):
            rate = sum(w * next_bad(previous, mode, draws).mean()
                       for previous, w in ((True, RATE), (False, 1 - RATE)))
            self.assertAlmostEqual(rate, RATE)
        seen = set()
        for eat, good, attempt, opened in stream(16, 800):
            for row in range(16):
                seen.add((row in eat, row in attempt))
        self.assertEqual(len(seen), 4)

    def test_paired_ratio(self):
        self.assertEqual(interval(np.array([0., 1., 3.]), np.array([0, 2, 6])),
                         (.5, .5, .5))


if __name__ == "__main__":
    unittest.main()
