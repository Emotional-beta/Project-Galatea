import unittest
import numpy as np

if __package__:
    from . import effort as e
else:
    import effort as e


class EffortTest(unittest.TestCase):
    def test_food_is_paired_each_minute_and_independent_of_replay_action(self):
        for changing in (False, True):
            w, meals, log = e.childhood(35, 24, changing, steps=240)
            v, received, replay = e.childhood(35, 24, changing, meals, steps=240)
            np.testing.assert_array_equal(meals, received)
            self.assertEqual(set(meals.flat), {6, 12, 54})
            self.assertFalse(np.array_equal(w, v))
            self.assertEqual(log[0], replay[0])
            _, forced, _ = e.childhood(35, 24, changing, np.full_like(meals, 54), steps=240)
            self.assertTrue((forced == 54).all())

    def test_new_edition_only_after_120(self):
        first = e.childhood(41, 16, False, steps=240)
        second = e.childhood(41, 16, True, steps=240)
        np.testing.assert_array_equal(first[1][:120], second[1][:120])
        self.assertGreater(second[2][0], first[2][0])

    def test_no_preference_or_learning_from_zero_returns_at_zero_weights(self):
        result = e.adult(11, np.zeros((32, 2, 4)))
        np.testing.assert_allclose(result.sum(-1), 1)
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
        np.testing.assert_array_equal(result[:, 0, :, 0], result[:, 1, :, 1])

    def test_swapping_channels_separates_motor_from_agreement(self):
        w = np.zeros((2, 2, 4))
        w[0, 0, 0] = w[1, 0, 3] = 1
        for key in (0, 1):
            x = e.quality(np.full(2, key), np.full(2, 12), 24)
            a, _ = e.choose(w, np.full(2, .1), np.zeros(2, int), x, np.full(2, .5))
            self.assertEqual(a.tolist(), [0, key])


if __name__ == "__main__":
    unittest.main()
