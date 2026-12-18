import unittest
from unittest.mock import patch

if __package__:
    from . import rotation as r
else:
    import rotation as r

np = r.np


class RotationTest(unittest.TestCase):
    def test_no_oracle_when_both_lamps_agree(self):
        with patch.object(r, "lamps", side_effect=lambda key, answer, noise:
                          np.repeat(answer[..., None], 2, axis=-1)):
            hits = r.demonstrate(np.array([0, 1]), r.e.stream(1, 0))
        np.testing.assert_array_equal(hits, np.full((2, 2), r.DEMOS))
        self.assertEqual(np.unique(r.agreement(hits, r.DEMOS)).size, 1)

    def test_first_hour_identical_and_replay_meals_exact(self):
        for changing in (False, True):
            a = r.childhood(55, 32, changing, False, steps=180)
            b = r.childhood(55, 32, changing, True, steps=180)
            np.testing.assert_array_equal(a[1][:60], b[1][:60])
            self.assertTrue((a[2] != b[2]).any())
            for rotate, (w, meals, key) in enumerate((a, b)):
                v, paired, last = r.childhood(55, 32, changing, rotate, meals, steps=180)
                np.testing.assert_array_equal(paired, meals)
                np.testing.assert_array_equal(last, key)
                self.assertTrue((w != v).any())

    def test_hidden_answer_only_observes_opening_demos(self):
        w = np.zeros((32, 2, 4))
        w[:, 0, 3] = 2
        with patch.object(r, "lamps", wraps=r.lamps) as lights, patch.object(r.e, "WINDOWS", ((0, 1),)):
            y = r.adult(55, w, np.zeros(32, int), False)
            self.assertEqual(lights.call_count, 1)
        np.testing.assert_allclose(y.sum(-1), 1)
        self.assertTrue((y[0, :, 0, 0] > .95).all())


if __name__ == "__main__":
    unittest.main()

