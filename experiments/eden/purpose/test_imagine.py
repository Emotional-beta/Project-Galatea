"""Focused invariants for the intervention and the saved individual traces."""
import unittest
import numpy as np
from imagine import ARMS, BEFORE, DIRECTIONS, RING, ROOT, SEEDS, distance, trial, success


class TestImagine(unittest.TestCase):
    def test_stop_and_unseen_knob(self):
        wiring = np.eye(3, dtype=np.int8)[None]
        target = np.array([[0, 0, 1]])
        keys, final, _ = trial(wiring, np.zeros_like(wiring), target)
        self.assertTrue((keys == -1).all())
        self.assertFalse((final == target).all())
        keys, _, _ = trial(wiring, wiring, target)
        self.assertEqual(keys[0, :2].tolist(), [4, -1])

    def test_resume_after_roll(self):
        wiring = np.diag(np.array([1, 1, -1], np.int8))[None]
        target = np.array([[0, 8, 5]])
        trace = trial(wiring, wiring, target)
        self.assertEqual(trace[2].tolist(), [[0, 8, 8]])
        self.assertTrue(success(trace, target)[0])
        habit = trial(wiring, wiring, target, changed=False)[0]
        self.assertFalse(success(trial(wiring, wiring, target, script=habit), target)[0])

    def test_individual_records(self):
        with np.load(ROOT / "results/imagine.npz") as z:
            np.testing.assert_array_equal(z["seeds"], SEEDS)
            for arm in ARMS:
                def read(key):
                    return z[arm + "_" + key]
                w, keys = read("wiring"), read("play")
                b, r = np.indices(keys.shape[:2])
                self.assertEqual(b.shape, (16, 1024))
                # Replay from physical actions alone, including the scheduled rewiring.
                def positions(actions, rotate):
                    j = actions // 2
                    if rotate:
                        j[..., BEFORE:] -= 1
                    delta = w[b[..., None], r[..., None], j % 3] * DIRECTIONS[actions % 2, None]
                    delta[actions == -1] = 0
                    return delta.cumsum(-2) % RING
                history = positions(keys, False)
                target = read("target")
                np.testing.assert_array_equal(target, history[b, r, read("frame")])
                np.testing.assert_array_equal(read("alternate"), history[b, r, read("other")])
                actions = read("adapt")
                original = read("original")
                actual = positions(actions, True)
                np.testing.assert_array_equal(actual[..., -1, :], read("final"))
                np.testing.assert_array_equal(actual[..., BEFORE - 1, :], read("meal"))
                np.testing.assert_array_equal(actions[..., :BEFORE], original[..., :BEFORE])
                np.testing.assert_array_equal(distance(target, 0) > BEFORE, read("eligible"))
                won = read("eligible") & read("adapt_ok")
                self.assertTrue((actions[won] != original[won]).any(-1).all())
                self.assertTrue((actual[won][:, -1] == target[won]).all())
                self.assertTrue((actions[won][:, -1] == -1).all())
                if arm != "stable":
                    self.assertTrue((keys != z["stable_play"]).any())


if __name__ == "__main__":
    unittest.main()
