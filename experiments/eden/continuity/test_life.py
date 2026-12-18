"""Replay J and compare full state through pauses, isolation and reordering."""
from tempfile import TemporaryDirectory
import unittest

from life import ARMS, Life, N, Path, PURPOSE, Yard, np
from study import SAMPLE


def equal(a, b, row, tick):
    for name, x in vars(b).items():
        if name != "r" and not np.array_equal(getattr(a, name)[row], x):
            raise AssertionError(f"first mismatch: {tick=} {name=}")


class Continuity(unittest.TestCase):
    def test_original(self):
        for seed, ids in [(12301, [609]), (12908, SAMPLE)]:
            for arm in ARMS:
                p = Life(seed, arm, ids, mode="legacy", start=0)
                with np.load(PURPOSE / "results" / f"yard-{arm}-{seed}.npz") as z:
                    for key in ("before", "after", "last"):
                        x = p.run(14400)
                        np.testing.assert_array_equal(x[:, 0 if key == "before" else 20:], z[key][ids])
                equal(Yard.resume(seed, arm), p.yard, ids, 1440)

    def test_full_batch(self):
        # Unmodified J processes all 1024 rows, including those left out by K0.
        for arm in ARMS:
            y = Yard.resume(12301, arm)
            p = Life(12301, arm, [609], mode="legacy")
            for tick in (1440, 1920, 2400):
                expected = y.run(12301, tick, tick + 480)
                np.testing.assert_array_equal(p.run(14400)[:, 20:], expected[[609]])
                equal(y, p.yard, [609], tick + 480)

    def test_each_tick(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "pause.npz"
            for arm in ARMS:
                for model, mode in [("K0", "legacy"), ("K0", "solo"), ("K1", "solo")]:
                    batch = Life(12301, arm, [8, 609, 123, 44], model, mode)
                    single = batch.select([1])
                    pair = batch.select([1, 0])
                    held = False
                    for tick in range(1440, 2880):
                        expected = batch.run(30)[[1]]
                        actual = pair.run(30)[[0]]
                        if tick in (1449, 1461, 1920, 2421) or (not held and (single.yard.obj < 0).any()):
                            held |= (single.yard.obj < 0).any()
                            single.run(13)
                            single.save(path)
                            single = Life.load(path)
                            trace = single.run(17)
                        else:
                            trace = single.run(30)
                        if not np.array_equal(expected, actual) or not np.array_equal(expected, trace):
                            self.fail(f"first trace mismatch: {arm=} {model=} {mode=} {tick=}")
                        equal(batch.yard, single.yard, [1], tick)
                        equal(pair.yard, single.yard, [0], tick)
                    self.assertTrue(held)

    def test_mid_action_select(self):
        p = Life(12908, "change", SAMPLE, "K1")
        p.run(703)
        single = p.select(18)
        np.testing.assert_array_equal(p.run(400)[[18]], single.run(400))
        equal(p.yard, single.yard, [18], 1103)
        self.assertEqual(single.seconds, 43200 + 1103)
        self.assertEqual(single.yard.at.item(), 52800 + 1103)


if __name__ == "__main__":
    unittest.main()
