"""Small recorded streams, independent of the H life archives."""
import unittest
from copy import deepcopy
import glimpse_replay as g
from glimpse_replay import np, eq, net


class Replay(unittest.TestCase):
    def test_windows(self):
        rhythm = np.array([[0, 1, 0, 1]])
        dim = np.ones((1, 96), bool)
        for r, pattern in enumerate(rhythm[0]):
            dim[0, 24*r+g.RHYTHMS[pattern]] = False
        near = np.zeros_like(dim)
        near[0, 9] = True
        dim[0, 9] = False
        awake = np.ones_like(dim)
        awake[0, 27] = False
        truth = np.zeros_like(dim, dtype=int)
        truth[0, 55] = 1
        data = g.classify(dict(dim=dim, near=near, awake=awake, truth=truth), rhythm)
        eq(data["exact"], [[False, False, True, True]])
        eq(data["same"], [[False, False, False, True]])
        eq(data["nseen"], [[4, 3, 4, 4]])
        eq(data["seen_after"], [[True, False, False, False]])
        eq(data["four"][0, 2], [0, 0, 1, 0])
        dim[0, 56] = True
        with self.assertRaises(AssertionError):
            g.classify(dict(dim=dim, near=near, awake=awake, truth=truth), rhythm)

    def test_alternate_matches_independent_stream(self):
        rng = np.random.default_rng(72)
        state = net.empty(2, [7, 9])
        state["v"][:] = rng.normal(0, .03, state["v"].shape)
        state["count"][:] = 1234
        state["trace"][:] = rng.uniform(-1, 1, state["trace"].shape)
        live = deepcopy(state)
        rhythm = np.array([[0, 1], [1, 0]])
        same = np.array([[True, True], [True, False]])
        x = rng.uniform(-1, 1, (48, 2, 7, 2))
        seen = np.ones((48, 2, 7), bool)
        awake = np.ones((48, 2), bool)
        x[:, :, 6] = 0
        seen[:, :, 6] = False
        for i in range(2):
            for r in range(2):
                j = 24*r+g.RHYTHMS[rhythm[i, r]]
                x[j, i, 6] = (1., -1.) if i else (-1., 1.)
                seen[j, i, 6] = True
        x.flags.writeable = seen.flags.writeable = False
        out, peer, alt = g.forecasts(state, zip(x, seen, awake), same, rhythm)
        for j in range(48):
            r, slot = divmod(j, 24)
            if slot == 0:
                other = deepcopy(live)
            pred = net.step(live, x[j], seen[j], awake[j], g.MASK)[0]
            eq(peer[:, j], pred[:, 4])
            eq(out[:, j, 0], np.clip(.5+.5*pred[:, 6, 0], 0., 1.))
            if slot <= 9:
                a, b = x[j].copy(), seen[j].copy()
                for i in range(2):
                    target = [0, 3, 5, 8] if rhythm[i, r] == 0 else [0, 1, 7, 8]
                    b[i, 6] = slot in target
                    a[i, 6] = x[24*r, i, 6] if b[i, 6] else 0
                y = net.step(other, a, b, awake[j], g.MASK)[0]
                if slot == 9:
                    eq(alt[:, r], np.where(same[:, r], np.clip(.5+.5*y[:, 6, 0], 0., 1.), np.nan))
        for key in live:
            eq(live[key], state[key])


if __name__ == "__main__":
    unittest.main()
