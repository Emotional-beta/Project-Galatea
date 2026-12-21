"""Check linked triplets at a period seam, with no archive reads."""
from copy import deepcopy
import unittest
import glimpse_triplets as g
from glimpse_triplets import np, eq, net, MASK


class Triplets(unittest.TestCase):
    def test_seam(self):
        ids = np.arange(5)
        state = net.empty(10, ids)
        rng = np.random.default_rng(35)
        state["v"][:] = rng.normal(0, .03, state["v"].shape)
        state["trace"][:] = rng.uniform(-1, 1, state["trace"].shape)
        state["count"][:] = 312
        live = deepcopy(state)
        awake = np.ones((3, 5), bool)
        awake[np.arange(3), np.arange(3)] = False
        truth = np.array([[1, 0, 1, 0, 1], [1, 0, 1, 0, 1], [0, 1, 0, 1, 1]])
        x = rng.uniform(-1, 1, (3, 5, 7, 2))
        x[:, :, 6, 0] = 2*truth-1
        x[:, :, 6, 1] = -x[:, :, 6, 0]
        x[~awake] = 0.
        seen = np.broadcast_to(awake[:, :, None], (3, 5, 7))
        x.flags.writeable = awake.flags.writeable = False
        seam = g.BEGIN+g.SPAN

        def stream():
            for j in range(3):
                y = net.step(live, x[j], seen[j], awake[j], MASK)[0]
                p = yield int(j == 2), seam-2+j, (x[j], seen[j], awake[j]), truth[j]
                eq(p, np.where(awake[j], np.clip(.5+.5*y[:, 6, 0], 0., 1.), .5))

        def independent(missing, end):
            copy = deepcopy(state)
            for j in range(end+1):
                a, b = x[j].copy(), seen[j].copy()
                if j == missing:
                    a[:, 6] = 0.
                    b[:, 6] = False
                y = net.step(copy, a, b, awake[j], MASK)[0]
            return np.clip(.5+.5*y[3:, 6, 0], 0., 1.)

        expected = dict(p_stay=independent(None, 1), p_fresh=independent(None, 2),
                        q_stay=independent(0, 1), q_fresh=independent(1, 2))
        data = g.replay(ids, state, stream())
        eq(data["id"], [3, 4])
        eq(data["block"], [1, 1])
        eq(data["tick"], [seam, seam])
        eq(data["truth_old"], [0, 1])
        eq(data["truth_new"], [1, 1])
        for key, value in expected.items():
            eq(data[key], value)
        for key in live:
            eq(state[key], live[key])


if __name__ == "__main__":
    unittest.main()
