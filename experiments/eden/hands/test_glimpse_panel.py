"""Check batched panel replays against single-clip reads, without living a period."""
import unittest
import glimpse_panel as p
from glimpse_panel import np, eq, net


class Panel(unittest.TestCase):
    def test_selection_and_empty_person(self):
        ids = np.array([1, 2, 3])
        owners = np.array([1, 2]*3 + [1]*30)
        ix, count = p.select(ids, owners)
        eq(count, [33, 3, 0])
        eq(ix[:16], np.flatnonzero(owners == 1)[np.rint(np.linspace(0, 32, 16)).astype(int)])
        eq(ix[16:], [1, 3, 5])
        clips = dict(ids=ids, id=owners[ix])
        rows = p.records((9, "arm"), clips, "start", -1, np.tile([0., 1., .75, .25], (19, 1)))
        self.assertEqual([(r["clips"], r["a_score"], r["b_score"]) for r in rows],
                         [(16, 1., .25), (3, 1., .25), (0, .5, .5)])

    def test_replay(self):
        rng = np.random.default_rng(11)
        snapshot = net.empty(12, np.arange(3))
        snapshot["count"][:] = rng.integers(10000, size=(3, 7))
        snapshot["v"][:] = rng.normal(0, .04, snapshot["v"].shape)
        clips = dict(id=np.array([2, 0, 2]), trace=rng.uniform(-1, 1, (3, 14)),
                     x=rng.uniform(-1, 1, (3, 10, 7, 2)), seen=np.ones((3, 10, 7), bool),
                     awake=np.ones((3, 10), bool))
        clips["x"][:, :, 6] = 0
        clips["seen"][:, :, 6] = False
        for arr in (*snapshot.values(), *clips.values()):
            arr.flags.writeable = False
        live = p.replay(snapshot, clips)
        frozen = p.replay(snapshot, clips, frozen=True)
        self.assertTrue(np.any(live[:, 1] != live[:, 0]))
        for i, identity in enumerate(clips["id"]):
            for col, slots in enumerate(([0,1,7,8], [0,1,7,8], [0,3,5,8], [0,3,5,8])):
                state = {k: a[[identity]] for k, a in snapshot.items()}
                trail = state["trace"] = clips["trace"][[i]]
                for j in range(10):
                    x = clips["x"][[i], j]
                    seen = clips["seen"][[i], j]
                    if j in slots:
                        x[0, 6] = (1., -1.) if col%2 else (-1., 1.)
                        seen[0, 6] = True
                    if j == 9:
                        fixed = {k: a[[identity]] for k, a in snapshot.items()}
                        fixed["trace"] = trail.copy()
                        q = net.step(fixed, x, seen, np.ones(1, bool), p.MASK)[0][0, 6, 0]
                        self.assertEqual(frozen[i, col], np.clip(.5+.5*q, 0., 1.))
                    pred = net.step(state, x, seen, np.ones(1, bool), p.MASK)[0]
                self.assertEqual(live[i, col], np.clip(.5+.5*pred[0, 6, 0], 0., 1.))
        eq(frozen, np.broadcast_to(frozen[:, :1], live.shape))


if __name__ == "__main__":
    unittest.main()
