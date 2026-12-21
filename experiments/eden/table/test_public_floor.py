import unittest

from public_floor import BASE, D, DOORS, ENTRY, Floor, G, dist, f, np, old_before
from c_life import Relay, OUT, start
from travel import body_bytes


class SameActions(Relay):
    Actor = Floor


class WalkToTree(Floor):
    """Exercise the bound food-walking option with a known destination."""
    def decide(self, draw):
        _, knows, available = self.orient()
        assert knows.all()
        return np.full(len(self.ids), 14), available[:, 0].argmax(1)


class FloorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body, _, cls.state, _ = start(26219, 'stable', OUT)

    def test_old_history(self):
        original = self.body.select(np.arange(len(self.body.ids)))
        extended = self.body.select(np.arange(len(self.body.ids)))
        a = Relay(original, f.DAY, self.state).advance(original)
        b = SameActions(extended, f.DAY, self.state).advance(extended)
        for field in ('trace', 'note', 'obs', 'view', 'hit', 'h'):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        self.assertEqual(body_bytes(original), body_bytes(extended))

    def test_return_paths(self):
        np.testing.assert_array_equal(D[:BASE], G.D)
        np.testing.assert_array_equal(D[ENTRY, 2], DOORS)
        self.assertEqual((D[BASE:] < BASE).sum(), 2)
        tiles = np.arange(12)
        pos = BASE+tiles
        door = DOORS[tiles//6]
        far = DOORS[1-tiles//6]
        length = abs(tiles%3-1) + (tiles%6)//3 + 1
        np.testing.assert_array_equal(dist(pos, door), length)
        np.testing.assert_array_equal(dist(pos, far), length+36)
        p = self.body.select(tiles)
        p.__class__ = Floor
        p.y.pos[:] = pos
        p.tree[:, 0], p.tree[:, 1] = far, door
        tape = f.Tape(p, 1)
        old_before(tape, p, np.zeros(len(pos), int))
        self.assertTrue((tape.obs == -1).all())
        book = p.book.copy()
        p.decide(p.draws())
        np.testing.assert_array_equal(p.book, book)
        p.__class__ = WalkToTree
        distance, _, options = p.orient()
        for r, location in enumerate(pos):
            for j in range(2):
                dest = D[location, options[r, j]]
                self.assertGreater(len(dest), 0)
                self.assertTrue((dist(dest, p.tree[r, j]) == distance[r, j]-1).all())
        for k in range(1, 6):
            p.step()
            np.testing.assert_array_equal(dist(p.y.pos, far), np.maximum(0, length+36-8*k))
