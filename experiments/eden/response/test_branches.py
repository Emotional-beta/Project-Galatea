"""Development fixtures use only the beginning of 12908 stable."""
import unittest

from branches import replay, run
from motion import start, np, history, TwoWindows


class ReplayTests(unittest.TestCase):
    def test_first_opportunities(self):
        p, _, state = start(12908, 'stable')
        main = TwoWindows(p, 4, state, 'live').advance(p)
        free = main.free & (main.view[..., 2] >= 0)
        eligible = (free & free[main.mate] & (main.raw_dir >= 0))[:, :2]
        rows = run(12908, 'stable', 4)
        self.assertEqual(len(rows), 2*eligible.any(1).sum())
        self.assertTrue(any(r['receiver'] >= 4 for r in rows))
        self.assertTrue(any(r['natural_match'] for r in rows))
        for i in np.flatnonzero(eligible.any(1)):
            a, b = [r for r in rows if r['initiator'] == p.ids[i]]
            self.assertEqual(a['tick'], main.begin + eligible[i].argmax())
            self.assertEqual(a['tick'], b['tick'])
            self.assertLess(a['forced'], b['forced'])
            self.assertEqual(a['receiver'], b['alternate'])
            self.assertEqual(b['receiver'], a['alternate'])
            self.assertEqual(a['partner'], p.ids[main.mate[i]])

    def test_known_return_and_occlusion(self):
        p, _, state = start(12908, 'stable')
        i, = np.flatnonzero(p.ids == 463)
        j = state['mate'][i]
        h = history(state)
        # Strong opposing habits create a visible 2 -> 8 return for one
        # baseline. For the other baseline the initiator has left the window.
        h[j, 7, 2] += 1000
        h[j, 5, 3] += 1000
        h[i, 2, 0] += 1000
        h[i, 8, 3] += 1000
        tick, pos, saved = p.tick, p.y.pos.copy(), h.copy()
        a, b = replay(p, h, [i])
        self.assertEqual((a['receiver'], b['receiver']), (2, 3))
        self.assertEqual((a['own_input'], a['swapped_input']), (2, 8))
        self.assertEqual((a['own_action'], a['swapped_action']), (2, 3))
        self.assertEqual((a['strict'], b['strict']), (1, 0))
        self.assertEqual((b['own_input'], b['swapped_input']), (9, 9))
        self.assertEqual(b['broad'], 0)
        self.assertEqual(p.tick, tick)
        np.testing.assert_array_equal(p.y.pos, pos)
        np.testing.assert_array_equal(saved, h)
        with self.assertRaises(ValueError):
            replay(p, h, [i, j])


if __name__ == '__main__':
    unittest.main()
