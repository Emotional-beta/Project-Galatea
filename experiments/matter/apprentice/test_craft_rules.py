import json
import unittest

from craft_rules import act, clock, infer, leaves, mode
from sequence import Command, Edge, View
from when import Bounds, WAITS
import numpy as np


class Craft(unittest.TestCase):
    def test_read_only_prior_senses(self):
        quiet = View(0, 1, 0, 1, 1, 1)
        firm = quiet._replace(hand=3)
        cool = Command(0, 2, 1)
        wait = Command(3, -1, 9)
        eps = [[Edge(quiet, wait, firm), Edge(firm, cool, quiet)],
               [Edge(quiet, wait, quiet)]]
        tree = infer(eps)
        self.assertEqual(leaves(tree), 2)
        self.assertEqual(act(tree, quiet), wait)
        self.assertEqual(act(tree, firm), cool)
        self.assertEqual(act(tree, firm._replace(first=1, second=0)), cool)
        self.assertEqual(tree, infer([[e._replace(after=quiet) for e in ep] for ep in eps]))
        self.assertEqual(leaves(infer(eps, range(3))), 1)
        self.assertEqual(clock(eps), [wait, cool])

    def test_majority_by_key_before_position(self):
        a, b = Command(1, -3, 11), Command(2, 0, 18)
        c, d = a._replace(offset=0), a._replace(power=1)
        self.assertEqual(mode([a, b, c, b, d]), a)
        self.assertEqual(mode([b, c]), b)
        with self.assertRaises(ValueError):
            infer([])

    def test_time_bound_never_uses_later_or_hidden_signal(self):
        def row(seam, group, t, hand):
            visible = [[0, 1, int(j>=1 and group), hand] for j in range(WAITS)]
            return dict(cut=seam, before=json.dumps(visible), rule=1,
                        **{f'wait{i}':int(i==t) for i in range(WAITS)})
        # A lamp difference in the future cannot justify stopping at the first step.
        a,b = row(3, 0, 0, 3), row(3, 1, 1, 0)
        c,d = row(3, 0, 2, 1), row(3, 0, 1, 3)
        self.assertEqual(Bounds([a,b]).score(np.ones(2)).tolist(), [2,1,1,1,2])
        self.assertEqual(Bounds([c,d]).score(np.ones(2)).tolist(), [2,1,1,1,2])
        self.assertEqual(Bounds([b,c]).score(np.ones(2)).tolist(), [2,1,1,2,2])
        self.assertEqual(Bounds([c,d]).score(np.array([2,0])).tolist(), [2,2,2,2,2])
        d['cut']=5
        self.assertEqual(Bounds([c,d]).score(np.ones(2)).tolist(), [2,1,2,2,2])


if __name__ == '__main__':
    unittest.main()
