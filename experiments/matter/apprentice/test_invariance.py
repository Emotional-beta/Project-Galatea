import unittest
from itertools import product
import numpy as np
from invariance import GroupModel, groups
from signal_choice import compare
from sequence import Command, Edge, View


class Associations(unittest.TestCase):
    def test_transformation_sets(self):
        self.assertEqual([len(groups(n)) for n in (1,2,3,4)], [2,5,16,67])
        self.assertEqual(len(set(groups(4))),67)
        for group in groups(4):
            self.assertIn(0,group)
            self.assertTrue(all((a ^ b) in group for a,b in product(group, repeat=2)))

    def test_posterior_from_two_cases(self):
        # Two zero outcomes. Separate sets assign 1/2 * 1/2. Pooling assigns 1/2 * 3/4.
        m = GroupModel([(0,), (1,)], [0,0], 2)
        np.testing.assert_allclose(m.weights, [.4, .6])
        np.testing.assert_allclose(m.dist((0,)), [.8,.2])
        self.assertAlmostEqual(m.overlap((0,),(1,)),.6)
        different = GroupModel([(0,), (1,)], [0,0], 2, ['first', 'second'])
        np.testing.assert_allclose(different.weights, [.5,.5])
        np.testing.assert_allclose(different.dist((1,), 'third'), [.5,.5])

    def test_respects_choices_not_related_to_material(self):
        x = list(product(range(2),repeat=4)) * 10
        for j in range(4):
            m = GroupModel(x,[t[j] for t in x],2)
            self.assertEqual(m.best,tuple(i for i in range(16) if not i & (8 >> j)))
        constant = GroupModel(x,[0]*len(x),2)
        self.assertEqual(constant.best,tuple(range(16)))

    def test_unnamed_key_and_field(self):
        # An artificial orientation response on key 1 depends only on the first mark.
        labels = [(0,0),(1,0),(1,1)] * 12
        episodes = []
        for a,b in labels:
            before = View(a,b,0,0,0,0)
            episodes.append([Edge(before,Command(1,0,1),before._replace(turned=a))])
        weights, info = compare(episodes, (0,1), labels)
        self.assertEqual((info['button'],info['field']), (1,0))
        self.assertGreater(weights[0,0], weights[1,0])
        self.assertGreater(weights[0,0], weights[1,1])
        self.assertAlmostEqual(sum(info['distribution']),1.)
        self.assertAlmostEqual(sum(map(sum,info['attention']))+info['null'],1.)


if __name__=='__main__':
    unittest.main()
