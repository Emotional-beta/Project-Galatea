import unittest

import numpy as np
import e_specific as s


def fixture():
    ids = np.array([11,9,10,12])
    group = np.full(4,9)
    home, guest = np.array([1,0,3,2]), np.array([2,3,0,1])
    marks = np.array([1,2,3,1])
    cond = np.tile([0,1,0,1],(4,1))
    mark = np.where(cond==0, marks[home,None], marks[guest,None])
    y = np.array([[1,0,1,0],[0,0,1,0],[1,0,0,0],[1,0,0,1]])
    return dict(ids=ids, group=group, home=home, guest=guest, marks=marks, condition=cond,
                tick=np.tile([1,2,3,4],(4,1)), mark=mark, scene=np.zeros_like(mark), y=y)


class SpecificTests(unittest.TestCase):
    def test_signed_comparisons(self):
        same, values, _, flags = s.score(fixture(), 3, 'equal')
        for model in s.MODELS:
            for suffix in ('average_gain','swap_gain','merged_gain'):
                np.testing.assert_array_equal(values[model+'_'+suffix][same], 0.)
            for suffix in ('average_gain','swap_gain'):
                self.assertGreater(values[model+'_'+suffix][0], 0)
                self.assertLess(values[model+'_'+suffix][3], 0)
        self.assertAlmostEqual(values['count_average'][0], .5)
        for key in ('same','opposite','train_tie','test_tie'):
            self.assertEqual(flags[key].sum(), 1)

    def test_joint_quartet(self):
        columns, values, rows = s.aggregate(fixture(), 3)
        self.assertEqual(values.shape[0],1)
        self.assertEqual([r['identity'] for r in rows], [9,10,11,12])
        summary = list(s.summarize('test',[3*values], columns, 20, 42))
        item, = [r for r in summary if r['mode']=='equal' and r['subset']=='all'
                 and r['weight']=='question' and r['metric']=='net_average_gain']
        self.assertEqual(item['n'],24)
        self.assertEqual(item['lower'],item['upper'])

    def test_missing_partner(self):
        z = fixture()
        z['y'][0,1] = -1
        _, equal, _, _ = s.score(z,3,'equal')
        _, full, diff, flags = s.score(z,3,'full')
        self.assertEqual(equal['n'][0],0)
        self.assertEqual(full['n'][0],2)
        self.assertFalse(flags['n'][0])
        self.assertTrue(np.isnan(diff['train'][0]))


if __name__ == '__main__':
    unittest.main()
