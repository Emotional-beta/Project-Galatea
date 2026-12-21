import unittest

import numpy as np

import long_analysis as a


def fixture():
    home = np.array([1,0,3,2])
    guest = np.array([2,3,0,1])
    marks = np.array([0,1,2,0])
    case = np.tile([0,0,1,0,1,0,1,0,0], (4,1))
    tick = a.START+np.tile([0,1,2,3,a.DAY,28*a.DAY,28*a.DAY+1,28*a.DAY+2,56*a.DAY],(4,1))
    mark = np.where(case==0,marks[home,None],marks[guest,None])
    mark[-1] = -1
    return dict(tick=tick, ids=np.arange(4), group=np.zeros(4,int), marks=marks, home=home,
                guest=guest, mark=mark, scene=np.zeros_like(case), condition=case, y=1-case)


class LongTests(unittest.TestCase):
    def test_prefix_and_first_per_day(self):
        data = fixture()
        full = a.window(data,56)
        daily = a.window(data,56,True)
        self.assertEqual(full['tick'].shape, (4,8))
        np.testing.assert_array_equal(daily['tick'][0]-a.START,
                                      [0,2,a.DAY,28*a.DAY,28*a.DAY+1])
        self.assertTrue((daily['tick'][-1]==-1).all())
        self.assertEqual(a.window(data,112)['tick'].shape, (4,9))
        a.verify_start(data,full)
        full['y'][1,2] ^= 1
        with self.assertRaises(AssertionError):
            a.verify_start(data,full)

    def test_midpoint_and_coverage(self):
        part = a.window(fixture(),56,True)
        labels, block = a.aggregate(part,a.START+28*a.DAY)
        self.assertEqual(len(block),1)
        values = dict(zip(labels,block[0]))
        self.assertEqual(values['coverage','all','history','zero'],1)
        self.assertEqual(values['equal','all','question','n'],6)
        self.assertEqual(values['equal','all','direction','same'],3)
        self.assertEqual(values['equal','same_mark','question','net_average_gain'],0)
        self.assertGreater(values['equal','distinct','question','net_average_gain'],0)
        self.assertEqual(values['equal','minimum_5_plus','observer','n'],0)


if __name__=='__main__':
    unittest.main()
