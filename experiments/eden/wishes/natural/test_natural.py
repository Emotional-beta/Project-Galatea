import unittest
from analyze import entries, np, summarize


class ObserverTest(unittest.TestCase):
    def test_new_cell(self):
        log = np.array([[10,10,5,10,14,4],  # unknown origin
                        [10,-1,5,10,14,9],
                        [10,10,5,10,14,4],  # put back
                        [10,-1,5,10,14,9],
                        [14,-1,5,14,10,10], # swap while held
                        [14,14,5,14,10,4],
                        [14,14,5,14,10,10],
                        [5,14,10,14,10,8]])
        self.assertEqual(entries([-1,5],log),[(5,0,0),(7,1,1)])

    def test_denominator(self):
        base = dict(seed=1,arm='stable',obj=0,red=10,top=2,last=0,color=0,id=1)
        s = summarize([dict(base,swap=0),dict(base,color=1,swap=-1),dict(base,top=1)],'swap')
        self.assertEqual((s['none'],s['absent'],s['candidate']),(1,1,2))
        self.assertEqual((s['delta'],s['shuffle_expected']),(.5,.5))
        self.assertIsNone(summarize([dict(base,top=1)],'swap')['delta'])

    def test_ramp(self):
        from places import drops
        log = np.array([[2,-1,6,10,14,9],
                        [2,12,6,10,14,4],
                        [12,-1,6,10,14,9],
                        [13,13,6,10,14,4],
                        [6,13,11,10,14,8]])
        self.assertEqual(drops([1,6],log),[(3,0,13),(4,1,11)])


