import unittest
import b_controls as b
from score_forecast import compare, np


class ControlsTests(unittest.TestCase):
    def test_zero_and_censoring(self):
        view = np.tile(np.array([0,0,5,0,1],'i1'),(2,8,1))
        view[0,5] = -1
        live = dict(ids=np.arange(2),a=np.array([True,False]),mate=np.array([1,0]),
                    view=view,act=np.zeros((2,8),'i1'),begin=80)
        archive = compare(live,live,4)
        _,_,info,results = b.score(live,archive)
        self.assertEqual([v[0] for v in info.values()],[7,4,1,2])
        for values in results.values():
            for model in b.MODELS:
                self.assertAlmostEqual(values['zero_'+model][0]/4,6/7)
                self.assertGreater(values['gain_'+model][0],0)
            self.assertEqual(values['zero_action_gain'][0],0)
        archive['tick'][0] += 1
        with self.assertRaises(AssertionError):
            b.zero(live,archive)

    def test_same_pair_in_three_histories(self):
        rows = [dict(seed=b.GROUPS['initial'][0],arm=arm,a=1,b=4,any_seen=True,mutual=False,
                     different=True,asked=6,n=4,starts=9,strict=2) for arm in b.ARMS]
        total, = [r for r in b.strata(rows) if r['group']=='all' and r['arm']=='all']
        self.assertEqual(total['different_birth_pairs'],1)
        self.assertEqual(total['different_histories'],3)
        self.assertEqual(total['diff_strict'],6)
        self.assertEqual(total['diff_n'],12)


if __name__=='__main__':
    unittest.main()
