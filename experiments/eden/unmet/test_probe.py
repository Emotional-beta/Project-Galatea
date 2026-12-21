import unittest
from g_probe import (np,cues,schedule,trajectories,approach,statistics,recovery,collapse,
                     N,LOSS,REPAIR,P,accept,CASES)


class Probe(unittest.TestCase):
    def test_schedule(self):
        y = schedule()
        np.testing.assert_array_equal(y[:,:,:12].sum((1)),2)
        np.testing.assert_array_equal(y[0,:,12:],y[1,:,12:])
        self.assertTrue((np.diff(y[0,:,:12]).astype(bool).sum(1)<=2).all())
        self.assertTrue((np.diff(y[1,:,:12]).astype(bool).sum(1)>4).all())
        np.testing.assert_array_equal(collapse(np.arange(24)),[[4,7],[16,19]])

    def test_recovery(self):
        z = np.array([[.5,.5,.5,.5],[.6,.5,.6,.6],[.6,.4,.5,.61],[.72,.5,.5,.5]])
        np.testing.assert_array_equal(recovery(z),[0,1,2,REPAIR+1])

    def test_calibration(self):
        # The choice can saturate before the expectation does.
        q = np.array([.69,.75])
        v,picked,_ = accept(q,.12,3,np.ones(2,bool),None,np.full(2,.6))
        np.testing.assert_array_equal(v,1.)
        self.assertTrue(picked.all())

    def test_same_evidence(self):
        ids = np.array([11,35,62])
        n = len(ids)
        state = cues.empty(n)
        z = dict(ids=ids,textures=np.array([[7,12],[14,14],[7,12]]),site=np.array([2,3,2]),
                 memory=np.zeros((n,2,2,2),int),desk_left=np.array([True,True,False]),
                 body_value=np.full((n,25),.2),body_nap=np.full((n,25),-.2),
                 body_stop=np.zeros((n,25)),prob=np.full((n,2,2,9),.5))
        for h in (0,1):
            z.update({f'h{h}_{key}':v for key,v in state.items()})
        obs = trajectories(z,dict(tick=np.tile(np.arange(N)*144,(n,1))))
        curves = approach(42,z,obs)
        score = statistics(z,obs,curves)
        np.testing.assert_array_equal(score['obscured_hand'],0)
        np.testing.assert_array_equal(score['other_hand'],score['unseen_by_other_hand'])
        self.assertTrue((score['jam_hand']>0).all())
        self.assertTrue((score['jam_gate']<0).all())
        np.testing.assert_array_equal(score['book_before_contrast'],0)
        np.testing.assert_array_equal(score['book_drop_contrast'],0)
        x = obs['forecast']
        np.testing.assert_array_equal(curves['pred'],x[:,LOSS:,1,P])
        np.testing.assert_array_equal(score['second_book_drop_block'][[0,2]],0)
        self.assertGreater(score['second_book_drop_block'][1],0)

if __name__=='__main__':
    unittest.main()
