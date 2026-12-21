import unittest
import g_natural as g
from g_natural import np, cues


class NaturalTests(unittest.TestCase):
    def test_requery_does_not_train(self):
        prior = cues.empty(1)
        data = dict(tick=np.array([[20,21,24,-1]]),mark=np.array([[7,7,7,-1]]),
                    scene=np.array([[1,1,1,-1]]),y=np.array([[1,0,0,-1]]))
        log,state = cues.run(**data,initial=prior)
        data.update(log)
        after, probe = g.immediate(data,prior)
        np.testing.assert_array_equal(after[0,:2],log['prob'][0,1:3])
        self.assertEqual(log['prob'][0,0,g.BLEND], .5)
        self.assertGreater(after[0,0,g.BLEND], .5)
        self.assertLess(after[0,1,g.BLEND], after[0,0,g.BLEND])
        for key in state:
            np.testing.assert_array_equal(probe[key],state[key])
        data['prob'][0,2,1] = 1
        with self.assertRaises(AssertionError):
            g.immediate(data,prior)

    def test_context_and_threshold(self):
        ids = np.arange(4)
        mate = np.array([1,0,3,2])
        shape = (4,9)
        seen = np.zeros(shape,bool)
        seen[0,:8] = True
        near = np.zeros(shape,bool)
        near[1,:7] = True
        remaining = np.zeros(shape,int)
        remaining[:,5:7] = [2,90]
        intent = np.full(shape,-1)
        intent[1,:3] = [5,4,4]
        intent[0,1] = 4
        act = np.full(shape,10)
        act[1,3:5] = [13,11]
        free = act==10
        won = np.zeros(shape,bool)
        won[0,1] = won[1,2] = True
        z = dict(ids=ids,mate=mate,seen=seen,near=near,begin=100,shape=np.ones(shape,int),
                 cue=np.zeros(shape,int),remaining=remaining,stowed=remaining>2,intent=intent,
                 won=won,act=act,free=free)
        data = {k:np.full((4,5),-1) for k in ('tick','mark','scene','y')}
        data['ids'] = ids
        data['tick'][0] = np.arange(100,105)
        data['mark'][0] = 1
        data['scene'][0] = 0
        data['y'][0] = [0,1,1,0,0]
        data['prob'] = np.full((4,5,len(cues.MODELS)), .625)
        data['prob'][0,2] = .5
        data['models'] = np.array(cues.MODELS)
        result = g.measure(z,data,data['prob']-.125,.5)
        high = result['high','question']
        expected = dict(n=4, lost_contest=1, won=0, miss=3, miss_asleep=1, miss_busy=1,
                        miss_both_free=1, miss_other_free=1)
        for key, value in expected.items():
            self.assertEqual(high[key].sum(),value,key)
        self.assertEqual(result['high_miss','question']['delta_blend'].sum(),-.375)
        self.assertEqual(result['first_high','question']['n'].sum(),1)
        self.assertEqual(result['coverage','history']['zero'].sum(),3)
        for field in ('visible_stowed','visible_occupied','visible_far'):
            self.assertEqual(result['clock','tick'][field].sum(),1)
        columns, block = g.group_rows(ids,mate,result)
        self.assertEqual(block.shape,(1,len(columns)))


if __name__=='__main__':
    unittest.main()

