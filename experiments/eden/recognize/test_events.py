import unittest
from types import SimpleNamespace
from e_life import EXAMPLE, observations, cues, np, TURN
from visits import roster

class Events(unittest.TestCase):
    def test_empty(self):
        z = np.zeros((1,4),bool)
        event = observations(EXAMPLE,SimpleNamespace(ids=np.array([609]),marks=np.array([11]),
            mate=np.array([-1]),begin=99,seen=z,remaining=z,near=z,shape=z,cue=z,intent=z))
        log,_ = cues.run(*(event[key] for key in ('tick','mark','scene','y')))
        self.assertEqual(log['prob'].shape,(1,0,9))

    def test_different_partners(self):
        ids = np.array([3,1,2,4])
        side = np.array([1,1,-1,-1])
        home,guest,_ = roster(12908,ids,side)
        partners = np.column_stack([home,guest,guest,guest])
        seen = np.ones((4,4),bool)
        marks = ids+1
        intent = np.zeros((4,4),int)
        intent[guest[0],2] = TURN
        t = SimpleNamespace(ids=ids,table_side=side,mate=home,marks=marks,begin=99,seen=seen,
            remaining=np.zeros_like(intent),near=seen.copy(),cue=np.full_like(intent,5),intent=intent,
            shape=marks[partners],switched=(np.arange(4)[None,:]==1),partner=partners)
        t.near[guest[0],3] = False
        t.remaining[1,0] = 2
        t.seen[2,0] = False
        d = observations(12908,t)
        np.testing.assert_array_equal(d['excluded'],np.ones(4,int))
        np.testing.assert_array_equal(d['tick'][0],[99,101,-1])
        np.testing.assert_array_equal(d['mark'][0],[marks[home[0]],marks[guest[0]],-1])
        np.testing.assert_array_equal(d['condition'][0],[0,1,-1])
        np.testing.assert_array_equal(d['y'][0],[0,1,-1])
        self.assertEqual(d['tick'][1,0],101)
        self.assertEqual(d['tick'][2,0],101)

if __name__=='__main__':
    unittest.main()
