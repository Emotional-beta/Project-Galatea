"""Invariants for the pairing, energy bookkeeping, time and voluntary movement."""
import unittest
from learn import (OUT as TRAIN, ROOT, OLD, DAY, LOSS, CYCLES, CFG, G, np, Garden,
                   learn_event, distance, train, predictions)
from visits import walk, OUT as VISIT, stats, retard
from incidental import record


class TestPlace(unittest.TestCase):
    def test_warning_assignment_only(self):
        w=np.zeros((2,2,4))
        for _ in range(CYCLES):
            for k in (0,1,2,3):
                w,loss=learn_event(w,np.array([k,k]))
                np.testing.assert_array_equal(loss,np.full(2,LOSS if k<2 else 0))
        np.testing.assert_array_equal(w[:,0,:2],w[:,1,:2])
        np.testing.assert_array_equal(w[:,0,2:],w[:,1,2:][:,::-1])
        risk=predictions(w)
        self.assertTrue((risk[:,0,0]<risk[:,0,1]).all())
        self.assertTrue((retard(w[:,0,2:])[:,0]>retard(w[:,0,2:])[:,1]).all())

    def test_609_lesson_and_walk(self):
        p,t=train(12301,'stable',False)
        key='stable-12301.npz'
        q=Garden.load(TRAIN/f'end-{key}')
        np.testing.assert_array_equal(q.weights,p.weights)
        with np.load(TRAIN/f'life-{key}') as f:
            np.testing.assert_array_equal(f['trace'],t)
        original=Garden.load(OLD/f'end-{key}')
        expected=CFG['guided_days']*DAY*p.burn+2*CYCLES*LOSS
        np.testing.assert_allclose(q.spent-original.spent,expected)
        with np.load(VISIT/f'walk-{key}') as z:
            for j in (0,1):
                observed=walk(q,j,True,False,z['random_slot'])
                np.testing.assert_array_equal(z['alarm'+str(j)],observed)
                loc=np.column_stack((q.y.pos,observed[:,:,0].astype(int)))
                steps=distance(loc[:,1:],loc[:,:-1])
                self.assertTrue((steps[observed[:,:,17]>=0]==1).all())

    def test_first_arrival_needs_excursion(self):
        p=Garden.load(TRAIN/'end-stable-12301.npz')
        p.y.pos[:]=p.sites[:,0]
        spot=p.y.pos[0]
        trail=[spot]
        for _ in range(3):
            last=trail[-1]
            reach=G.D[last]
            trail.append(reach[distance(reach,spot).argmax()])
        x,y,z,w=trail
        trace=np.full((1,10,18),-1.)
        trace[0,:,0]=[y,x,y,z,w,z,y,x,y,x]
        trace[0,:,5]=0
        self.assertEqual(stats(p,trace,0)['count'][0],1)
        trace[0,7,5]=14
        self.assertEqual(stats(p,trace,0)['count'][0],0)

    def test_no_warning_leak(self):
        p=Garden.load(TRAIN/'end-stable-12301.npz')
        p.visits=np.zeros((1,2),int)
        p.encounters=p.visits.copy()
        p.weights.fill(0)
        p.y.pos[:]=p.sites[:,2]
        record(p,np.array([1]))
        np.testing.assert_array_equal(p.weights[:,0],p.weights[:,1])
        p.y.pos[:]=p.sites[:,0]
        spent=p.spent.copy()
        record(p,np.array([1]))
        np.testing.assert_array_equal(spent,p.spent)
        np.testing.assert_array_equal(p.encounters,[[1,0]])
        self.assertLess(p.weights[0,0,2],0)
        self.assertEqual(p.weights[0,1,2],0)


if __name__=='__main__':
    unittest.main()
