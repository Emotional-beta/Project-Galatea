"""Targeted tests for information boundaries and the prospective probe."""
import unittest
from types import SimpleNamespace
import numpy as np
from world import DAY, Grove, RAW, key
import recall
from transfer import comparison
from chain import simulate


class TestMemory(unittest.TestCase):
    def test_empty_and_missing(self):
        p=SimpleNamespace()
        recall.init(p,2)
        r=np.arange(2)
        mem=p.recent[r,0]
        prob,drop,pick=recall.read(p,r,mem,1)
        np.testing.assert_allclose(prob,[.5,.5],rtol=0,atol=1e-15)
        np.testing.assert_array_equal(drop,[0,0])
        np.testing.assert_array_equal(pick,[-1,-1])
        data=np.zeros((2,4,7),'u1')
        data[:,:,4:]=2
        recall.close_day(p,np.zeros((2,4),bool),data,p.when[:,:,0].copy())
        assert not p.link_count.any() and not p.exposures.any()

    def test_hide_world(self):
        p=Grove.load(RAW/f'end198-{key(12301,"stable")}')
        q=p.select([0])
        q.release[:]=(q.release+1)%4
        q.delay[:]=7-q.delay
        q.queue[:]=1-q.queue
        a,b=p.run(1),q.run(1)
        for left,right in [(a,b),(p.pick,q.pick),(p.drop,q.drop),(p.forecast,q.forecast),
                           (p.link_count,q.link_count),(p.link_score,q.link_score)]:
            np.testing.assert_array_equal(left,right)
        self.assertTrue((p.wild!=q.wild).all())

    def test_decision_matches_explicit_horizons(self):
        p=Grove.load(RAW/f'end226-{key(26707,"stable")}').select([0,1,7])
        r=np.arange(3)
        current=p.record[r,p.first.astype(int)].copy()
        current[:,:4]=0
        opts=np.array([[0,1],[1,2],[2,3]])
        fast=comparison(p,r,current,opts)
        totals=[]
        for opt in opts.T:
            h=p.recent[r,1].copy()
            action=current.copy()
            action[r,opt]=1
            total=np.zeros(3)
            for lag in range(6):
                h=np.roll(h,1,axis=1)
                h[:,0]=action if lag==0 else 2
                total+=recall.read(p,r,h,1)[0]
            totals.append(total)
        np.testing.assert_allclose(fast,totals[1]-totals[0],rtol=0,atol=1e-12)

    def test_later_colours_never_used(self):
        # A local sensor can be wrong about *later* colours. No outcome
        # of a replay starting at an earlier frame should be able to see it.
        rng=np.random.default_rng(89)
        m=rng.integers(0,5,(11,12,12),dtype=np.int32)
        z=np.zeros((3*DAY+1,6),'i1')
        z[:,3]=-1
        z[::13,3]=0
        z[:,4]=rng.integers(0,3,len(z))
        before=simulate(z,m,0,0,len(z)-1,True)
        z[1:,1:3]=rng.integers(0,12,(len(z)-1,2))
        z[0,2]=10
        after=simulate(z,m,0,0,len(z)-1,True)
        np.testing.assert_array_equal(before,after)


if __name__=='__main__':
    unittest.main()
