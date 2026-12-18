import unittest
from copy import deepcopy
from cohort import *
from door_task import trial,make
from pairing import observe
from learn import LAGS,frequencies,WINDOW,outcomes,initial,fit
from two_cues import data
from followup import curriculum


def bursts(seq):
    return ((~seq[...,1:])&(~seq[...,:-1])).any(-1)


class Doors(unittest.TestCase):
    def test_permutation(self):
        food,doors=observe(7,60)
        previous=None
        for name,gate in doors.items():
            self.assertTrue((gate.sum(2)==52).all())
            self.assertTrue((food.sum(2)==52).all())
            matches=bursts(gate)==bursts(food)
            self.assertTrue((matches.sum(1)==dict(same=16,random=8,opposite=0)[name]).all())
            ids=np.sort(np.packbits(gate,axis=-1).view(np.uint64).reshape(60,4,4),axis=-1)
            if previous is not None:
                np.testing.assert_array_equal(ids,previous)
            previous=ids
        for name in ("middle","early3","shuffle","begin"):
            a,g=curriculum(7,60,name)
            self.assertTrue((g.sum(2)==52).all())
            np.testing.assert_array_equal(g[:,4:],doors["same"][:,4:])
            np.testing.assert_array_equal(a,food)

    def test_two_cues(self):
        senses,gates=data(6,80)
        for j,g in enumerate(gates):
            np.testing.assert_array_equal(bursts(senses[:,:,j]),bursts(g))
            unrelated=bursts(senses[:,:,1-j])
            for a,b in np.ndindex(2,2):
                self.assertTrue((((unrelated==a)&(bursts(g)==b)).sum(1)==4).all())

    def test_history_matches_uncompressed(self):
        food,g=observe(3,4)
        gate=g["opposite"]
        y=gate[0,0].astype(int)
        counts,hit=outcomes(gate)
        actual=np.zeros((2,len(LAGS)))
        for i in range(1,64):
            h=np.pad(2*y[max(0,i-4):i]-1,(max(0,4-i),0))
            k=np.flatnonzero((LAGS==h).all(1)).item()
            actual[:,k]+=[1,y[i]]
        np.testing.assert_allclose([counts[0,0],hit[0,0]],actual/(16*63),atol=1.e-7)
        w=initial(11,4)[0][0]
        x=np.lib.stride_tricks.sliding_window_view(food[0,0].astype(float)*2-1,3)
        direct=np.tanh(x@w[:3]+w[3]).mean(0)
        compressed=frequencies(food)[0,0]@np.tanh(WINDOW@w[:3]+w[3])
        np.testing.assert_allclose(direct,compressed,atol=1.e-6)

    def test_learning_is_individual(self):
        food,g=observe(52,8)
        w=initial(8,8)
        z=fit(w,food,g["same"],steps=5)
        g["same"][0]=False
        y=fit(w,food,g["same"],steps=5)
        for a,b in zip(z,y):
            np.testing.assert_array_equal(a[1:],b[1:])
            self.assertFalse(np.array_equal(a[0],b[0]))

    def test_saved(self):
        for seed in ORIGINAL+REPEAT:
            b=Start(seed)
            for group in ("split","tied","cold","same","random","opposite"):
                with np.load(OUT/f"doors-{seed}-{group}.npz") as z:
                    t=z["track"]
                    self.assertTrue(t[:,:,:,:8,3].all())
                    self.assertTrue((np.diff(t[:,:,:,:,3].astype(int),axis=3)<=0).all())
                    np.testing.assert_array_equal(t[:,1,:,:7],t[:,2,:,:7])
                    np.testing.assert_array_equal(t[:,1,:,7,0],t[:,2,:,7,0])
                    np.testing.assert_array_equal(t[0,:,:,:7],t[1,:,:,:7])
                    if group=="split":
                        np.testing.assert_array_equal(t[0],t[1])
                    if seed==ORIGINAL[0]:
                        for arm in (0,1):
                            q,r=trial(b,make(b,group,arm),"once")
                            np.testing.assert_allclose(q,z["forecast"][arm,1],atol=1.e-8)
                            np.testing.assert_array_equal(r,t[arm,1])


if __name__=="__main__":
    unittest.main()
