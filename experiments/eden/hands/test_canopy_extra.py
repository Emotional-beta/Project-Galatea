import unittest
from canopy_base import np,eq
from canopy_meals import uptake
from canopy_extra import measures,following_pair,report


class AuxiliaryTests(unittest.TestCase):
    def test_boundary_and_delayed_digest(self):
        z = np.zeros((2,48,16))
        z[0,22,0]=5
        z[0,23,[0,5]]=[5,11]
        z[0,25,12]=28
        z[1,23,0]=19
        z[1,24,[0,5]]=[19,12]
        z[1,26,12]=4
        data = dict(id=np.array([0,1,1]),tick=np.array([122,123,147]),endpos=np.array([5,19,0]),
                    truth=np.array([0,0,1]),fertile=np.zeros(3,int),
                    opts=np.array([[0,1],[1,0],[-1,1]]))
        out = uptake(data,z,np.zeros((2,48),bool),100)
        eq(out["meal_tick"],[123,124,-1])
        eq(out["ate_here"],[1,0,0])
        eq(out["replenishment"],[28,4,0])
        eq(out["minutes"],[10,10,-1])
        eq(out["step_gain"],[2,-2,-1])
        later = np.zeros((1,160,16))
        later[0,0,0] = 5
        later[0,150,5] = 11
        later[0,152,12] = 28
        single = {k:a[:1] for k,a in data.items()}
        eq(uptake(single,later,np.zeros((1,160),bool),122)["minutes"],1500)

    def test_log_estimate(self):
        d = dict(id=np.array([5,5,5]),truth=np.array([1,0,1]),fertile=np.array([1,1,1]),
                 actor=np.array([5,-1,6]),block=np.array([2,3,3]),landing=np.array([5,5,-1]),
                 partner=np.array([1,2,1]),opposite=np.array([False,True,False]),
                 prob=np.array([.75,.25,.5]),probe=np.array([.75,.25,.5]),
                 opts=np.array([[0,1,1],[1,0,1],[0,0,0]]),now=np.full(3,.5),blind=np.full(3,.5))
        z=measures(d,np.array([5,6]))
        np.testing.assert_allclose(z["all_bits"],[2*np.log2(1.5)/3,0])
        eq(z["all_advantage"],[.125,0])
        eq(z["arrival_n"],[2,0])
        paired=following_pair(d,np.array([5,6]))
        eq(paired["follow_difference"],[2,0])
        eq(paired["pair_cells"],[1,0])
        row = {prefix+k:v[0] for prefix in ("linked_","separate_") for k,v in (z|paired).items()}
        row["separate_all_n"] = 7
        rows = [dict(row,group=g,seed=i,id=0,cluster=str(i))
                for i,g in enumerate(("initial","replication"))]
        out = report(rows)
        count = {r["metric"]:r["count"] for r in out if r["group"]=="initial" and r["subset"]=="all"}
        self.assertEqual((count["bits"],count["independent_bits"]),(3,7))


if __name__=="__main__":
    unittest.main()
