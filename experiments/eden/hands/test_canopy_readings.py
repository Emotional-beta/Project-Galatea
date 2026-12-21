import unittest
from canopy_readings import np,old_sight,switches,CYCLE as L


class Reading(unittest.TestCase):
    def test_earlier_cycle_and_cutoff(self):
        z = dict(awake=np.ones((2,3*L),bool),dim=np.ones((2,3*L),bool),
                 truth=np.zeros((2,3*L),int),actor=np.full((2,3*L),-1))
        z["dim"][:,L-1] = False
        z["awake"][1,L-1] = False
        z["truth"][:,:L] = 1
        z["actor"][0,L+2] = 9
        z["actor"][1,L+1] = 8
        z["dim"][0,L+5] = False
        prior,alone = old_sight(z,np.array([0,1,0]),np.array([1,1,L+1]))
        np.testing.assert_array_equal(prior,[1,-1,0])
        np.testing.assert_array_equal(alone,[True,False,True])

    def test_switch(self):
        a = np.array([0,1,-1,0,2,2,0])
        b = np.array([1,0,1,3,2,3,1])
        counts = switches(a,b,np.arange(7)<6)
        self.assertEqual(counts,dict(changed=5,reversed=2,only_original_go=1,
                                     only_other_go=1,other=1))


if __name__=="__main__":
    unittest.main()
