import unittest
from glimpse_boundary import np, measured, delay


class Boundary(unittest.TestCase):
    def test_opposite_colors_and_replacement(self):
        x = dict(truth_old=np.array([0,1,0]),truth_new=np.array([0,1,1]),
                 p_stay=np.array([.2,.8,.2]),p_fresh=np.array([.4,.6,.4]),
                 q_stay=np.array([.3,.7,.3]),q_fresh=np.full(3,.5))
        r = measured(x)
        for k,v in (("p_gap",.2),("effect_stay",.1),("effect_fresh",.1),("effect_gap",0.),
                    ("gain_stay",.05),("gain_fresh",[.09,.09,-.11])):
            np.testing.assert_allclose(r[k],v,atol=1e-15)

    def test_delay_includes_final_tick(self):
        visible = np.zeros((2,2,15),bool)
        visible[0,0,1:] = True
        visible[0,1,14] = True
        visible[1,0,11] = True
        np.testing.assert_array_equal(delay(visible),[[1,14],[11,-1]])


if __name__=="__main__":
    unittest.main()
