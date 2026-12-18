from copy import deepcopy
import unittest
import numpy as np

from live_transfer import grow, equip, ARMS, MODES, NEW, SEEDS, HERE, Forecast, Live


class TransferTests(unittest.TestCase):
    def test_continuation(self):
        bodies,d = grow(12201,n=128)
        a,b = bodies.values()
        shared = a.env.alive & b.env.alive
        self.assertTrue(shared.any())
        x = equip(a,b)
        self.assertEqual(x.env.t,560)
        for k in ("hand","energy","_stomach","alive","x","y","food"):
            np.testing.assert_array_equal(getattr(a.env,k),getattr(x.env,k))
        for k in ("link","wins","w","u"):
            np.testing.assert_array_equal(getattr(a.agent,k),getattr(x.agent,k))
        np.testing.assert_array_equal(x.agent.memory.hist,a.agent.memory.hist)
        for k in ("w","u","b"):
            new = getattr(x.agent.memory,k)
            np.testing.assert_array_equal(new[shared],getattr(b.agent.memory,k)[shared])
            np.testing.assert_array_equal(new[~shared],getattr(a.agent.memory,k)[~shared])
        old = deepcopy(a.agent).probs(a.obs)
        new = deepcopy(x.agent).probs(x.obs)
        np.testing.assert_allclose(old[:,:2].sum(1),new[:,:2].sum(1),atol=1e-7)
        np.testing.assert_array_equal(old[:,2:],new[:,2:])
        np.testing.assert_array_equal(new,Live.probs(deepcopy(x.agent),x.obs))
        np.testing.assert_array_equal(old,Forecast.probs(deepcopy(a.agent),a.obs))

    def test_all_endpoints(self):
        for seed in (*SEEDS,*NEW):
            with np.load(HERE/f"transfer-{seed}.npz") as d:
                np.testing.assert_array_equal(d["both"],d["cluster_adult"] & d["scatter_adult"])
                for b in ARMS:
                    for s in ARMS:
                        for m in MODES:
                            k = f"{b}_{s}_{m}_"
                            after,probe = d[k+"after"],d[k+"probe"]
                            self.assertEqual(len(after),1024 if b==s else int(d["both"].sum()))
                            self.assertTrue(((after==0) | ((probe>560)&(after>probe+6))).all())
                            self.assertTrue((d[k+"after_alt"]<=(after>0)).all())
                            np.testing.assert_array_equal(d[k+"alive"],d[k+"death"]==0)


if __name__=="__main__":
    unittest.main()
