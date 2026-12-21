import unittest
from types import SimpleNamespace
from glimpse_base import (readnp, file_plan, layout, source, JOBS, eq, STUDY, RHYTHMS, QUERY,
                          np, previous, token, CYCLE, BEGIN, SPAN, Y, G)
from glimpse_life import Garden,opening


class Environment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seed,cls.arm = JOBS[0]
        cls.m = readnp(file_plan(cls.seed,0))

    def test_potential_draws(self):
        m = self.m
        same_schedule,target = None,None
        for c in STUDY:
            truth,view = layout(m,c)
            n = len(truth)
            truth,view = (a.reshape(n,-1,CYCLE) for a in (truth,view))
            eq(view.sum(2),4)
            when = np.broadcast_to(np.arange(CYCLE),view.shape)[view].reshape(n,-1,4)
            eq(when,RHYTHMS[m["rhythm"]])
            kept = truth[view].reshape(n,-1,4)
            eq(kept,np.where(source(m,c)[:,:,None],m["draws"][:,:,:4],m["draws"][:,:,:1]))
            eq(truth[:,:,QUERY:],np.broadcast_to(m["draws"][:,:,4,None],truth[:,:,QUERY:].shape))
            if c=="linked":
                same_schedule,target = view,truth[:,:,QUERY:]
            else:
                eq(view,same_schedule)
                eq(truth[:,:,QUERY:],target)
        eq(source(m,"linked"),~source(m,"reverse"))
        self.assertTrue((source(m,"mixed")!=source(m,"linked")).any())

    def test_visibility_resets(self):
        dark = np.array([1,1,1,0],bool)
        opened = np.zeros_like(dark)
        eyes = []
        for j in range(24):
            scheduled = np.full_like(dark,j in (0,3,5,8))
            near = np.array([j==2,j==12,j==9,False])
            opened = opening(dark,opened,j,scheduled,near)
            eyes.append(opened)
        eq(np.flatnonzero(np.array(eyes)[:,0]),[0,2,3,5,8,20,21,22,23])
        eq(np.flatnonzero(np.array(eyes)[:,1]),[0,3,5,8,*range(12,24)])
        eq(np.flatnonzero(np.array(eyes)[:,2]),[0,3,5,8,*range(9,24)])
        self.assertTrue(np.array(eyes)[:,3].all())

    def test_hidden_rearrangement_is_unseen(self):
        # Isolated sensory read only. The copies do not move, eat or write an archive.
        a,b = [Garden(self.seed,self.arm,0,c,self.m) for c in ("linked","reverse")]
        self.assertEqual(previous("reverse",0),G.folder("linked",G.BLOCKS-1))
        old = readnp(previous("linked",0)/"net"/token(self.seed,self.arm))
        self.assertEqual(a.p.tick+Y["days_start"],BEGIN)
        for k in a.state:
            eq(a.state[k],old[k])
            eq(a.state[k],b.state[k])
        eq(a.u,b.u)
        b.truth[:,QUERY] ^= 1
        for v in (a,b):
            v.p.y.pos[:] = 12
            v.p.stock[:] = 2
            v.p.asleep[:] = False
            v.sense(v.p,QUERY,SimpleNamespace(kind=v.t["kind"],loaded=v.t["loaded"]))
            eq(v.dim[:,QUERY],self.m["dark"])
        use = self.m["dark"]
        eq(a.output[use,QUERY],b.output[use,QUERY])
        eq(a.peer_prediction[use,QUERY],b.peer_prediction[use,QUERY])
        for k in a.state:
            eq(a.state[k][use],b.state[k][use])
        self.assertFalse(np.array_equal(a.state["trace"][~use],b.state["trace"][~use]))


if __name__=="__main__":
    unittest.main()
