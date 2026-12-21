import unittest
from sight import observe, recall, W, np, UNSEEN
from apprentice import lookup,empty,policy
from meeting import Y
from daylife import Days


class SightTest(unittest.TestCase):
    def test_hidden_and_identity(self):
        n=6
        pos = np.full((n,W),12)
        sleep = np.zeros((n,144),bool)
        frame = {k:np.zeros_like(pos) for k in
                 ("contact","travel_left","travel_right","before","after")}
        frame["before"][:] = frame["after"][:] = -1
        frame["after"][:5,1]=1
        frame["contact"][:,:2] = [-1,1]
        frame["travel_left"][:,0]=1
        frame["travel_right"][:,1]=-1
        pos[2,:2] = 10
        pos[3,0] = 2
        sleep[4,1] = True
        wheel = np.array([-1,1,-1,-1,-1,-1])
        frame["travel_left"][1,0] = -1
        frame["travel_right"][1,1] = 1
        for c in Y["groups"]:
            a = observe(frame,pos,sleep,np.full(n,11),wheel,c)
            f,count = recall(a)
            assert (a[3,0]["contact"]==UNSEEN and a[4,1]["after"]==UNSEEN)
            assert not f[3:].any()
            if c in ("solo","fruit"):
                assert not count.any()
            else:
                assert f[0,0,1,1]==f[1,1,0,1]==1
                assert f[2].any()==(c=="full") and count[5].sum()==1
        # A contrary personal touch takes priority but does not erase observation.
        old = f.copy()
        own = empty(n)
        own[0,0]=(91,0,1,-1)
        assert not lookup(own,f)[0].any()
        np.testing.assert_array_equal(old,f)
        q=policy(f,np.full(n,-1),np.full(n,64),np.zeros(n),np.full((n,2),28))
        np.testing.assert_allclose(q,np.tile([1/6,1/6,4/6],(n,1)))

    def test_tools(self):
        from apprentice import Test
        from meeting import OUT
        # Test physical availability only on a temporary, modified copy.
        p=Days.load(OUT/"birth/days-stable-46501.npz")
        n=len(p.ids)
        p.y.pos[:]=11
        p.y.obj[:]=[6,8]
        p.y.energy[:]=56
        p.startE[:]=56
        p.s[:]=.1
        p.stock[:]=2
        from sight import FRAME
        pages=np.full((n,96),UNSEEN,dtype=FRAME)
        t=Test(p,np.full(n,11),np.ones(n,int),np.arange(n)%2,pages)
        t.draw[:,:2]=np.where((np.arange(n)%2)[:,None],[[.2,.05]],[[.05,.2]])
        t.run(p)
        assert t.drop[:,1].all()
        assert not t.other.any()
        assert (pages["tick"]==UNSEEN).all()


if __name__=="__main__":
    unittest.main()
