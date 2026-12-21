"""Preflight uses constructed histories and disposable copies only."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from elder import G, read_world, installation, Orchard, archive, validate, token, np
from device import policy, predicted, empty, mechanism, Household, START


class Integrity(unittest.TestCase):
    def test_order(self):
        pages = empty(4)
        first = np.array([0,0,1,1])
        second = np.array([0,1,0,1])
        for rule in (0,1):
            np.testing.assert_array_equal(mechanism(rule,first,second),
                                          [False,not rule,bool(rule),False])
        for i in range(4):
            pages[i,0] = (18,first[i],second[i],0)
        args = (np.full(4,40), np.zeros(4), np.full((4,2),20))
        freq = predicted(pages)
        for last, choice in ((first,second),(np.full(4,-1),first)):
            prob = policy(freq,last,*args)
            np.testing.assert_array_equal(prob.argmax(1),choice)
            assert (prob>0).all()
            np.testing.assert_allclose(policy(predicted(empty(4)),last,*args),
                                       np.tile([1/6,1/6,4/6],(4,1)))
            np.testing.assert_allclose(policy(freq,last,args[0],np.full(4,24),args[2]),
                                       np.tile([1/6,1/6,4/6],(4,1)))

    def test_checkpoint(self):
        seed,arm = 12908,"stable"
        name = token(seed,arm)
        def fresh():
            w = read_world(seed,arm,G)
            p = w[0]
            dev = installation(p,False)
            # Artificial fixture at a fruit tree with empty hands and no sleep pressure.
            p.y.pos[:] = p.tree[p.y.r,dev["kind"]]
            p.asleep[:] = False
            p.s[:] = .1
            p.spill += p.y.energy-58
            p.y.energy[:] = 58
            p.stock[:] = 3
            return (*w[:-1], dev)

        def segment(w,n,folder):
            p,_,eyes,_,_,room,_,dev = w
            t = Orchard(p,n,eyes,room,dev)
            if p.tick <= START+2:
                t.random_tool[:,START+2-p.tick] = .01
            t.advance(p)
            validate(p,t,room,dev)
            archive(w,t,folder,name)
            return t
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            t = segment(fresh(),9,d/"one")
            a = segment(fresh(),3,d/"a")
            w = read_world(seed,arm,d/"a")
            assert (w[-1]["last"]>=0).any()
            b = segment(w,6,d/"b")
            for key in ("op","phase","eat","drop","trace","view","intent"):
                np.testing.assert_array_equal(getattr(t,key),np.concatenate(
                    (getattr(a,key),getattr(b,key)),axis=1))
            one = read_world(seed,arm,d/"one")
            two = read_world(seed,arm,d/"b")
            for s1,s2 in zip(one[1:],two[1:]):
                for key in s1:
                    if key != "body_hash":
                        np.testing.assert_array_equal(s1[key],s2[key],err_msg=key)
            assert t.drop.any()
            # Disable both new controls to recover the old body exactly.
            old,other = fresh(),fresh()
            base = Household(old[0],9,old[2],prior=old[5]).advance(old[0])
            u = Orchard(other[0],9,other[2],other[5],other[-1])
            u.random_tool.fill(1.)
            u.advance(other[0])
            np.testing.assert_array_equal(base.trace,u.trace)


if __name__=="__main__":
    unittest.main()
