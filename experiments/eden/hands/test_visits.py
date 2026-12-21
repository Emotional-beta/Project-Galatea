"""004-E. Check directed paths and controls on known windows before joining lives."""
import unittest
from copy import deepcopy
from visit_base import *
from visit_kernel import KID_KEY, G, KEY, eligible_mask,restricted,probability,choose
from visit_probe import events,Read
from visit_world import previous,Meeting,Orchard,for_house
from visit_stats import bootstrap


def small_loop():
    # Start in the center of each pane. Keep the elder's actual walk left.
    # Give the two directions equally attainable destinations for the child.
    n = 4
    x = G.index[-9,-9]
    left = G.D[x,0]
    assert KEY[x]==4 and KEY[left]==5
    d = {}
    for actor in ("live","child"):
        a = actor=="live"
        s = np.array([[x,left,left,G.D[left,0]]] if a else [[12,12,11,11]])
        act = np.array([[0,10,0,10]] if a else [[10,0,10,10]])
        key = np.array([[4,4,5,5]] if a else [[4,5,5,9]])
        raw = np.array([[0,-1,1,-1]] if a else [[-1,1,-1,-1]])
        u = np.array([[.13,0.,.33,0.]] if a else [[0.,.32,0.,0.]])
        h = np.zeros((1,9,4),"i4")
        h[0,5,0] = h[0,3,1] = 40
        h0 = h.copy()
        chance = np.zeros((1,n,4),"f4")
        z = np.zeros((1,n,16),"f4")
        z[0,:,5] = act
        z[0,:-1,0] = s[0,1:]
        mask = np.array([[0,11,0,0]])
        for j in np.flatnonzero(raw[0]>=0):
            k = key[0,j]
            if a:
                p = probability(h[:,k])
                c = choose(p,u[:,j])
            else:
                c,p = restricted(mask[:,j],raw[:,j],u[:,j],key[:,j],h)
            eq(c,act[0,j])
            chance[0,j] = p
            h[0,k,c[0]] += 1
        row = dict(pos=s,trace=z,key=key,u=u,h0=h0,h=h,raw_dir=raw)
        if a:
            row.update(free=np.array([[True,True,False,False]]),gaze=key,
                       old=np.full_like(key,9),sky=np.array([[4,5,5,9]]),p=chance)
        else:
            row.update(mask=mask,chance=chance)
        d.update({actor+"_"+k:v for k,v in row.items()})
    return d


class Visits(unittest.TestCase):
    def test_three_ticks(self):
        z = small_loop()
        f,b = events(z)
        eq(f["j"],0)
        eq(f["changed"],True)
        eq(f["strict"],True)
        eq(f["child0"],0)
        eq(f["child1"],1)
        eq(f["elder0"],0)
        eq(f["elder1"],1)
        eq(f["replay_child"],0)
        eq(f["replay_elder"],0)
        eq(b["shift"],True)

    def test_no_response(self):
        z = small_loop()
        z["child_h0"][0,3] = z["child_h0"][0,5]
        z["child_h"][0,3] = z["child_h0"][0,5]
        f,_ = events(z)
        eq(f["changed"],False)
        eq(f["strict"],False)

    def test_neighborhood_uncertainty(self):
        rows = [{"cluster":c} for c in ("a","a","a","b")]
        est, = bootstrap(rows,np.array([[1],[1],[1],[0]],float))
        eq(est,[.75,0.,1.])

    def test_hidden_child_replays_old_day(self):
        check_snapshot(PLAN)
        job = (12908,"stable")
        world,_ = previous(*job,0)
        p,_,eyes,_,_,room,_,dev = world
        q = deepcopy(p)
        people = for_house(*job,0)
        t = Meeting(p,eyes,room,dev,people,0,np.zeros((len(people),SPAN),"i1"))
        x = Orchard(q,DAY,eyes,room,dev)
        for body,tape in ((p,t),(q,x)):
            original = type(body)
            body.__class__ = tape.Actor
            try:
                tape.capture(body,DAY)
            finally:
                body.__class__ = original
        for k in ("trace","view","op","drop","eat","raw_dir","probs","unif"):
            eq(getattr(t,k)[:,:DAY],getattr(x,k),err_msg=k)
        eq(t.h,x.h)
        eq(t.gaze[:,:DAY],9)


if __name__=="__main__":
    unittest.main()
