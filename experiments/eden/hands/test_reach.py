"""004-F. Controlled checks in memory before any natural presentation."""
import unittest
from copy import deepcopy
from reach_base import *
from reach_plate import aligned, differences, choose_shape, Plate
from reach_house import previous, records_for, Table, Orchard
from reach_child import Children
from sensation import Feeling
from reach_health import bootstrap
from reach_score import proof
from visit_kernel import G


class Check(unittest.TestCase):
    def test_four_placements(self):
        cases = np.arange(4)
        eq(aligned(cases),[1,0,0,1])
        eq(aligned(cases^1),~aligned(cases))
        eq(aligned(cases^2),~aligned(cases))
        h = np.zeros((2,4,2),"i4")
        p0,p = choose_shape(np.zeros((2,6),"i4"),np.zeros(2),h)
        np.testing.assert_allclose(p,.1)
        eq(differences(p),0.)
        h[0,[1,2],1] = 20
        h[0,[0,3],0] = 20
        h[1] = h[0,::-1,::-1]
        p0,p = choose_shape(np.zeros((2,6),"i4"),np.zeros(2),h)
        assert differences(p)[0]>0>differences(p)[1]
        eq(differences(p[:,::-1]),differences(p))
        np.testing.assert_allclose(differences(p[:,cases^2]),-differences(p))

    def test_clock_and_old_child(self):
        a,b = (Children(46502,"replay","linked",0) for i in range(2))
        c = Children(46502,"replay","linked",0,[31,3,2])
        eq(c.h0,a.h0[[31,3,2]])
        assert a.h0.sum()>0
        before = Feeling(a.p,a.t,a.m,a.tape,True).run(a.p)
        for x in (b,c):
            plate = Plate(x,np.zeros(len(x.p.ids),bool))
            off = np.zeros(len(x.p.ids),bool)
            for j in range(DAY):
                plate.step(x,j,np.full(len(off),9),off)
            eq(plate.loaded,False)
            eq(x.table_eat,False)
            eq(x.h0,x.h)
            for k,item in before.raw().items():
                if k!="begin":
                    eq(item[x.p.ids],x.logs[0][k])
        eq(a.p.y.at,22732800+DAY*600)

    def test_bite_is_not_a_reward_or_a_second_fruit(self):
        # Isolate the child at the first decision with a known high-value food.
        source = Children(46501,"stable","linked",0)
        ids = np.flatnonzero(source.kind==source.p.first)[:8]
        results = []
        for action in (False,True):
            x = Children(46501,"stable","linked",0,ids)
            p = x.p
            plate = Plate(x,np.ones(len(ids),bool))
            plate.picture[:,0] = 1  # fruit right, opening left
            p.stock[:] = 3
            off = np.full(len(ids),9)
            act = np.full(len(ids),action)
            plate.step(x,0,off,act)
            assert not x.bite.any()
            p.y.pos[:] = 7
            p.y.energy[:] = 27
            p.asleep[:] = False
            p.s[:] = .1
            p.pending[:] = -1
            p.expected[:] = p.calories[:] = 0.
            p.belief[:] = 4.
            p.belief[p.y.r,x.kind] = 28.
            p.stock[:] = 3
            plate.step(x,1,off,act)
            eq(x.bite,action)
            eq(p.stock[p.y.r,x.kind],3-int(action))
            eq(plate.hold,not action)
            for j in (2,3):
                plate.step(x,j,off,act)
            assert not plate.hold.any()
            eq(x.day.trace[:,3,12],28 if action else 0)
            results.append(plate.open_read[:,0])
        eq(results[0],results[1])

    def test_table_choice_and_blank_read(self):
        s,arm,b = 12908,"stable",0
        world,_,counts = previous(s,arm,b)
        p,_,eyes,_,_,room,_,tool = world
        people = records_for(s,arm,b)
        t = Table(p,eyes,room,tool,people,b,counts)
        h = t.hosts
        n = len(h)
        p.y.pos[h] = G.index[-9,-9]
        t.close = np.zeros(len(p.ids),bool)
        t.offered[:,0] = True
        t.empty[:,0] = True
        t.flick[h,0] = t.gate[h,0] = False
        t.sky[:,0] = 4
        t.gaze[h,0] = 3
        t.pic[:,0] = np.arange(n)%4
        t.roll[:,0] = .30
        t.habit[h,4,3] = 0
        p.routine[h,0] = 0
        for pos in (1,2):
            t.wheel[h,4,3,pos,1] = 100
        for pos in (0,3):
            t.wheel[h,4,3,pos,0] = 100
        t.wheel0[:] = t.wheel
        used = t.hand(p,np.ones(len(p.ids),bool))
        eq(t.chosen[:,0],~aligned(t.pic[:,0]))
        eq(t.chosen[:,0],used[h])
        eq(t.control[:,0],False)
        assert t.allowed[:,0].all()
        proof(dict(ids=p.ids[h],allowed=t.allowed,seat=t.seat,other=t.other,level=t.level,
                   wheel=t.wheel[h],wheel0=t.wheel0[h],pre=t.pre,alone=t.alone,
                   q=t.q,hide=t.hide,base=t.base,chosen=t.chosen,empty=t.empty,
                   dish_picture=t.pic,elder_sky=t.sky,elder_gaze=t.gaze[h],
                   elder_free=np.ones_like(t.sky,bool),dish_loaded=np.ones_like(t.sky,bool)))

    def test_closed_shelf_keeps_adult_history(self):
        s,arm,b = 12908,"stable",0
        world,_,counts = previous(s,arm,b)
        p,_,eyes,_,_,room,_,tool = world
        q = deepcopy(p)
        t = Table(p,eyes,room,tool,records_for(s,arm,b),b,counts)
        t.groups.clear()
        t.movie.fill(0)
        original = Orchard(q,DAY,eyes,room,tool)
        for body,tape in ((p,t),(q,original)):
            cls = type(body)
            body.__class__ = tape.Actor
            try:
                tape.capture(body,DAY)
            finally:
                body.__class__ = cls
        for k in ("trace","view","op","drop","eat","raw_dir","probs","unif","intent"):
            eq(getattr(t,k)[:,:DAY],getattr(original,k),err_msg=k)
        eq(t.h,original.h)
        eq(t.wheel,t.wheel0)

    def test_cluster_pairing(self):
        vals, = bootstrap([dict(cluster=i) for i in (1,1,1,2)],np.array([[1],[1],[1],[0]]))
        eq(vals,[.75,0.,1.])


if __name__=="__main__":
    unittest.main()
