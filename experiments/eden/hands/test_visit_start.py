"""004-E. Eligibility, clock, sensory equivalence and the unchanged path."""
import unittest
from visit_base import *
from visit_kernel import (KID_KEY, CENTER, WIDTH, ALLOWED, child_turn, restricted,
                          DIR, D, G, KEY, SITE, probability, choose, projection)
from visit_health import measure, behavior
from visit_child import Children,Feeling
from sensation import bodily_cost


class Entry(unittest.TestCase):
    def test_assignment(self):
        a = assign()
        self.assertEqual(len(a),1152)
        for arm in ("stable","replay","change"):
            for b in range(BLOCKS):
                group = [x for x in a if x["arm"]==arm and x["block"]==b]
                self.assertEqual(len(group),96)
                self.assertEqual(len({x["cluster"] for x in group}),96)
                self.assertEqual(len({(x["elder_seed"],x["elder_id"]) for x in group}),96)

    def test_equivalence(self):
        bins = np.tile([10,14],(25,1))
        pos,raw = np.nonzero(D!=np.arange(25)[:,None])
        u = np.random.default_rng(9043).random(len(pos))
        h = np.zeros((len(pos),9,4),"i4")
        blank = np.arange(len(pos))%9
        a,mask,prob = child_turn(pos,bins[pos],raw,u,blank,h)
        eq(a,raw)
        eq(prob.sum(1),1.)
        h[:,0,0] = 50
        a,_,p = child_turn(pos,bins[pos],raw,u,np.full(len(pos),9),h)
        eq(a,raw)
        def region(to):
            return np.select([to==10,to==14,to>=20,np.isin(to,[2,7])], [0,1,2,3],4)
        for k in range(4):
            selected = ALLOWED[mask,k]
            eq(region(D[pos,raw])[selected],region(D[pos,k])[selected])
        assert (WIDTH[mask][CENTER[pos]]<4).all()
        active = np.arange(4)
        h = np.tile(np.arange(4),(4,9,1))
        a,prob = restricted(np.full(4,15),active,u[:4],np.zeros(4,int),h)
        np.testing.assert_allclose(prob,probability(h[:,0]),atol=1e-15)
        eq(a,choose(probability(h[:,0]),(active+u[:4])/4))

    def test_projection(self):
        cells = np.flatnonzero(SITE>=0)
        none = np.zeros(len(cells),int)
        eq(projection(cells,cells,none,none),9)
        eq(projection(cells,cells,none,1-none),KEY[cells])
        eq(projection(cells,none,none,none),KEY[cells])
        eq(KID_KEY[[6,7,8,11,12,13,16,17,18]],[2,1,0,5,4,3,8,7,6])

    def test_cost_and_closed_attempt(self):
        t = np.arange(SPAN)
        z = dict(begin=BEGIN,trace=np.zeros((1,SPAN,16)),op=np.full((1,SPAN),-1,"i1"),
                 drop=np.zeros((1,SPAN),bool),phase=np.full((1,SPAN),-1,"i1"),
                 eat=np.zeros((1,SPAN),bool))
        z["trace"][0,:,6] = 30+6*np.cos(t/12)
        z["trace"][0,:,7] = 50+25*np.sin(t/14)
        z["op"][0,OPEN:OPEN+5] = [1,-1,0,1,-1]
        z["phase"][0,OPEN:OPEN+5] = [1,-1,0,1,-1]
        z["drop"][0,[OPEN,OPEN+3]]=True
        z["eat"][0,[OPEN+1,OPEN+4]]=True
        row, = measure(z,[0])
        self.assertEqual([row["after_"+k] for k in ("completed","repeated","success","fresh","old_bites")],
                         [1,0,1,1,1])
        curve = z["trace"][0,:,6:8].copy()
        curve[:,1] /= 100
        x = [bodily_cost(curve[j:j+12],23904+j) for j in range(0,SPAN,12)]
        self.assertAlmostEqual(row["all_cost"],sum(x)/SPAN)

    def test_blind_original_subbatch(self):
        # One identical day in scratch memory, no modification of any saved row.
        check_snapshot(PLAN)
        a,b = [Children(46501,"stable","blind",0) for k in range(2)]
        ids = [41,2,118]
        c = Children(46501,"stable","blind",0,ids)
        q = Feeling(a.p,a.t,a.m,a.tape,True).run(a.p)
        for j in range(DAY):
            b.step(j,np.full(128,9))
            c.step(j,np.full(len(ids),9))
        for k,v in q.raw().items():
            if k=="begin":
                continue
            eq(v,b.logs[0][k],err_msg=k)
            eq(v[ids],c.logs[0][k],err_msg=k)
        eq(b.h,0)
        eq(c.h,0)
        for key in ("pos","obj","hist","memory","energy","at","m","u","v"):
            eq(getattr(a.p.y,key),getattr(b.p.y,key))


if __name__=="__main__":
    unittest.main()
