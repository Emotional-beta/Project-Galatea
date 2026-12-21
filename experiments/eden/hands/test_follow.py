import unittest
from follow import (load_source,restore,Continue,events,anchor,token,BEGIN,TEST,eq,np,JOBS,
                    old_rows,DAYS,END,DAY)
from follow_score import assess,after,WEEK


class Tests(unittest.TestCase):
    def test_all_seams(self):
        active,pending = 0,0
        for s,a in JOBS:
            name = token(s,a)
            p,t,e,z,ref = load_source(name,"linked")
            m = restore(p,t,e,"linked")
            y = Continue(p,t,m)
            eq(y.last,t["last"])
            eq(y.loaded,t["loaded"])
            eq(y.m.opened,t["opened"])
            eq(y.m.own,t["own"])
            for i in range(len(p.ids)):
                if m.prefix[i]:
                    eq(m.prefix[i],z["op"][i,-len(m.prefix[i]):])
                    active += 1
            pending += int((y.last>=0).sum())
            for i,r in enumerate(old_rows(s,a)):
                ev = events(z["op"][i],z["drop"][i],r["pattern"])
                self.assertEqual(anchor(ev),(int(r["copy_tick"]),int(r["omit_tick"])))
        self.assertEqual((active,pending),(40,15))

    def test_cross_midnight(self):
        op = np.full(DAY+13,-1,"i1")
        op[DAY-2:DAY+2]=[1,1,0,1]
        op[DAY+4:DAY+6]=[0,1]
        op[DAY+10:DAY+12]=[0,1]
        d = np.zeros_like(op,bool)
        d[[DAY+1,DAY+5,DAY+11]]=True
        ev=events(op,d,"1101")
        self.assertEqual(anchor(ev),(BEGIN-2,BEGIN+4))
        self.assertEqual(after(ev,BEGIN+4)["next_direct"],1)
        self.assertEqual(assess(ev,"1101")["copies"],0)

    def test_sustained(self):
        ev=[(WEEK+j,"01",True,False,True) for j in (1,5,10)]
        self.assertEqual(assess(ev,"1101")["stable"],0)
        ev.append((WEEK+DAY,"01",True,False,True))
        self.assertEqual(assess(ev,"1101")["stable"],1)
        ev.append((END-1,"1",False,False,False))
        self.assertEqual(assess(ev,"1101")["stable"],0)

    def test_fixed_read(self):
        p,t,e,z,ref=load_source(token(46501,"stable"),"frozen")
        m=restore(p,t,e,"frozen")
        h=list(m.paths)
        for tick in range(BEGIN,BEGIN+90):
            m.update(65,tick,0,-1)
        self.assertEqual(h,m.paths)
        self.assertTrue((m.own["tick"][65]>=BEGIN).any())
        eq(m.fixed_own,t["own"])
