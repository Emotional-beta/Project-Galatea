"""004-D. Synthetic windows, causal order, exposure and paired weighting."""
import unittest

from neighbor_eye import *
from neighbor_score import record,train_data,estimate,EVENT,MODELS,aggregate
from neighbor_life import JOBS


def trial():
    n,steps = 4,CUT-BEGIN
    z = dict(pos=np.full((n,steps),12,"i1"),trace=np.zeros((n,steps,16),"f4"),
             full=np.zeros((n,steps),bool),eat=np.zeros((n,steps),bool),begin=BEGIN)
    z["pos"][1,1] = 5
    z["pos"][1,9] = 19
    z["trace"][...,0] = following(z["pos"],12)
    z["trace"][...,8:10] = 3
    z["trace"][...,10:12] = [5,19]
    for t,k in ((1,0),(6,0),(9,1)):
        z["trace"][1,t,5] = 11+k
        z["trace"][1,t:24,8+k] -= 1
        z["trace"][1,24:48,8+k] = 2 if k==0 else 3
    z["eat"][1,6] = True
    z["full"][1,3:7] = True
    z["trace"][0,9,5] = 13
    z["pos"][3,DAY+1] = 0
    z["trace"][3,DAY,0] = 0
    return (z,np.zeros(n,"i1"),np.full((n,2),3),np.array([[1,0,3,2],[3,2,1,0]]),
            np.zeros(n,"i1"),np.array([2,7,3,4],"i1"))


class Windows(unittest.TestCase):
    def test_rosters(self):
        seen = set()
        for seed in sorted(set(s for s,a in JOBS)):
            records,p,shift,marks = roster(seed)
            eq(timetable(shift,END-CUT,True),1-timetable(shift,END-CUT,False))
            self.assertEqual(sum(r["collision"] for r in people(seed)),{46501:8,46502:2,46503:10}[seed])
            seen.update(r["cluster"] for r in records)
        self.assertEqual(len(seen),96)

    def test_visibility(self):
        v = observe(*trial())
        self.assertEqual(v["fruit"][0,1],0)
        self.assertEqual(v["fruit_test"][0,0],0)
        self.assertEqual(v["fruit"][0,6],-1)
        self.assertEqual(v["fruit"][0,9],-1)
        self.assertEqual(v["fruit_test"][0,8],-1)
        self.assertEqual(v["move"][0,0],1)
        self.assertEqual(v["move"][0,3],0)
        self.assertEqual(v["move"][0,DAY],-1)
        self.assertEqual(v["mark"][0,DAY+1],-1)
        eq(v["move"][:,DAY-1::DAY],-1)

    def test_causal_and_swapped(self):
        z,kind,stock,p,phase,marks = trial()
        v = observe(z,kind,stock,p,phase,marks)
        log,memory,f = fit(v,BEGIN)
        eq(log["fruit_live"][0,:2],.5)
        self.assertLess(log["fruit_live"][0,2],.5)
        self.assertEqual(log["fruit_recall"][0,2],1+BEGIN)
        self.assertEqual(log["fruit_live"][0,9],-1)
        self.assertEqual(memory["fruit_counts"][0].sum(),1)
        eq(f["fruit"][:,0],.5)
        eq(f["fruit"][0,:,7,:,BLEND],f["fruit_swap"][0,:,4])
        self.assertEqual(log["move_live"][0,0],.5)
        self.assertGreater(log["move_live"][0,1],.5)
        # The same prefix must produce the same forecast before a changed outcome.
        tick = np.arange(18)[None,:]
        initial = np.zeros_like(tick)
        labels = initial.copy()
        labels[0,6:] = 1
        _,original,_ = learn(tick,initial,initial,initial)
        _,changed,_ = learn(tick,initial,initial,labels)
        eq(original["live"][:,:7],changed["live"][:,:7])
        self.assertNotEqual(original["live"][0,7],changed["live"][0,7])
        # A fresh test point reads the frozen map before learning from the test row.
        s = {k:a[:,:END-CUT] for k,a in v.items()}
        live,_,_ = fit(s,CUT,memory)
        for task in TASKS:
            eq(live[task+"_live"][0,0],f[task][0,-1,7,0,BLEND])
            own = train_data(v,task)[2]
            ev = record(dict(s,**live),task,f,p,marks,own)
            eq(ev["p"][:,0],.5)
            self.assertEqual(ev["tick"][0],CUT)
        eq(ev["p"][0,-1,0],live["move_live"][0,0])

    def test_same_texture(self):
        args = trial()
        args[-1][3] = args[-1][1]
        _,_,f = fit(observe(*args),BEGIN)
        for task in TASKS:
            eq(f[task][0,:,7,:,BLEND],f[task+"_swap"][0,:,7])
            eq(f[task][0,:,7,:,BLEND],f[task+"_merged"][0])

    def test_equal_partners(self):
        a = np.zeros(10,EVENT)
        b = np.zeros(1,EVENT)
        a["y"] = 1
        main = estimate((a,b),"main")
        eq(main[0],.5)
        eq(main[1],[10,1])
        eq(estimate((a,b),"balanced")[1],[1,1])
        a["start"][:-2] = 5
        eq(estimate((a,b),"matched")[1],[2,1])
        b["scene"] = 2
        self.assertIsNone(estimate((a,b),"matched"))
        row = aggregate({},"main","both",[main,(np.zeros(len(MODELS)),[2,8])])
        self.assertEqual(row["actual"],.25)
        self.assertEqual((row["n0"],row["n1"]),(12,9))


if __name__=="__main__":
    unittest.main()
