import unittest

from transfer_c import *
from transfer_score import behavior
from sight import XX,YY


class Checks(unittest.TestCase):
    def test_original_states(self):
        total = pending = 0
        for seed,arm in JOBS:
            name = token(seed,arm)
            p,t,m,tape,eyes,use,prev = start(name,"linked")
            eq(t["opened"],m.opened)
            eq(t["own"],m.own)
            eq(p.tree[:,0],5)
            eq(p.tree[:,1],19)
            eq(t["tick"],110448)
            eq(p.tick,16128)
            total += use.sum()
            pending += (t["last"]>=0).sum()
            assert not (t["last"][use]>=0).any()
            rows = sorted((r for r in read(ROOT/"results/young/assignment.csv")
                           if int(r["seed"])==seed),key=lambda r:int(r["id"]))
            eq(t["site"],[24-int(r["site"]) for r in rows])
            eq(t["rule"],[int(r["rule"]) for r in rows])
        self.assertEqual(total,1137)
        self.assertEqual(pending,7)

    def test_layout(self):
        def area(site):
            return np.flatnonzero((abs(XX-XX[site])+abs(YY-YY[site]))<=1)
        for site in (2,22):
            self.assertEqual(len(area(site)),4)
            for old in (11,13):
                self.assertFalse(set(area(site))&set(area(old)))
        name = token(*JOBS[0])
        p,t,_,_,_,use,_ = start(name,"linked")
        for c in ("trees","panel","new","reverse"):
            q,u,_,_,_,_,_ = start(name,c)
            eq(q.y.pos,p.y.pos)
            eq(q.stock,p.stock)
            eq(q.calories,p.calories)
            for k in ("loaded","kind","own","opened","head","last"):
                eq(u[k],t[k])
            eq(q.tree[~use],p.tree[~use])
            eq(u["site"][~use],t["site"][~use])
            eq(u["rule"],t["rule"]^(use&(c=="reverse")))
            if c=="trees":
                eq(u["site"],t["site"])
            else:
                assert np.isin(u["site"][use],(2,22)).all()
            if c=="panel":
                eq(p.tree,q.tree)
            else:
                assert (q.tree[use]==[9,15]).all()

    def test_gate(self):
        name = token(*JOBS[0])
        p,t,m,_,eyes,use,_ = start(name,"new")
        for c in ("new_none","new_own","new_seen"):
            mm,tape = setup(p,t,eyes,c,use,END)
            eq(mm.own,m.own)
            eq(mm.observed,m.observed)
            for i in range(len(use)):
                if not use[i]:
                    self.assertEqual(mm.paths[i],m.paths[i])
                elif c=="new_none":
                    self.assertEqual(mm.paths[i],{})
                elif c=="new_own":
                    self.assertEqual(mm.paths[i],frequencies(m.own[i]))
                elif c=="new_seen":
                    self.assertEqual(mm.paths[i],m.social[i])
            # A diagnostic page, created in memory. Its new timestamp permits immediate lookup.
            i = np.flatnonzero(use)[0]
            mm.update(i,BEGIN,0,-1)
            mm.update(i,BEGIN+1,1,0)
            self.assertEqual(mm.paths[i][0,1][0],1. if c!="new_own" else
                             frequencies(mm.own[i])[0,1][0])
            if c=="new_seen" or c=="new_none":
                self.assertTrue(tape.block_own[i])
                self.assertFalse(tape.records)
                tape.forecast(i,BEGIN,p.tick,(),mm.paths[i],mm.own[i],np.ones(2))
                self.assertFalse(tape.records)

    def test_bouts(self):
        def analyze(op,phase,drop,eat,last=-1):
            return behavior(*map(np.array,(op,phase,drop,eat)),0,last)
        r = analyze([1,1,0,1,-1],[0,1,0,1,-1],[0,0,0,1,0],[0,0,0,0,1])
        self.assertEqual((r["direct"],r["bout"],r["same"],r["starts"],r["attempts"],
                          r["fresh"],r["burn"]),(0,1,1,1,2,1,2))
        r = analyze([1,-1,0,1],[1,-1,0,1],[1,0,0,1],[0,1,0,0],0)
        self.assertEqual((r["starts"],r["first_touch"],r["direct"],r["wins"],r["fresh"]),
                         (1,BEGIN+2,1,1,0))
        r = analyze([-1,-1,1],[-1,0,0],[0,0,0],[1,0,0])
        self.assertEqual((r["unfinished"],r["fresh"],r["from_touch"],r["wait_minutes"]),(1,0,10,30))
        r = analyze([-1,-1],[-1,0],[0,0],[1,0])
        self.assertEqual((r["tried"],r["offer"],r["from_touch"],r["fresh"]),(0,1,"",0))
