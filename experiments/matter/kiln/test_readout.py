"""Independent cross-checks of the workshop's banded stiffness solve and joining."""
import json
import subprocess
from pathlib import Path
import unittest
from copy import deepcopy
import numpy as np

from samples import stiffness, strip, immersed
from repair import pieces, recipe
from study import seeds

ROOT=Path(__file__).resolve().parent


def node(js,data):
    p=subprocess.run(['node','-e',js],cwd=ROOT,input=json.dumps(data),
                     text=True,capture_output=True,timeout=35)
    if p.returncode:
        raise RuntimeError(p.stderr)
    return json.loads(p.stdout)


class ReadoutTest(unittest.TestCase):
    def test_reheat(self):
        from core import Rules
        from same_axis import paths
        from reheat import reheat
        selected = [323571753, 1090766909, *map(int, seeds(9,96)[:4])]
        def state(w):
            return [w.rng, w.external, w.b.tolist(), w.z.tolist(), w.h.tolist(),
                    w.ids.tolist(), w.counters.tolist(), w.residual()]
        expected = []
        for seed in selected:
            origin = next(w for stage,w in paths(seed,Rules()) if stage=='fast')
            actual = deepcopy(origin).step(512)
            origin.tick, origin.rng = actual.tick, actual.rng
            for w in (actual, origin):
                expected.append([state(w), state(reheat(w))])
        got = node("""
        global.Workshop=require('./workshop.js');
        const lab=require('./join.js');
        const state=w=>[w.rng,w.external,...['b','z','h','ids','counters'].map(k=>Array.from(w[k])),lab.read(w).residual];
        const out=JSON.parse(require('fs').readFileSync(0,'utf8')).flatMap(seed=>
          [false,true].map(omit=>{
            const w=lab.create('reheat',seed,omit), initial=state(w);
            lab.trigger(w);lab.step(w,352);
            return [initial,state(w)];
          }));
        console.log(JSON.stringify(out))
        """,selected)
        self.assertEqual(got, expected)

    def test_stiffness(self):
        cases=[]
        values=[]
        for seed in range(41,52):
            for w in (pieces(16,8,seed),strip(seed,width=16,height=16,bonded=True),
                      immersed(seed),strip(seed),strip(seed,width=12,height=8,bonded=True)):
                w.apply(np.arange(w.size),seed%10)
                w.step(seed)
                values.append(stiffness(w))
                cases.append(dict(width=w.width,height=w.height,b=w.b.tolist(),z=w.z.tolist()))
        got=node("const f=require('./measure.js');console.log(JSON.stringify("
                 "JSON.parse(require('fs').readFileSync(0,'utf8')).map(f)))",cases)
        np.testing.assert_allclose(got,values,atol=1.e-8,rtol=1.e-8)

    def test_joint(self):
        records=[]
        for seed in seeds(6,128)[:10]:
            for which,rate in [('chosen',8),('over',32),('edge',8),('mirror',8),('cold',0)]:
                w=pieces(16,8,int(seed),which=='mirror')
                for t,sites,q in recipe(16,8,'edge' if which=='edge' else 'both',rate):
                    w.apply(sites,q)
                w.step(96)
                w.apply(np.arange(w.size),0,True)
                w.step(32)
                records.append([int(seed),which,w.b.tolist(),w.z.tolist(),w.external,w.rng,stiffness(w)])
        result=node("""
        const fs=require('fs'),testShear=global.testShear=require('./measure.js');
        global.Workshop=require('./workshop.js');
        const lab=require('./join.js');
        const out=JSON.parse(fs.readFileSync(0,'utf8')).map(([s,a])=>{
           const w=lab.create('repair',s,a!=='chosen',a);
           lab.trigger(w);lab.step(w,128);
           return [Array.from(w.b),Array.from(w.z),w.external,w.rng,testShear(w),lab.read(w).residual];
        });
        console.log(JSON.stringify(out))
        """,[r[:2] for r in records])
        self.assertEqual(len(records),len(result))
        for r,j in zip(records,result):
            self.assertEqual(j[:4],r[2:6])
            self.assertEqual(j[5],0)
            self.assertAlmostEqual(r[-1],j[4],places=8)


if __name__=='__main__':
    unittest.main()
