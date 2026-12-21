"""Replay all printed personal exam choices and all actual visits in Node."""
import json
from pathlib import Path
import subprocess

from build_desk import HERE,BASE,read,hand,ints,extract

NODE="""
global.Workshop=require('../kiln/workshop.js');
global.testShear=require('../kiln/measure.js');
const attempt=require('./table.js');
const data=JSON.parse(require('fs').readFileSync(0,'utf8'));
const result=data.map(([card,action])=>attempt(card,action));
process.stdout.write(JSON.stringify(result));
"""


def check(rows):
    inputs=[]
    for r in rows:
        card=ints(r,'a b seed')
        card.update(n=int(r['size']),cut=int(r['line']),grain=r['grain'])
        inputs.append([card,hand(r)])
    js=json.loads(subprocess.check_output(['node','-e',NODE],input=json.dumps(inputs).encode(),cwd=HERE))
    for r,result in zip(rows,js,strict=True):
        assert abs(result['k']-float(r['k']))<1e-8, (r,result)
        assert int(r['links'])==result['links']
        assert int(r.get('light',r.get('lamp')))==result['lamp']
        assert int(r.get('hand',r.get('touch')))==result['touch']


if __name__=='__main__':
    data=extract()
    rows=[r for r in read(BASE/'choices.csv') if r['method']=='memory']
    visits=[r for branch in range(8) for day in [254,282,310,338]
            for r in read(BASE/str(branch)/f'day{day}.csv')]
    assert len(rows)==1024 and len(visits)==sum(len(p['entries']) for p in data['people'])
    check(rows+visits)
    print('Node/Python matched',len(rows),'exam choices and',len(visits),'visits')
