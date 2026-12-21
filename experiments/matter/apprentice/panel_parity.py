"""Recompute every interactive trace, plus personal practice, in the offline engine."""
from build_panel import extract, BASE
from build_desk import HERE, ints, read
from freeplay import wiring
import json
import subprocess


NODE="""
global.Workshop=require('../kiln/workshop.js');
global.testShear=require('../kiln/measure.js');
global.makePiece=require('./table.js').makePiece;
const play=require('./buttons.js');
const input=JSON.parse(require('fs').readFileSync(0,'utf8'));
const result=input.map(([card,actions])=>play(card,actions));
process.stdout.write(JSON.stringify(result));
"""


def verify(cases):
    inp=json.dumps([[a,b] for a,b,_ in cases]).encode()
    out=json.loads(subprocess.check_output(['node','-e',NODE],input=inp,cwd=HERE))
    for i,((card,seq,v),new) in enumerate(zip(cases,out,strict=True)):
        assert v==new,(i,card,seq,v,new)
    return sum(len(seq) for _,seq,_ in cases)


if __name__=='__main__':
    data=extract()
    tests=[]
    training=[]
    for branch,p in enumerate(data['people']):
        for card in p['cards']:
            blank={k:v for k,v in card.items() if k not in ('firm','soft')}
            for u in ('firm','soft'):
                for path in card[u].values():
                    tests.append((blank,path['steps'],path['views']))
        for day in (394,450):
            for row in read(BASE/str(branch)/f'day{day}.csv'):
                blank=ints(row,'n cut a b seed')
                blank.update(grain='rows',wiring=''.join(map(str,wiring(int(row['key'])))))
                seq=json.loads(row['steps'])
                views=[seq[0][0][2:]]+[edge[2][2:] for edge in seq]
                training.append((blank,[edge[1] for edge in seq],views))
    assert len(tests)==768 and len(training)==sum(p['count'] for p in data['people'])
    n=verify(tests+training)
    print('Node/Python matched',len(tests),'exam paths,',len(training),'visits and',n,'key presses')
