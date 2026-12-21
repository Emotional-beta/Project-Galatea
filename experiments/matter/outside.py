"""Exploratory check: remove seed footprints and compare the unseeded centre."""
import json

from domains import signs
from witness import crosses
from experiment import OUT, write_csv
from summary import interval
from sheet import conductance
import numpy as np


def probe(z):
    x,y=conductance(z.T),conductance(z)
    return dict(x=x,y=y,dx=x-y,directional=int(x>0 and y==0))


def main():
    rows=[]
    transitions=[]
    for case in json.loads((OUT/'seeded.json').read_text(encoding='utf-8')):
        if case['width']!=8:
            continue
        initial=[signs(case[key]['before']) for key in ('same','opposite')]
        assert np.array_equal(initial[0][4:12,4:12],initial[1][4:12,4:12])
        transition=dict(seed=case['seed'])
        for key,start in zip(('same','opposite'),initial):
            transition[key+'_start']=int(crosses(start.T) and not crosses(start))
            transition[key+'_end']=case[key]['directional']
            z=signs(case[key]['grid'])
            hole=z.copy()
            hole[2:4,4:12]=hole[12:14,4:12]=0
            # Zero in the electrical readout removes all incident edges.
            for portion,piece in [('holes',hole),('centre',z[4:12,4:12])]:
                rows.append(dict(arm=key,portion=portion,seed=case['seed'],**probe(piece)))
        transitions.append(transition)
    write_csv('outside.csv',rows)
    write_csv('transition.csv',transitions)
    for label in ('same','opposite'):
        st=np.array([r[label+'_start'] for r in transitions],bool)
        end=np.array([r[label+'_end'] for r in transitions],bool)
        print(label,'start',st.sum(),'end',end.sum(),'gained',(end & ~st).sum(),'lost',(st & ~end).sum())
    tied=[r for r in transitions if not r['same_start'] and not r['opposite_start']]
    print('neither started directional',len(tied),'end same/opposite',
          sum(r['same_end'] for r in tied),sum(r['opposite_end'] for r in tied))
    for portion in ['holes','centre']:
        for k in ['x','y','dx','directional']:
            a,b=([r[k] for r in rows if r['portion']==portion and r['arm']==key]
                 for key in ['same','opposite'])
            d=np.subtract(b,a)
            lo,hi=interval(d,16)
            print(f'{portion} {k}  same {np.mean(a):.6f}  opposite {np.mean(b):.6f}  diff {d.mean():.6f}  [{lo:.6f}, {hi:.6f}]')


if __name__=='__main__':
    main()
