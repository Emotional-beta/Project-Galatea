"""Embed the measured sheets in the offline viewer."""
import json
from pathlib import Path
import numpy as np
from seeding import templates
from sheet import prepare, lattice, schedules, process, render
from witness import crosses
from experiment import write_csv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'

def snapshots(case, ticks):
    # Replay the exact trial stream in chunks. Endpoints are verified against
    # the original independent uninterrupted runs, for every sheet shown.
    seed, width = case['seed'], case['width']
    mask,same,opposite = templates(16,width,seed)
    _,trials,draws = prepare(16,seed,120)
    a,b,_=lattice(16)
    pinned=mask.ravel()[a]|mask.ravel()[b]
    trials[:96]=np.where(pinned[trials[:96]],-1,trials[:96])
    t = np.r_[schedules()['slow'],np.zeros(24)]
    for name,z in [('same',same),('opposite',opposite)]:
        slot=case[name]
        assert render(z)==slot['before']
        slot['steps']=[''.join(slot['before'])]
        for i,j in zip(ticks,ticks[1:]):
            z=process(z,trials[i:j],draws[i:j],t[i:j])
            slot['steps'].append(''.join(render(z)))
        assert render(z)==slot['grid']


def timeline(data):
    rows=[]
    for width in (8,2):
        batch=[case for case in data['seeded'] if case['width']==width]
        for name in ('same','opposite'):
            for index,tick in enumerate(data['ticks']):
                counts=dict(horizontal=0,vertical=0,both=0,neither=0)
                for case in batch:
                    frame=case[name]['steps'][index]
                    z=(np.frombuffer(frame.encode('ascii'),np.uint8)==43).reshape(16,16)
                    y,x=crosses(z),crosses(z.T)
                    counts['both' if x and y else 'horizontal' if x else 'vertical' if y else 'neither']+=1
                    if tick==120:
                        assert (x and not y)==bool(case[name]['directional'])
                        assert x==(case[name]['x']>0) and y==(case[name]['y']>0)
                rows.append(dict(width=width,arm=name,tick=tick,**counts))
    write_csv('timeline.csv',rows)


def build():
    data = json.loads((OUT / 'samples.json').read_text(encoding='utf-8'))
    data['seeded'] = json.loads((OUT / 'seeded.json').read_text(encoding='utf-8'))
    assert len(data['cases']) == 256
    assert [r['seed'] for r in data['cases']][:2] == [11000,11001]
    assert [r['seed'] for r in data['seeded'] if r['width']==8] == list(range(41000,41256))
    assert [r['seed'] for r in data['seeded'] if r['width']==2] == list(range(41000,41256))
    data['ticks']=[0,16,32,40,48,56,64,72,80,88,96,104,112,120]
    for case in data['seeded']:
        snapshots(case, data['ticks'])
    timeline(data)
    assert [item['grid'] for item in data['pair']] == [
        ['++++','+++-','--+-','----'], ['++++','+++-','-+--','----']]
    template = (ROOT / 'view.template.html').read_text(encoding='utf-8')
    assert template.count('__DATA__') == 1
    payload = json.dumps(data, ensure_ascii=False, separators=(',',':'))
    dest=OUT / '从三种元素到一片材料.html'
    dest.write_text(template.replace('__DATA__',payload),encoding='utf-8')
    print(dest.name,dest.stat().st_size)


if __name__ == '__main__':
    build()
