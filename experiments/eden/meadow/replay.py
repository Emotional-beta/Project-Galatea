"""Build the self-contained 002-F viewer from four archived lives."""
import json
from meadow import HERE, CFG, OUT, RAW, G, LENGTH, key, np, habitat


def extract(branch, seed, who, arm):
    with np.load(RAW/f'{branch}-{key(seed,arm)}') as f:
        i, = np.flatnonzero(f['ids']==who)
        frames = []
        for z, note, world in zip(f['trace'][i], f['note'][i], f['state'][i]):
            p = int(z[0])
            frames.append([int(G.X[p]),int(G.Y[p]),int(z[5]),float(z[6]),
                           int(note[0]),int(note[3]),*world.flatten().tolist()])
        assert len(frames)==LENGTH
        return dict(layout=f['layout'][i].tolist(), steps=frames)


def case(seed, who, arm='stable'):
    record = {b:extract(b,seed,who,arm) for b in ('early','keep','swap')}
    frames = record['early']['steps']
    hands = [t for t,v in enumerate(frames) if v[5]>=0]
    marks = [(hands[0],'初次动手',-1)]
    if who == 609:
        focus = 439
        marks += [(439,'花开时拨铃',-1),(1335,'远园放水',-1),(1339,'远园播种',-1),
                  (1341,'再浇一次',-1),(1800,'远园花开',3)]
        assert frames[1339][5]==0 and frames[1800][18]%10==4
    elif who == 682:
        focus = 621
        marks += [(348,'远园播种',-1),(355,'浇水',-1),(576,'远园花开',2),
                  (621,'回到花前',-1),(639,'花期最后一次浇水',-1)]
        assert frames[621][5]==0 and frames[621][14]%10==4
    elif who == 74:
        focus = 906
        marks += [(291,'果园花开后',0),(906,'远园播种',-1),(1224,'远园花开',2)]
    else:
        stones = [t for t in hands if frames[t][5]==3]
        focus = stones[0]
        marks += [(focus,'第一颗卵石',-1),(stones[26],'第一周第 27 颗',-1),
                  (stones[-1],'换位前的图案',-1)]
    both = next(i for i,(a,b) in enumerate(zip(record['keep']['steps'],record['swap']['steps']))
                if a[5]>=0 and b[5]>=0 and a[5]!=b[5])
    marks += [(LENGTH+both,'两条线的不同操作',-1),(2*LENGTH-1,'第 114 天末',-1)]
    return dict(name=f'{who} 号',focus=focus,marks=[dict(t=t,label=s,patch=p) for t,s,p in marks],**record)


if __name__=='__main__':
    data = dict(cases=[case(12301,609),case(12908,682,'replay'),case(12908,270),case(26606,74)],
                centers=CFG['centers'],offsets=CFG['offsets'], labels=habitat.LABELS,
                sky=[habitat.weather_at(t) for t in range(2*LENGTH)])
    template=(HERE/'view.html').read_text(encoding='utf-8')
    assert template.count('__DATA__')==1
    html=template.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')))
    (OUT/'伊甸园-002F.html').write_text(html,encoding='utf-8')
