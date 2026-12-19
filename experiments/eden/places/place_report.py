"""002-B identity-level confidence intervals and the offline 609 viewer."""
import csv
import json
from collections import defaultdict
from learn import G, HERE, ROOT, CFG, np, write_csv
from visits import OUT

GROUPS={'old':[12908,15311,12307], 'previous':[26219], 'new':[26227]}
NAT=ROOT/'natural'


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load(seeds):
    return [row for seed in seeds for arm in CFG['arms']
            for row in read(OUT/f'paths-{arm}-{seed}.csv')]


def summarize(label,seeds):
    births=defaultdict(list)
    rows=load(seeds)
    columns=list(rows[0])[4:]
    for row in rows:
        births[row['seed'],row['id']].append([float(row[c]) for c in columns])
    assert all(len(a)==3 for a in births.values())
    x=np.array(list(births.values()))
    assert np.isfinite(x).all()
    y=x.mean(1)
    n=len(y)
    rng=np.random.default_rng([CFG['rng'],n])
    ix=rng.integers(n,size=(CFG['resamples'],n))
    w=np.stack([np.bincount(r,minlength=n) for r in ix])
    lo,hi=np.percentile((w@y)/n,[2.5,97.5],axis=0)
    return [dict(group=label,metric=k,births=n,paths=len(rows),mean=round(v,7),
                 lower=round(l,7),upper=round(h,7)) for k,v,l,h in zip(columns,y.mean(0),lo,hi)]


def render(summary):
    means={(r['group'],r['metric']):r['mean'] for r in summary}
    data={'groups':[],'field':[]}
    for r in read(ROOT/'incidental'/'paired.csv'):
        if r['group']=='old' and r['events'] in ('none','once','repeated'):
            data['field'].append([int(r['views']),int(r['reached']),int(r['without'])])
    for group,title in [('old','原三批'),('new','独立复测')]:
        fields={}
        for k,v in [('alarm','hit'),('calm','back'),('signed','back')]:
            fields[k]=[means[group,f'{k}_{v}_{side}'] for side in ('x','y')]
        data['groups'].append(dict(title=title,**fields))
    spots={r['arm']:[int(r['x']),int(r['y'])] for r in read(NAT/'individual.csv') if r['seed']=='12301'}
    for arm in CFG['arms']:
        r=read(OUT/f'paths-{arm}-12301.csv')[0]
        risk=[[float(r[f'x{i}']),float(r[f'y{i}'])] for i in range(7)]
        data[arm]=dict(spot=spots[arm],risk=risk)
        data[arm]['returns']={r['branch']:int(r['returns']) for r in read(NAT/'individual.csv')
                              if r['seed']=='12301' and r['arm']==arm}
        for tag in ('keep','shift'):
            with np.load(NAT/f'{tag}-{arm}-12301.npz') as z:
                assert z['ids'].tolist()==[609]
                t=z['trace'][0]
                assert len(t)==1008
                data[arm][tag]=[[*[int(ax[int(step[j])]) for j in (0,10,11) for ax in (G.X,G.Y)],
                                int(step[5]),float(step[6])] for step in t]
    source=(HERE/'view.html').read_text(encoding='utf8')
    assert source.count('__DATA__')==1
    (ROOT/'伊甸园-002B.html').write_text(source.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))),encoding='utf8')


if __name__=='__main__':
    summary=[r for tag,seeds in GROUPS.items() for r in summarize(tag,seeds)]
    for s in GROUPS['old']:
        summary.extend(summarize(str(s),[s]))
    write_csv(OUT/'summary.csv',summary)
    render(summary)
