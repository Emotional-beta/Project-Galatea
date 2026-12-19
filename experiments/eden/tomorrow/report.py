"""Aggregate by birth, never by fork. Export a self-contained 609 example."""
import csv, json
from collections import defaultdict
from choices import CONF, OUT, GARDEN, ROOT, RES, write_csv, np
from garden import grid


def load(seed):
    with (OUT/f'paths-{seed}.csv').open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def number(s):
    return float(s=='True') if s in ('True','False') else float(s)


def summarize(label,batches):
    groups = defaultdict(list)
    for s in batches:
        for r in load(s):
            groups[s,r['id']].append(r)
    assert all(len(g)==3 for g in groups.values())
    raw = [r for triplet in groups.values() for r in triplet]
    metrics = [k for k in raw[0] if k not in ('id','seed','arm')]
    d = {m:np.array([number(r[m]) for r in raw]) for m in metrics}
    for key in ['00','01','10','11']:
        d['right'+key]=(d['dir'+key]==1)
        d['wrong'+key]=(d['dir'+key]==-1)
    for k in ['seen','missed','corrected','masked','confirmed','slow_a','slow_b','viewed','delivered']:
        d[k+'_any']=d[k]>=0
    d['matched_card'] = (d['delivered']==d['tile'])
    d['paired_flip']=(d['slow_a']!=d['slow_b']) & (d['slow_a']>=0) & (d['slow_b']>=0)
    d['correct_net']=(d['corrected']==d['correct']).astype(float)-(d['masked']==d['correct'])
    d['correction_right']=(d['corrected']==d['correct']) & (d['missed']>=0) & (d['missed']!=d['correct'])
    d['was_wrong']=(d['missed']>=0) & (d['missed']!=d['correct'])
    d['was_right']=d['missed']==d['correct']
    d['correction_wrong']=(d['corrected']!=d['correct']) & d['was_right']
    d['paired_vs_neutral']=d['slow_rate']-d['neutral_rate']
    d['better_information']=d['know0_time']-d['miss0_time']
    d['food_changed']=d['food_change']!=0
    d['sleep_changed']=d['sleep_change']!=0
    keys=list(d)
    x=np.array(list(d.values()),float).T
    assert np.isfinite(x).all()
    y=x.reshape(len(groups),3,-1).mean(1)
    rng=np.random.default_rng([816, len(groups)])
    idx=rng.integers(len(groups),size=(CONF['bootstrap'],len(groups)))
    boot=np.stack([np.bincount(row,minlength=len(groups)) for row in idx])@y/len(groups)
    lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
    for m,a,total,l,h in zip(keys,y.mean(0),x.sum(0),lo,hi):
        yield dict(cohort=label,metric=m,births=len(groups),paths=len(x),total=round(total,6),
                   mean=round(a,6),lo=round(l,6),hi=round(h,6))


def view():
    data={}
    with (RES/'access'/'paths-12301.csv').open(encoding='utf-8-sig') as f:
        access={r['arm']:r for r in csv.DictReader(f)}
    with (RES/'access'/'summary.csv').open(encoding='utf-8-sig') as f:
        rates={r['metric']:float(r['mean'])*100 for r in csv.DictReader(f) if r['group']=='old'}
    bars=[(label,rates[what+'_open']) for label,what in
          [('原院中心','home'),('果园 · 送来选中的图案','tree'),('果园 · 换成另一种图案','opposite')]]
    for row in load(CONF['example']):
        arm=row['arm']
        info = {k:int(row[k]) for k in ['rich','left','seen','confirmed','missed','corrected','correct']}
        routes = [dict(seen=v,first=info[f],final=info[g],correct=info['correct'],
                       leftFruit=1-info['left'],rich=info['rich'])
                  for v,f,g in [(True,'seen','confirmed'),(False,'missed','corrected')]]
        with np.load(GARDEN/f'life-{arm}-12301.npz') as z:
            assert z['ids'].tolist()==[609]
            trace=[]
            for i,t in enumerate(z['trace'][0]):
                w=[5,13,13,13,21,21,21][i//144]
                board=grid(w)
                coords=[int(v[int(t[j])]) for j in (0,10,11) for v in (board.X,board.Y)]
                trace.append([w,*coords,float(t[6]),int(t[5]),round(float(t[7])/100,4)])
        event=access[arm]
        card=dict(time=int(event['tree_time']),open=int(event['tree_open']),other=int(event['opposite_open']))
        data[arm]=dict(routes=routes,trace=trace,card=card,bars=bars)
    source=(ROOT/'view.html').read_text(encoding='utf8')
    assert source.count('__DATA__')==1
    (RES/'伊甸园-002A.html').write_text(source.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')


if __name__=='__main__':
    summary=[]
    for tag, seeds in [('old',CONF['discovery']),('new',[CONF['replication']])]+[(str(s),[s]) for s in CONF['discovery']]:
        summary.extend(summarize(tag,seeds))
    write_csv(OUT/'summary.csv',summary)
    view()
