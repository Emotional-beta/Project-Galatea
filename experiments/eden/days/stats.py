"""Counts per arm and identity-paired descriptive comparisons."""
from run_days import export
from daylife import OUT,DAY,ARMS
import csv
import numpy as np

def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def aggregate(items):
    def s(k):return sum(float(x[k]) for x in items)
    n=len(items)
    lived=s('lived')
    meals=s('meals')
    gaps=[float(x['gap']) for x in items if float(x['gap'])]
    def safe(a,b):return a/b if b else 0
    counts=[int(sum(float(x['lived'])>=i*DAY and (float(x['death'])<0 or float(x['death'])>i*DAY) for x in items)) for i in (1,7,14,30)]
    vals=dict(n=n,d1=counts[0],d7=counts[1],d14=counts[2],d30=counts[3],
              survival=s('alive')/n,hours=lived/6/n,hungry=s('hungry')*24/lived,sleep=s('sleep')*24/lived,
              night=safe(s('night'),s('sleep')),bouts=s('bouts')*DAY/lived,meals=meals*DAY/lived,
              median_gap=np.median(gaps) if gaps else 0,good=safe(s('correct'),meals),free=s('play')*24/lived,
              walk=s('walk')*24/lived,spill=s('spill')*DAY/lived,rmse=safe(s('errorsq'),meals)**.5)
    for d in (9,19):
        use=[x for x in items if int(x['risk'+str(d)])]
        vals['risk'+str(d)]=len(use)
        vals['good'+str(d)]=safe(s('good'+str(d)),s('meals'+str(d)))
        vals['first'+str(d)]=np.median([int(x['lag'+str(d)]) for x in use])/6 if use else None
    return vals


def main():
    rows=[]
    group={}
    for path in sorted(OUT.glob('people-*.csv')):
        x=read(path)
        seed,mode,arm=(x[0][k] for k in ('seed','mode','arm'))
        group.setdefault((seed,mode),{})[arm]=x
        rows.append(dict(seed=seed,mode=mode,arm=arm,**aggregate(x)))
    pairs=[]
    for (seed,mode),data in group.items():
        if len(data)<3:continue
        all_rows=sum([data[a] for a in ARMS],[])
        for arm in ARMS[1:]:
            assert [r['id'] for r in data[arm]]==[r['id'] for r in data[ARMS[0]]]
        pooled=aggregate(all_rows)
        rows.append(dict(seed=seed,mode=mode,arm='all',**pooled))
        print(seed,mode,*(f'{pooled[k]:.3f}' for k in ['d30','hungry','sleep','night','bouts','meals','good','free','good9','good19']))
        for ref in ('gru','habit','plan','blind','steady','full'):
            if (seed,ref) not in group or mode==ref or len(group[seed,ref])<3 or seed=='12301':continue
            def values(block,metric):
                return np.column_stack([[float(r[metric]) for r in block[a]] for a in ARMS])
            for measure in ('survival','sleep','hungry','free','bouts','meals','night'):
                def score(block):
                    if measure=='survival':return values(block,'alive')*100
                    if measure=='night':return values(block,'night')/np.maximum(1,values(block,'sleep'))*100
                    return values(block,'play' if measure=='free' else measure)/values(block,'lived')*(DAY if measure in ('bouts','meals') else 24)
                a,b=data,group[seed,ref]
                assert all([x['id'] for x in a[k]]==[x['id'] for x in b[k]] for k in ARMS)
                diff=score(a)-score(b)
                common=(values(a,'alive')+values(b,'alive'))==2
                if measure=='survival':common[:]=True
                n=common.sum()
                if n<2:continue
                d=(diff*common).sum()/n
                residual=((diff-d)*common).sum(1)
                margin=1.96*residual.std(ddof=1)*np.sqrt(len(diff))/n
                pairs.append(dict(seed=seed,mode=mode,reference=ref,measure=measure,branches=n,persons=common.any(1).sum(),
                                  diff=d,lo=d-margin,hi=d+margin))
    export(OUT/'summary.csv',rows)
    if pairs:export(OUT/'contrasts.csv',pairs)

if __name__=='__main__':main()
