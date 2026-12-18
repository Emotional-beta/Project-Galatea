"""Summaries per exposure time. Pair the three potential childhoods within one birth."""
from stats import read
from balance import *
from collections import defaultdict


def aggregate(rows):
    s=lambda k:sum(float(x[k]) for x in rows)
    day=s('lived')/144
    return dict(n=len(rows),alive=s('alive'),food_minutes=s('total')*10/day,
                travel_min=s('travel')*10/day,meals=s('meals')/day,
                median_gap=float(np.median([float(x['gap']) for x in rows])),
                low_min=s('low')*10/day,sleep_h=s('sleep')/6/day,free_h=s('free')/6/day,
                long2_h=s('long2')/6/day,act_h=s('active')/6/day,handling=s('contact')/day,
                good=s('correct')/max(1,s('meals')),switch=s('after')/max(1,s('attempts')),
                after_n=s('attempts'),pairs=s('pairs'),cuts=s('interrupted')/day,unfinished=s('unfinished'),
                rate100=100*s('interrupted')/max(1,s('pairs')),with_food_sleep=s('both'),
                back60=100*s('back60')/max(1,s('carried')))


def main():
    data=defaultdict(dict)
    table=[]
    for path in sorted(OUT.glob('balance-*.csv')):
        rows=read(path)
        first=rows[0]
        seed,arm,sched,rate=first['seed'],first['arm'],first['schedule'],float(first['rate'])
        data[seed,sched,rate][arm]=rows
        table.append(dict(seed=seed,arm=arm,schedule=sched,burn=rate,**aggregate(rows)))
    pairs=[]
    for (seed,sched,rate),v in sorted(data.items()):
        if len(v)<3:continue
        merged=sum([v[a] for a in ARMS],[])
        result=aggregate(merged)
        table.append(dict(seed=seed,arm='all',schedule=sched,burn=rate,**result))
        print(seed,sched,rate,*(round(result[k],2) for k in ['alive','food_minutes','meals','low_min','sleep_h','free_h','long2_h','good','switch','rate100','back60']))
        if seed=='12301':continue
        def metric(values,k):
            def fetch(key):
                return np.column_stack([[float(row[key]) for row in values[a]] for a in ARMS])
            if k=='food':return 1440*fetch('total')/fetch('lived')
            if k=='free':return 24*fetch('free')/fetch('lived')
            if k=='low':return 1440*fetch('low')/fetch('lived')
            if k=='long2':return 24*fetch('long2')/fetch('lived')
            if k=='cuts':return 100*fetch('interrupted')/np.maximum(1,fetch('pairs'))
            if k=='sleep':return 24*fetch('sleep')/fetch('lived')
            return fetch('alive')*100
        for ref in (1.,.5):
            other=data.get((seed,sched,ref),{})
            if len(other)<3 or ref==rate:continue
            ids=[r['id'] for r in v[ARMS[0]]]
            assert all([x['id'] for x in t[a]]==ids for a in ARMS for t in (v,other))
            for k in ('food','free','low','long2','cuts','sleep','alive'):
                x=metric(v,k)-metric(other,k)
                ok=np.ones_like(x) if k=='alive' else (metric(v,'alive')*metric(other,'alive')>0)
                if not ok.any():continue
                m=(x*ok).sum()/ok.sum()
                d=((x-m)*ok).sum(1)
                delta=1.96*np.sqrt(len(d))*d.std(ddof=1)/ok.sum()
                pairs.append(dict(seed=seed,schedule=sched,burn=rate,reference=ref,metric=k,n=int(ok.sum()),delta=m,lo=m-delta,hi=m+delta))
    export(OUT/'metabolism.csv',table)
    if pairs:export(OUT/'metabolism-paired.csv',pairs)


if __name__=='__main__':main()
