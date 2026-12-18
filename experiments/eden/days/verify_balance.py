"""Compare independent identities, ensure the selected model really resumes mid-meal."""
import tempfile
from balance import *
from stats import read

def by_meal():
    rows=[]
    for key in ['steady','regular-b0500','bothRest-b0500','bothPause-b0500']:
        for day in (9,19):
            data=[]
            for arm in ARMS:
                with np.load(OUT/f'log-{key}-{arm}-15311.npz') as z:
                    x=z['trace']
                    for person,first in zip(x,z['first']):
                        a=person[day*DAY:(day+7)*DAY,5]
                        t=np.flatnonzero((a==11)|(a==12))[:5]
                        assert len(t)==5
                        good=11+(int(first)^int(day==9))
                        data.append((a[t]==good,t))
            for j in range(5):
                good=np.array([x[j] for x,t in data])
                lag=np.array([t[j] for x,t in data])
                rows.append(dict(model=key,day=day+1,meal=j+1,n=len(good),high=good.mean(),
                                 median_minutes=np.median(lag)*10))
    export(OUT/'meal-order.csv',rows)

def audit():
    rows=[]
    for seed in (12908,15311):
        for schedule,rate in [('regular',1.),('regular',.5),('bothRest',.5),('bothPause',.5),('bothPause_skip',.5)]:
            def take(cond,burn,arm):
                return read(OUT/f'balance-{cond}-{name(burn)}-{arm}-{seed}.csv')
            if not (OUT/f'balance-{schedule}-{name(rate)}-stable-{seed}.csv').exists():continue
            new=sum([take(schedule,rate,arm) for arm in ARMS],[])
            for s,r in [('regular',1.),('bothRest',.5)]:
                if (s,r)==(schedule,rate):continue
                other=sum([take(s,r,arm) for arm in ARMS],[])
                assert [(v['arm'],v['id']) for v in new]==[(v['arm'],v['id']) for v in other]
                assert all(v['alive']=='1' for v in new+other)
                def values(group,key):
                    return np.array([float(v[key]) for v in group]).reshape(3,-1).sum(0)
                def ratio(group,num,den,mult):
                    a=values(group,num)*mult
                    b=values(group,den)
                    m=a.sum()/b.sum()
                    return m,(a-m*b)/b.mean()
                for field,den,factor in [('total','lived',1440),('meals','lived',144),('sleep','lived',24),('free','lived',24),
                                        ('active','lived',24),('interrupted','pairs',100),('after','attempts',100),('long2','lived',24)]:
                    m,u=ratio(new,field,den,factor)
                    ref,v=ratio(other,field,den,factor)
                    d=1.96*(u-v).std(ddof=1)/np.sqrt(len(u))
                    rows.append(dict(seed=seed,condition=schedule,burn=rate,reference=s,field=field,denominator=den,
                              old=ref,new=m,change=m-ref,lo=m-ref-d,hi=m-ref+d))
    export(OUT/'final-paired.csv',rows)
    for arm in ARMS:
        branch=Days.load(OUT/f'day7-bothPause-b0500-{arm}-15311.npz')
        pick=[42,17]
        with np.load(OUT/f'log-bothPause-b0500-{arm}-15311.npz') as z:
            x=z['trace'][pick]
        # Restart in the middle of a digestion interval, sleep and second reversal.
        p=branch.select(pick)
        cuts=[]
        d=DAY*7
        for action in (11,13):
            k=np.flatnonzero(x[0,d:,5]==action)[0]+d+1
            cuts.append(k)
        with tempfile.TemporaryDirectory() as tmp:
            for k in sorted(set(cuts+[9*DAY,19*DAY+1,20*DAY])):
                np.testing.assert_array_equal(p.run(k-p.tick),x[:,d:k])
                d=k
                file=Path(tmp)/'checkpoint.npz'
                p.save(file)
                p=Days.load(file)
        # Check final month's recorded food budget and delayed delivery for every person.
        with np.load(OUT/f'log-bothPause-b0500-{arm}-15311.npz') as z:
            x=z['trace'];first=z['first']
        t=np.arange(x.shape[1])
        a=x[:,:,5]
        target=11+(first[:,None]^((t>=DAY*9)&(t<DAY*19)))
        g=np.where(np.isin(a,(11,12)),np.where(a==target,28.,4.),0)
        np.testing.assert_array_equal(x[:,2:,12],g[:,:-2])
        e=np.full(len(x),36.)
        for i in range(len(t)):
            e=np.clip(e+x[:,i,12]-.5,0,96)
            assert np.array_equal(e,x[:,i,6])
        assert ((a!=14)|(x[:,:,0]==x[:,:,10])).all()
        assert ((a!=15)|(x[:,:,0]==x[:,:,11])).all()
        print('energy, food, movement, restart:',arm,'OK',flush=True)


if __name__=='__main__':
    audit()
    by_meal()
