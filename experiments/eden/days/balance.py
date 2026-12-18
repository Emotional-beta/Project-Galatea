"""Vary metabolic rate without changing food or neural weights."""
from run_days import export
from daylife import *
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

RATES=(1.,.75,.625,.5,.375,.25)


def name(rate):return f'b{int(rate*1000):04d}'


class Supply(Days):
    def provision(self):
        if not hasattr(self,'delivery'):return super().provision()
        # A day-by-day shipment calendar. First shipment always arrives.
        day,slot=divmod(self.tick,DAY)
        return self.delivery[:,day,slot]


def start(seed,arm,rate,schedule):
    p=Supply(source(seed,arm),'steady',burn=rate)
    p.schedule=schedule
    kind=schedule.split('_')[-1]
    p.retuned=schedule.startswith(('adapt','both'))
    p.stride=8 if schedule.startswith(('direct','both')) else 1
    if schedule.startswith(('bothRest','bothPause')):p.sleep_tau=3.5
    if schedule.startswith(('bothKeep','bothPause')):p.stop_cost=.10
    if kind in ('late','skip'):
        days=30
        shipments=np.zeros((len(p.ids),days,DAY),bool)
        for i,idx in enumerate(p.ids):
            rng=np.random.default_rng([77135,seed,int(idx)])
            late=rng.integers(0,19,(days,6))  # 0-180 minutes later
            keep=rng.random((days,6))>=.25
            late[0,0]=0
            keep[0,0]=True
            due=np.arange(6)*24
            if kind=='late':keep[:]=True
            if kind=='skip':late[:]=0
            shipments[i,np.arange(days)[:,None],late+due]=keep
        p.delivery=shipments
    return p


def observe(x,first):
    a=x[:,5]
    live=a!=16
    ate=(a==11)|(a==12)
    travel=(a==14)|(a==15)
    sleep=a==13
    free=a<=10
    cost=ate|travel
    ticks=np.arange(len(a))
    correct=a==11+(first^((ticks>=DAY*9)&(ticks<DAY*19)))
    awake=live&~sleep
    # Count only known pickups and completed hand-to-ground intervals.
    takes=np.flatnonzero(a==9)
    drops=np.flatnonzero(a==4)
    nxt=np.searchsorted(drops,takes,side='right')
    left=takes[nxt<len(drops)]
    right=drops[nxt[nxt<len(drops)]]
    if len(right)>1:assert (right[:-1]<left[1:]).all()
    def intervals(v):
        s=np.r_[0,v.cumsum()]
        return s[right+1]-s[left]
    stopped=intervals(cost)>0
    rest=intervals(sleep)>0
    # Did she resume a manipulation after a food interruption, within an hour?
    ends=np.flatnonzero(cost[:-1]&~cost[1:]&((x[:-1,1]<0)|(x[:-1,2]<0))&live[1:])
    back=np.flatnonzero(a==4)
    delay=np.r_[back,len(x)+10][np.searchsorted(back,ends,side='right')]-ends
    spans=np.diff(np.flatnonzero(np.diff(np.r_[False,free,False]))).astype(int)[::2]
    assert spans.sum()==free.sum()
    good=0
    for t in (9*DAY,19*DAY):
        good+=correct[t:t+DAY].sum()
    window=((ticks>=DAY*9)&(ticks<DAY*10))|((ticks>=DAY*19)&(ticks<DAY*20))
    gap=np.diff(np.flatnonzero(ate))
    return dict(lived=live.sum(),alive=int(x[-1,15]),low=(live&(x[:,6]<24)).sum(),sleep=sleep.sum(),
        awake=awake.sum(),meals=ate.sum(),travel=travel.sum(),total=cost.sum(),
        active=(a<10).sum(),free=free.sum(),longtime=spans[spans>=6].sum(),long2=spans[spans>=12].sum(),
        gap=np.median(gap)*10 if len(gap) else 0,correct=correct.sum(),
        after=good,attempts=(ate&window).sum(),pairs=len(left),interrupted=stopped.sum(),
        both=(stopped&rest).sum(),nap=rest.sum(),unfinished=len(takes)-len(left),
        carried=len(ends),back60=(delay<=6).sum(),contact=((a>=4)&(a<=9)).sum())


def run(task):
    seed,arm,rate,schedule=task
    key=f'{schedule}-{name(rate)}-{arm}-{seed}'
    began=perf_counter()
    if rate==1. and schedule=='regular':
        with np.load(OUT/f'log-steady-{arm}-{seed}.npz') as z:
            x=z['trace']
            ids=z['ids']
            first=z['first']
    else:
        p=start(*task)
        pieces=[]
        for day in range(30):
            pieces.append(p.run(DAY))
            if day==6 and rate in (.5,.375):
                p.save(OUT/f'day7-{key}.npz')
        x=np.concatenate(pieces,1)
        ids=p.ids
        first=p.first
        if not hasattr(p,'delivery'):
            p.save(OUT/f'end-{key}.npz')
            if seed==12301 or rate in (.5,.375):
                np.savez_compressed(OUT/f'log-{key}.npz',trace=x,ids=ids,first=first)
    rows=[dict(seed=seed,arm=arm,id=i,rate=rate,schedule=schedule,**observe(t,j)) for i,t,j in zip(ids,x,first)]
    export(OUT/f'balance-{key}.csv',rows)
    print(key,sum(r['alive'] for r in rows),round(perf_counter()-began,1),flush=True)


def run_sweep(seeds,rates,schedules):
    tasks=[(seed,arm,rate,schedule) for seed in seeds for schedule in schedules for rate in rates for arm in ARMS]
    with ProcessPoolExecutor(6) as pool:list(pool.map(run,tasks))

if __name__=='__main__':
    if sys.argv[1]=='normal':run_sweep([int(k) for k in sys.argv[2:]],RATES,['regular'])
    elif sys.argv[1]=='stress':run_sweep([15311],[1.,.5,.375],['late','skip'])
    elif sys.argv[1]=='options':run_sweep([int(k) for k in sys.argv[2:]],[.5],['adapt','direct','both'])
    elif sys.argv[1]=='time':run_sweep([int(k) for k in sys.argv[2:]],[.5],['bothRest','bothKeep','bothPause'])
    elif sys.argv[1]=='challenge':run_sweep([15311],[.5],sys.argv[2:])
