"""Run uninterrupted branches, keeping per-person life histories separate."""
from daylife import *
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import csv

def export(path,records):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def case(task):
    seed,arm,mode=task
    label=f'{mode}-{arm}-{seed}'
    began=perf_counter()
    entry=source(seed,arm)
    p=Days(entry,'gru' if mode=='shift' else mode,shift=12 if mode=='shift' else 0)
    pieces=[]
    for day in range(30):
        x=p.run(DAY)
        pieces.append(x)
        if day in (0,6,13) and mode in ('gru','private','last','habit','full','plan')+REMEMBER:
            p.save(OUT/f'day{day+1}-{label}.npz')
    p.save(OUT/f'end-{label}.npz')
    trace=np.concatenate(pieces,axis=1)
    if mode in ('gru','private','last','habit','brief','full','plan','table','pure')+REMEMBER:
        np.savez_compressed(OUT/f'log-{label}.npz',trace=trace,ids=p.ids,first=p.first)
    a=trace[:,:,5]
    active=a!=16
    eating=(a==11)|(a==12)
    t=np.arange(a.shape[1])
    target=p.first[:,None]^((t>=9*DAY)&(t<19*DAY))
    correct=(a==11+target)
    realized=np.where(correct,28.,4.)
    prediction=np.where(a==11,trace[:,:,13],trace[:,:,14])
    hunger=(trace[:,:,6]<24)&active
    sleep=(a==13)
    night=(((t//6+8)%24>=22)|((t//6+8)%24<7))
    # Death is an absorbing endpoint. Also report time-adjusted rates.
    rows=[]
    for i,idx in enumerate(p.ids):
        bites=np.flatnonzero(eating[i])
        row=dict(mode=mode,seed=seed,arm=arm,id=idx,alive=int(p.alive[i]),death=p.death[i],
                 lived=active[i].sum(),hungry=hunger[i].sum(),sleep=sleep[i].sum(),
                 bouts=p.sleep_onset[i],night=(sleep[i]&night).sum(),meals=len(bites),
                 gap=float(np.median(np.diff(bites))*10) if len(bites)>1 else 0.,
                 correct=correct[i].sum(),play=(a[i]<=10).sum(),walk=((a[i]==14)|(a[i]==15)).sum(),
                 spill=p.spill[i],errorsq=(((realized[i]-prediction[i])**2)*eating[i]).sum())
        for b in (9,19):
            window=slice(b*DAY,(b+1)*DAY)
            row[f'good{b}']=correct[i,window].sum()
            row[f'meals{b}']=eating[i,window].sum()
            good=np.flatnonzero(correct[i,window])
            row[f'lag{b}']=good[0]+1 if len(good) else DAY+1
            row[f'risk{b}']=int(active[i,b*DAY])
        rows.append(row)
    export(OUT/f'people-{label}.csv',rows)
    print(label,len(p.ids),p.alive.sum(),round(perf_counter()-began,1),flush=True)


def schedule(seeds,modes,workers):
    tasks=[(seed,arm,mode) for seed in seeds for mode in modes for arm in ARMS]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(case,tasks))


if __name__=='__main__':
    if sys.argv[1]=='first':
        schedule([12908,12301],['gru'],6)
    elif sys.argv[1]=='other':
        schedule([12908],['mean','private','last','blind','clock','pressure','nearsight','awake','forget','nodelay','instinct','shift'],7)
    elif sys.argv[1]=='new':
        for arm in ARMS:source(12307,arm)
        schedule([12307],sys.argv[2:],6)
    elif sys.argv[1]=='custom':
        schedule([int(sys.argv[2])],sys.argv[3:],6)
