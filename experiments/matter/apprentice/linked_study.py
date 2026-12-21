"""Independent short-history replication with a learned dependency between readings."""
from visits import OUT, read, write, stream, observe
from freeplay import Explorer, enter, decode
from effects import readings, associations, questions
from aims import make_plan, attempt
from first_study import FIRM, BUDGET
from evidence03 import uncertainty
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from collections import Counter, defaultdict
from time import perf_counter
import json
import numpy as np

DEST=OUT/'aim'/'linked'
CACHE=OUT/'work'/'linked'
KEYS=range(4000,4064)
LABELS=['single','coupled']
METRICS=['hit','shuffled','chance','literal']


def case(key,resume):
    folder=CACHE/str(key)
    files=[folder/(stem+'.csv') for stem in ('practice','plans','exam')]
    if resume and all(p.is_file() for p in files):
        result=[read(p) for p in files]
        assert len(result[0])==BUDGET and all(r['key']==str(key) for rows in result for r in rows)
        return result
    explorer=Explorer()
    rows=[enter(key,j,explorer)[1] for j in range(BUDGET)]
    assert all(r['residual']==0 for r in rows)
    book=[decode(r) for r in rows]
    known=readings(book)
    scores=associations(book)
    exposure=sorted(set((r['a'],r['b']) for r in rows))
    plans=[]
    tests=[]
    for i,(a,b) in enumerate(exposure):
        pair=observe(16,6,a,b,'shift',key)[2:4]
        stock=[(4*i+j,cut,int(stream(94,key,a,b,j).integers(1,2**31)))
               for j,cut in enumerate([4,6,10,12])]
        for label in LABELS:
            problem=['own'] if FIRM in known else ['own','firm']
            calculated={}
            for task in problem:
                target=FIRM if task=='firm' else None
                plan=make_plan(key,book,pair,requested=target,coupled=label=='coupled')
                z=plan['target']
                assert z not in known
                if z is not None and task=='own':
                    assert z in questions(book)
                info=dict(key=key,a=a,b=b,first=pair[0],second=pair[1],label=label,task=task,
                          target=''.join(map(str,z)) if z else '',forecast=plan['forecast'],
                          association=plan['bond'],level01=scores[0,1],level02=scores[0,2],
                          level12=scores[1,2],firm_seen=int(FIRM in known))
                totals=dict.fromkeys(METRICS,0)
                if z is not None:
                    for j,cut,seed in stock:
                        if (j,z) not in calculated:
                            calculated[j,z]=attempt(key,plan,16,cut,a,b,seed,'shift')
                        path,out=calculated[j,z]
                        assert out['chance']==out['literal'] and not out['residual']
                        tests.append(dict(**info,card=j,cut=cut,seed=seed,**out,
                                          steps=json.dumps(path,separators=(',',':'))))
                        for name in METRICS:
                            totals[name]+=out[name]
                plans.append(dict(**info,**totals,trial_count=4*int(z is not None)))
    for p,items in zip(files,(rows,plans,tests),strict=True):
        tmp=p.with_suffix('.tmp')
        write(tmp,items)
        tmp.replace(p)
    return [rows,plans,tests]


def report():
    lines=[]
    delta=[]
    plans=read(DEST/'plans.csv')
    raw=read(DEST/'exam.csv')
    units={}
    for task in ('own','firm'):
        for label in LABELS:
            selected=[r for r in plans if r['task']==task and r['label']==label]
            bykey=defaultdict(list)
            for r in selected:
                bykey[int(r['key'])].append(r)
            main=[r for r in raw if r['task']==task and r['label']==label]
            assert len(main)==sum(int(r['trial_count']) for r in selected)
            assert all(sum(int(r[k]) for r in main)==sum(int(r[k]) for r in selected)
                       for k in METRICS)
            if task=='own':
                assert set(bykey)==set(KEYS)
            lines.append(f'{task} {label} {len(bykey)} books {len(selected)} pairs '
                         f'{len(main)} trials {Counter(r["target"] or "abstain" for r in selected)}')
            if label=='coupled':
                lines.append(f'associations per book {Counter(v[0]["association"] for v in bykey.values())}')
            for name in METRICS:
                n=sum(int(r[name]) for r in selected)
                once=sum(int(r[name])>0 for r in selected)
                twice=sum(int(r[name])>=2 for r in selected)
                lines.append(f'{name}: {n} trials, {once} once, {twice} twice')
                units[task,label,name]={k:float(np.mean([int(r[name])>=2 for r in pairs]))
                                        for k,pairs in bykey.items()}
            wins=[r for r in main if r['hit']=='1']
            lines.append(f'wins with no fallback {sum(r["fallback"]=="0" for r in wins)}/{len(wins)}')
        for label,name in [('single','hit'),('coupled','shuffled'),('coupled','chance')]:
            a=units[task,'coupled','hit']
            b=units[task,label,name]
            assert set(a)==set(b)
            d=uncertainty(np.array([a[k]-b[k] for k in sorted(a)]))
            delta.append(dict(task=task,model=label,comparison=name,**d))
            lines.append(f"repeat vs {label}/{name} {d['difference']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]")
    write(DEST/'contrasts.csv',delta)
    data='\n'.join(lines)+'\n'
    (DEST/'report.txt').write_text(data,encoding='utf8')
    print(data)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    start=perf_counter()
    data=[[],[],[]]
    with ProcessPoolExecutor(args.workers) as pool:
        for i,block in enumerate(pool.map(partial(case,resume=args.resume),KEYS),1):
            for dataset,more in zip(data,block,strict=True):
                dataset.extend(more)
            if i==1 or i%8==0:
                print(i,'of 64',round(perf_counter()-start,1),flush=True)
    for items,stem in zip(data,('practice','plans','exam'),strict=True):
        write(DEST/(stem+'.csv'),items)
    report()
