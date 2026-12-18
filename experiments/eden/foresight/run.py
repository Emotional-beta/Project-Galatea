"""Run from this directory with python run.py. No writes to J."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import csv
import sys
import random
from time import perf_counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
sys.path.insert(0,str(ROOT.parent/'purpose'))
from touch import Touch
from yard import I, ARMS, D, RAMP
from model import Model, options, plan, region

IDS = [609]+random.Random(712).sample([i for i in range(1024) if i!=609],23)
D = D.tolist()
RAMP = RAMP.tolist()


def actual(s,a,wall=-2,tie=1):
    legal,j = options(s,wall,tie)
    if a not in legal:
        return s
    t = list(s)
    if a<4:
        t[0] = D[s[0]][a]
    elif a==4 and s[j]>=0:
        t[j] = -1
    else:
        t[j] = RAMP[s[0] if a==4 else D[s[0]][a-5]]
    return tuple(t)


def train(seed,arm):
    p = Touch.resume(seed,arm)
    for k,v in vars(p).items():
        setattr(p,k,v[IDS])
    p.r = np.arange(len(IDS))
    p.memory = np.zeros((len(IDS),3,5,4))
    p.energy += 24
    p.diet += 1
    p.at += 600
    p.energy -= 1
    rng = np.random.default_rng([825,seed])
    histories = [[] for _ in IDS]
    for i in range(460):
        s = np.column_stack((p.pos,p.obj)).tolist()
        x = p.step(rng.random((len(IDS),3))).tolist()
        if (i+1)%20==0:
            p.energy -= 1
        for records,b,y in zip(histories,s,x):
            a = 4 if y[5]==9 else y[5]
            t = tuple(y[:3])
            assert actual(tuple(b),a,tie=y[6]+1)==t
            records.append((tuple(b),a,t))
    return p,histories


def values(m,v,h):
    # Frozen J preference readout with Touch's two occupied contexts.
    z = np.tanh(h @ m[:4]+m[4]) @ v[:8]+v[8]
    return np.where(h[:,:,-1]!=0,1/(1+np.exp(-z))-.5,0.)


def predict_test(records,seed):
    rng = random.Random(seed)
    past = records[-256:-4]
    models = {m:Model(past,m) for m in ('memory','count','blind')}
    models['recent'] = Model(past[-4:])
    models['static'] = Model()
    shuffled = Model(past)
    shuffled.compile()
    # Shuffle effects across episodes before either level of lookup.
    from model import effect,key
    from collections import defaultdict, Counter
    labels = [effect(s,t) for s,a,t in past]
    rng.shuffle(labels)
    c = defaultdict(Counter)
    for (s,a,_),e in zip(past,labels):
        c[key(s,a)][e]+=1
        c[key(s,a),s[0]][e]+=1
    shuffled.table = {k:v.most_common(1)[0][0] for k,v in c.items()}
    models['shuffled'] = shuffled
    seen = {s for s,a,t in records}
    rows = []
    for i in range(64):
        while True:
            p,b = rng.sample(range(25),2)
            s = (p,(-1,p)[i%2],b)
            if s not in seen:
                break
        # Probe pick/drop, push and locomotion. Commands beyond the edge fail.
        a = 4 if i%4<2 else rng.choice(options(s)[0])
        seq = [a]+[rng.randrange(5) for _ in range(3)]
        predictions = {}
        for name,m in models.items():
            t = s
            for h,a in enumerate(seq,1):
                start = perf_counter()
                t = m.predict(t,a) if a in options(t)[0] else t
                predictions[name,h] = t,perf_counter()-start
        for h,a in enumerate(seq,1):
            s = actual(s,a)
            if h in (1,4):
                for name in models:
                    t,_ = predictions[name,h]
                    cost = sum(predictions[name,k][1] for k in range(1,h+1))
                    rows.append((name,h,t==s,t[1:]==s[1:],(-1 in t)==(-1 in s),
                                 tuple(x for x in options(s)[0] if x<4)==
                                 tuple(x for x in options(t)[0] if x<4),cost*1e6))
    for name in models:
        for h in (1,4):
            x = np.mean([r[2:] for r in rows if r[:2]==(name,h)],axis=0)
            yield dict(mode=name,h=h,**dict(zip(('exact','objects','hand','walk','us'),x)))


def simulate(model,s,bins,v,mode,seed,n,habit,goal=None,wall=-2,pause=0,prior=None,
             checkpoint=None):
    rng = random.Random(seed)
    perm = random.Random(seed+1)
    route = ()
    if checkpoint is not None:
        if mode!='free' or goal:
            raise ValueError('checkpoint supports free life')
        if 'pending' in checkpoint:
            route = tuple(map(int,checkpoint['pending']))
            rng.setstate((3,tuple(map(int,checkpoint['rng'])),None))
    trace = []
    visits = np.ones((2,5)) if mode=='novelty' else None
    if prior is not None and visits is not None:
        for r in prior:
            if r[5]>=0:
                visits[r[4]-1,r[5]] += 1
    for i in range(n):
        legal,j = options(s,wall,rng.choice((1,2)))
        think = False
        if i<pause:
            a = 10
        elif mode=='habit':
            a = habit[i%len(habit)]
        elif mode=='random':
            a = rng.choice(legal+(10,))
        else:
            if not route:
                scores = 1/visits if visits is not None else v
                route = plan(model,s,bins,scores,wall,1 if mode=='off' else 6,
                             goal,perm if mode=='shuffle' else None)
                if mode!='off':
                    think = True
            if think:
                a = 10
                route = route or (rng.choice(legal+(10,)),)
            elif route:
                a,route = route[0],route[1:]
            else:
                a = rng.choice(legal+(10,))
        t = actual(s,a,wall,j)
        changed = j if t[j]!=s[j] else 0
        area = region(t[j],bins) if changed and t[j]>=0 else -1
        if area>=0 and visits is not None:
            visits[j-1,area] += 1
        trace.append((*t,a,changed,area,int(think)))
        s = t
    if checkpoint is not None:
        checkpoint.update(pending=np.array(route,dtype=np.int8),
                          rng=np.array(rng.getstate()[1],dtype=np.uint32))
    return trace


def events(log):
    return [2*(r[4]-1)+r[5] for r in log if r[5] in (0,1)]


def assess(model,s,bins,v,mode,seed,habit,checkpoint=None):
    prescribed = (2,0) if mode.startswith('task') else None
    policy = mode.removeprefix('task_')
    log = simulate(model,s,bins,v,policy,seed,460,habit,prescribed,checkpoint=checkpoint)
    first = events(log[:230])
    counts = [first.count(i) for i in range(4)]
    ok = max(counts)>=2 and counts.count(max(counts))==1
    c = counts.index(max(counts)) if ok else -1
    goal = prescribed or (1+c//2,c%2)
    result = dict(mode=mode,candidate=c,ok=int(ok),repeat=int(ok and c in events(log[230:])),
                  water=sum(r[5]==2 for r in log),thought=sum(r[6] for r in log),
                  spread=np.ptp(v))
    for label in ('open','blocked','done','moved','unrelated','pause'):
        hit = touch = False
        if ok or prescribed:
            j,k = goal
            start = [12]*3
            start[3-j] = 3 if label=='unrelated' else 1
            start[j] = bins[k] if label=='done' else 22 if label=='moved' else 12
            x = simulate(model,tuple(start),bins,v,policy,seed+17,24,habit,prescribed,
                         (12+bins[k])//2 if label=='blocked' else -2,
                         4 if label=='pause' else 0,log[:230])
            hit = 2*(j-1)+k in events(x)
            touch = any(r[4]==j for r in x)
        result[label] = int(touch if label in ('moved','done') else hit)
    result['stop'] = result['moved']-result['done']
    return result,log


def batch(args):
    seed,arm = args
    p,histories = train(seed,arm)
    with np.load(I/f'child-{seed}.npz') as z:
        m,v = z[arm+'_m'][IDS,6:],z[arm+'_v'][IDS]
    forecasts, tests = [],[]
    for i,(idx,records) in enumerate(zip(IDS,histories)):
        meta = dict(seed=seed,arm=arm,id=idx)
        draw = seed*1024+idx
        forecasts.extend({**meta,**x} for x in predict_test(records,draw))
        model = Model(records,'count')
        natural = values(p.m[i],p.v[i],p.memory[i,1:])
        child = values(m[i],v[i],p.memory[i,1:])
        bins = tuple(p.bin[i].tolist())
        for mode in ('free','off','shuffle','child','novelty','random','habit','task_free','task_off','task_shuffle'):
            start = perf_counter()
            checkpoint = {} if idx==609 and mode=='free' else None
            row,log = assess(model,records[-1][2],bins,child if mode=='child' else natural,
                             mode,draw,[a for s,a,t in records[-4:]],checkpoint)
            tests.append({**meta,**row,'ms':1000*(perf_counter()-start)})
            if idx==609 and mode=='free':
                np.savez_compressed(OUT/f'{arm}-{seed}.npz',
                    **{k:x[i] for k,x in vars(p).items() if k!='r'},
                    seed=seed,arm=arm,id=idx,draw=draw,**checkpoint,
                    final_at=p.at[i]+14400,final_diet=p.diet[i]+1,final_energy=p.energy[i],
                    final_pos=log[-1][0],final_obj=log[-1][1:3],
                    records=np.array([(*s,a,*t) for s,a,t in model.records],dtype=np.int8),
                    trace=np.array(log,dtype=np.int8))
    print(seed,arm,flush=True)
    return forecasts,tests


def restore(path):
    """Load the frozen free-life policy, body, pending actions and random stream."""
    with np.load(path) as z:
        model = Model([(tuple(r[:3]),r[3],tuple(r[4:])) for r in z['records'].tolist()],'count')
        state = (int(z['final_pos']),*z['final_obj'].tolist())
        body = {k:int(z['final_'+k]) for k in ('energy','at','diet')}
        memory = {k:z[k] for k in ('rng','pending')}
        return model,state,tuple(z['bin'].tolist()),values(z['m'],z['v'],z['memory'][1:]),body,memory


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(batch,[(s,a) for s in (12301,12901) for a in ARMS]))
    for i,name in enumerate(('prediction','pursuit')):
        with (OUT/f'{name}.csv').open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=results[0][i][0])
            writer.writeheader()
            for result in results:
                writer.writerows(result[i])
