"""Probe intention retention after a lived interruption. Run from foresight/."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import csv
import sys
from collections import deque,Counter
from pathlib import Path
import numpy as np
from model import Model,options
from run import actual

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'days'))
from daylife import Days,OUT,ARMS,DAY
SEED = 12908
START,END = 7*DAY,10*DAY
WINDOW = 24
POLICIES = ('natural','keep','other','recent','blocked','irrelevant','done','moved')


def episode(x,idx):
    """Choose destinations using only evidence available before pickup."""
    a = x[:,5].astype(int)
    holding = (x[:,1:3]<0).any(1)
    interrupts = np.flatnonzero((a[START:END]>10)&(a[START:END]<16)&
                                (a[START-1:END-1]<=10)&holding[START-1:END-1])+START
    for t in interrupts:
        take = np.flatnonzero(a[START:t]==9)+START
        if not len(take):
            continue
        resume = t
        while resume<len(a) and 10<a[resume]<16:
            resume+=1
        if not np.any(a[t:resume]<=13):
            continue
        u = take[-1]
        j = 1 if x[u,1]<0 else 2
        assert (x[u:resume,j]==-1).all()
        data = dict(take=u,start=t,back=resume,item=j,sleep=int(13 in a[t:resume]),
                    eat=int(np.isin(a[t:resume],[11,12]).any()),returned=int(resume<len(a) and a[resume]<=10))
        landed = (x[1:u,j]!=x[:u-1,j]) & (x[1:u,j]>=0)&(a[1:u]<=10)
        counts = Counter(x[1:u,j][landed].astype(int).tolist())
        data['sites'] = len(counts)
        if len(counts)<2 or not data['returned']:
            return data,None
        rng = np.random.default_rng([8821,SEED,idx,int(u)])
        weights = np.array(list(counts.values()))**(-.5)
        q,alt = rng.choice(list(counts),2,replace=False,p=weights/weights.sum()).tolist()
        p = int(x[resume-1,0])
        def distance(r):
            return abs(p%5-r%5)+abs(p//5-r//5)
        # 2 and 7 slide to the center, hence never stationary landing sites.
        match = [r for r in range(25) if r not in (2,7,q) and distance(r)==distance(q)]
        moved = int(rng.choice(match)) if match else -1
        data.update(goal=q,other=alt,moved=moved,dist=distance(q),alt_dist=distance(alt),
                    seen=counts[q],mismatch=int(p!=q))
        records = [(tuple(x[k-1,:3].astype(int).tolist()),4 if a[k]==9 else a[k],
                    tuple(x[k,:3].astype(int).tolist())) for k in np.flatnonzero(a[:t]<=10)[-256:] if k]
        return data,(Model(records,'count'),Model(records[-4:],'count'))
    return {},None


def search(m,state,j,q,block):
    """Breadth first over predicted effects; node includes the object location."""
    if state[j]==q:
        return ()
    queue = deque([(state,())])
    known = {state}
    while queue:
        s,path = queue.popleft()
        legal,item = options(s)
        for a in legal:
            if a>=4 and item!=j:
                continue
            t = m.predict(s,a)
            if t in known or (block and t[0]==q and t[0]!=s[0]):
                continue
            step = path+(a,)
            if t[j]==q:
                return step
            if len(step)<12:
                queue.append((t,step))
                known.add(t)
    return ()


class Branch(Days):
    def play(self,mask,draw):
        y = self.y
        controlled = mask & (self.tick>=self.onset)&(self.tick<self.onset+WINDOW)
        rest = mask & ~controlled
        actions = np.full(len(mask),10,int)
        if rest.any():
            actions[rest] = super().play(rest,draw)
        for r in np.flatnonzero(controlled):
            d,models,mode = self.cases[r]
            j = d['item']
            q = d['other'] if mode=='other' else d['goal']
            block = mode=='blocked'
            model = models[mode=='recent']
            s = (int(y.pos[r]),*y.obj[r].tolist())
            if s[j]==q:
                continue
            if self.last[r]!=self.tick-1:
                self.paths[r] = ()
            self.last[r] = self.tick
            if not self.paths[r]:
                self.paths[r] = search(model,s,j,q,block)
                self.thinks[r]+=1
                continue
            a,*tail = self.paths[r]
            self.paths[r] = tail
            t = actual(s,a,tie=1 if draw[r,2]>=.5 else 2)
            if block and t[0]==q and t[0]!=s[0]:
                t = s
            if t!=model.predict(s,a):
                self.paths[r] = ()
            y.pos[r] = t[0]
            y.obj[r] = t[1:]
            actions[r] = a if a!=4 or -1 in s else 9
        return actions[mask]


def run_arm(arm):
    p = Days.load(OUT/f'day7-full-{arm}-{SEED}.npz')
    with np.load(OUT/f'log-full-{arm}-{SEED}.npz') as z:
        x = z['trace']
        np.testing.assert_array_equal(z['ids'],p.ids)
    assert p.tick==START
    episodes = [episode(row,int(idx)) for row,idx in zip(x,p.ids)]
    n = len(episodes)
    # Repeat the checkpoint, retaining the original identity and draw stream.
    indices = np.tile(np.arange(n),len(POLICIES))
    b = Branch.__new__(Branch)
    for k,v in vars(p).items():
        setattr(b,k,v[indices] if isinstance(v,np.ndarray) else v)
    for k,v in vars(b.y).items():
        setattr(b.y,k,v[indices])
    b.y.r = np.arange(len(indices))
    b.cases = [(d,m,mode) for mode in POLICIES for d,m in episodes]
    b.onset = np.array([d['back'] if m and mode!='natural' else 10**6 for d,m,mode in b.cases])
    b.last = np.full(len(indices),-2)
    b.paths = [() for _ in indices]
    b.thinks = np.zeros(len(indices),int)
    result = [dict(arm=arm,id=int(i),**d,eligible=int(m is not None)) for i,(d,m) in zip(p.ids,episodes)]
    end = max([END]+[d['back']+WINDOW for d,m in episodes if m])
    for tick in range(START,end):
        for r in np.flatnonzero(b.onset==tick):
            d,m,mode = b.cases[r]
            j = d['item']
            assert b.y.obj[r,j-1]==-1
            if mode=='done':
                b.y.obj[r,j-1] = d['goal']
            if mode=='moved' and d['moved']>=0:
                b.y.obj[r,j-1] = d['moved']
            if mode=='irrelevant':
                b.y.obj[r,2-j] = (b.y.obj[r,2-j]+1)%25
        old = b.y.obj.copy()
        step = b.step()
        np.testing.assert_allclose(step[:n],x[:,tick],atol=1e-5,rtol=0)
        for i in np.flatnonzero((b.onset[n:2*n]<=tick)&(tick<b.onset[n:2*n]+WINDOW)):
            row = result[i]
            j = row['item']-1
            for offset,mode in enumerate(POLICIES):
                r = i+offset*n
                if mode=='moved' and row['moved']<0:
                    continue
                a = int(step[r,5])
                changed = b.y.obj[r,j]!=old[r,j]
                hit = changed and b.y.obj[r,j]==row['goal']
                for name,value in (('hit',hit),('touch',changed),('push',hit and 5<=a<=8),
                                   ('alt',changed and b.y.obj[r,j]==row['other']),('break',10<a<16)):
                    key = mode+'_'+name
                    row[key] = max(row.get(key,0),int(value))
                row[mode+'_think'] = b.thinks[r]
    print(arm,end,flush=True)
    return result


def write(name,rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/'results'/f'return-{name}.csv').open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def compare(rows):
    for a,b,mask in [('keep_hit','other_hit','all'),('keep_hit','recent_hit','all'),
                     ('keep_hit','natural_hit','all'),('keep_hit','irrelevant_hit','all'),
                     ('blocked_push','keep_push','blocked'),('moved_touch','done_touch','matched'),
                     ('natural_hit','natural_alt','equal')]:
        def included(r):
            if not r['eligible']:
                return False
            return {'all':True,'blocked':r['dist']>0,'matched':r['moved']>=0,
                    'equal':r['dist']==r['alt_dist']}[mask]
        sample = [r for r in rows if included(r)]
        delta = np.array([r[a]-r[b] if included(r) else 0 for r in rows]).reshape(3,-1).mean(0)
        rng = np.random.default_rng(2257)
        low,high = np.quantile(rng.choice(delta,(2000,len(delta))).mean(1),[.025,.975])
        yield dict(a=a,b=b,mask=mask,eligible=len(sample),first=sum(r[a] for r in sample),
                   second=sum(r[b] for r in sample),pp=100*delta.mean(),lo=100*low,hi=100*high)


if __name__=='__main__':
    rows = [r for arm in ARMS for r in run_arm(arm)]
    assert len(rows)==3*256
    assert np.all(np.array([r['id'] for r in rows]).reshape(3,-1)==[r['id'] for r in rows[:256]])
    write('episodes',rows)
    write('paired',list(compare(rows)))
