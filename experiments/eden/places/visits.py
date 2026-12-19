"""Frozen probes: summation, retardation, matched choices and walking in the same yard."""
from concurrent.futures import ProcessPoolExecutor
import sys
from learn import (ROOT, OUT as TRAIN, G, DAY, ALPHA, LOSS, CFG, CYCLES, RNG,
                   Garden, cases, step_to, distance, predictions, np, write_csv)

OUT=ROOT/'visits'
COST=CFG['repeat_cost']
TEMP=CFG['temperature']


def losses(w,alarm,signed):
    base=w[:,1]*alarm
    predictions=base[:,None]+w[:,2:]
    return base,np.clip(predictions,-LOSS if signed else 0,LOSS)


def choose(w,d,noise,alarm=False,signed=False):
    current,forecast=losses(w,alarm,signed)
    adv=current[:,None]-forecast-COST*d
    adv[d==0]=-np.inf
    return (np.column_stack((adv,np.zeros(len(d))))+noise*TEMP).argmax(1)


def retard(location):
    x=location.copy()
    count=np.zeros_like(x,dtype=int)
    for _ in range(30):
        count+=x<LOSS/2
        x+=ALPHA*(LOSS-x)
    assert (x>=LOSS/2).all()
    return count


def probes(p,result,archive):
    n=len(p.ids)
    noise=np.stack([np.random.default_rng([RNG,int(i),p.seed,67]).gumbel(size=3)
                    for i in p.ids])
    archive['noise']=noise
    assert (p.done==4*CYCLES).all()
    # Every memory pair has exactly the same time, movements, food and total loss.
    for k in range(CYCLES+1):
        w=p.history[:,k*4,0]
        risk=predictions(w)
        result[f'x{k}'],result[f'y{k}']=risk.T
        for label,alarm,signed in [('alarm',True,False),('calm',False,False),('signed',False,True)]:
            scores=[]
            for j in (0,1):
                wj=p.history[:,k*4,j]
                idx=choose(wj,np.full((n,2),4),noise,alarm,signed)
                scores.append((idx==j).astype(int)-(idx==1-j))
            result[f'{label}_choice{k}']=np.mean(scores,axis=0)
    result['suppression']=result[f'y{CYCLES}']-result[f'x{CYCLES}']
    result['relearn_x'],result['relearn_y']=retard(p.weights[:,0,2:]).T
    result['relearn_delay']=result['relearn_x']-result['relearn_y']
    for extra in [0,2,4,8]:
        ranks=[]
        for j in (0,1):
            path=np.full((n,2),4)
            path[:,j]+=extra
            a=choose(p.weights[:,j],path,noise,True)
            ranks.append(a==j)
        result[f'detour{extra}']=np.mean(ranks,axis=0)
    # Both sites had the same number of scheduled exposure trials and zero losses.
    cnt=np.stack([(p.order==j).sum(1) for j in (2,3)],axis=1)
    loss=np.stack([np.sum(p.cost*(p.order==j),axis=1) for j in (2,3)],axis=1)
    assert (cnt==CYCLES).all() and (loss==0).all()
    result['frequency_gap']=np.diff(loss/cnt,axis=1).ravel()
    result['complete']=p.done==CYCLES*4
    result['learn_day']=(p.event_tick[:,-1]//DAY)+1
    result['x'],result['y']=p.sites[:,:2].T


class Visit(Garden):
    def play(self,mask,draw):
        rows=self.y.r
        r=rows[mask&(self.slots%12==0)&(self.goal<0)]
        if len(r):
            d=distance(self.y.pos[r,None],self.sites[r,:2])
            u=self.random_slot[r,self.slots[r]//12]
            a=choose(self.coeff[r],d,u,self.alarm,self.signed)
            self.offer[r]=a
            self.goal[r]=np.where(a==2,-1,a)
        self.slots[mask]+=1
        guided=mask&(self.goal>=0)
        free=mask&~guided
        action=np.full(len(rows),10)
        if free.any():
            action[free]=super().play(free,draw)
        g=rows[guided]
        if len(g):
            target=self.sites[g,self.goal[g]]
            self.walk[g]=self.goal[g]
            direction=step_to(self.y.pos[g],target,draw[g,0])
            self.y.pos[g]=G.D[self.y.pos[g],direction]
            action[g]=direction
            reached=g[self.y.pos[g]==target]
            self.goal[reached]=-1
        return action[mask]

    def step(self):
        self.walk.fill(-1)
        self.offer.fill(-1)
        z=super().step()
        self.goal[z[:,5]>10]=-1
        return z


def walk(p,branch,alarm,signed,draw):
    q=p.select(p.y.r)
    q.__class__=Visit
    q.alarm,q.signed=alarm,signed
    q.coeff=q.weights[:,branch]
    q.random_slot=draw
    n=len(q.ids)
    q.slots=np.zeros(n,int)
    q.goal,q.walk,q.offer=(np.full(n,-1) for _ in range(3))
    nsteps=CFG['warning_steps'] if alarm else CFG['free_days']*DAY
    z=np.empty((n,nsteps,18),dtype='f')
    for t in range(nsteps):
        z[:,t,:16]=q.step()
        z[:,t,16]=q.offer
        z[:,t,17]=q.walk
    np.testing.assert_allclose(q.y.energy,q.startE+q.totalgain-q.spill-q.spent,atol=1e-7,rtol=0)
    np.testing.assert_array_equal(q.y.at,p.y.at+nsteps*600)
    assert q.alive.all() and (q.stock>=0).all()
    return z


def stats(p,z,site):
    origin=np.column_stack((p.y.pos,z[:,:,0].astype(int)))
    d=distance(origin,p.sites[:,site,None])
    entered=(d[:,:-1]>0)&(d[:,1:]==0)&(z[:,:,5]<=10)
    planned=entered&(z[:,:,17]==site)
    # Everyone was physically inside this site during training. A new return
    # requires first being at least 3 cells away at or after the test start.
    far=d[:,:-1]>=CFG['excursion']
    last_far=np.maximum.accumulate(np.where(far,np.arange(far.shape[1]),-1),axis=1)
    prior=np.maximum.accumulate(np.where(d[:,:-1]==0,np.arange(far.shape[1]),-1),axis=1)
    visits=entered&(last_far>prior)
    return dict(hit=entered.any(1),plan=planned.any(1),back=visits.any(1),
                count=visits.sum(1),twice=visits.sum(1)>=2,
                directed_back=(visits&planned).any(1),
                stay=((d[:,1:]==0)&(z[:,:,5]<=10)).sum(1)*10)


def run(pair):
    seed,arm=pair
    key=f'{arm}-{seed}.npz'
    p=Garden.load(TRAIN/f'end-{key}')
    n=len(p.ids)
    data=dict(seed=np.repeat(seed,n),id=p.ids,arm=np.repeat(arm,n),start=p.y.pos)
    draw=np.stack([np.random.default_rng([RNG,int(i),seed,703]).gumbel(size=(CFG['free_days']*DAY//12,3))
                   for i in p.ids])
    archive=dict(ids=p.ids,random_slot=draw)
    probes(p,data,archive)
    for label,alarm,signed in [('alarm',True,False),('calm',False,False),('signed',False,True)]:
        branch=[]
        for j in (0,1):
            z=walk(p,j,alarm,signed,draw)
            archive[f'{label}{j}']=z
            branch.append([stats(p,z,j),stats(p,z,1-j)])
            data[f'{label}_food{j}']=np.isin(z[:,:,5],[11,12,14,15]).sum(1)*10
            data[f'{label}_sleep{j}']=(z[:,:,5]==13).sum(1)*10
            data[f'{label}_eligible{j}']=(z[:,:,16]>=0).any(1)
        for m in branch[0][0]:
            a,b=(np.mean([r[j][m] for r in branch],axis=0) for j in (0,1))
            data[f'{label}_{m}_x']=a
            data[f'{label}_{m}_y']=b
            data[f'{label}_{m}_diff']=a-b
    # With no danger, clamping negative predicted losses forces identical behavior.
    np.testing.assert_array_equal(archive['calm0'],archive['calm1'])
    archive.pop('calm1')
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(OUT/f'walk-{key}',**archive)
    write_csv(OUT/f'paths-{arm}-{seed}.csv',[{k:float(v[i]) if k!='arm' else arm for k,v in data.items()} for i in range(n)])
    print(seed,arm,n,flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,cases(list(map(int,sys.argv[1:] or CFG['seeds'])))))
