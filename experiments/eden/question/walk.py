"""Run each distinct accepted departure on its own copy of the original body."""
import sys
from concurrent.futures import ProcessPoolExecutor
from flower import (NAT,RAW,BASE,CFG,SEEDS,W,G,Garden,distance,np,apparatus,
                    transfer,source,propose,observe)


class Walker(Garden):
    def play(self,mask,draw):
        t=self.tick-BASE
        active=mask&(t>=self.depart)&(self.touch<0)&(self.interrupt<0)
        act=np.full(len(mask),10)
        free=mask&~active
        if free.any():
            act[free]=super().play(free,draw)
        start=active&(t==self.depart)
        self.start_pos[start]=self.y.pos[start]
        engaged=active&~start
        there=engaged&(self.y.pos==self.goal)
        self.touch[there]=t
        r=np.flatnonzero(engaged&~there)
        if len(r):
            dest=G.D[self.y.pos[r]]
            dist=distance(dest,self.goal[r,None])
            best=dist==dist.min(1)[:,None]
            a=(best.cumsum(1)<=draw[r,0,None]*best.sum(1)[:,None]).sum(1)
            self.y.pos[r]=dest[np.arange(len(r)),a]
            act[r]=a
            self.reach[r[self.y.pos[r]==self.goal[r]]]=t
        return act[mask]

    def step(self):
        t=self.tick-BASE
        z=super().step()
        stop=(t>=self.depart)&(self.touch<0)&(self.interrupt<0)&(z[:,5]>10)
        self.interrupt[stop]=t
        return z


def execute(seed,key,f,take):
    active=take>=0
    pair=np.column_stack((np.where(active)[0],take[active]))
    keys,inv=np.unique(pair,axis=0,return_inverse=True)
    route=np.full_like(take,-1)
    route[active]=inv.ravel()
    idx,depart=keys.T
    m=len(idx)
    if not m:
        return dict(route=route,keys=keys,reach=np.array([],int),touch=np.array([],int),
                    interrupt=np.array([],int),start_pos=np.array([],int),trace=np.empty((0,0,16),'f'))
    p=Walker.load(source(seed)/f'end72-wide-{key}')
    assert p.tick==BASE
    np.testing.assert_array_equal(f['ids'],p.ids)
    p.expand(CFG['width'])
    for obj in (p,p.y):
        for k,v in vars(obj).items():
            if isinstance(v,np.ndarray):
                setattr(obj,k,v[idx].copy())
    p.y.r=np.arange(m)
    p.goal=f['site'][idx]
    p.depart=depart
    p.reach=np.full(m,-1)
    p.touch=np.full(m,-1)
    p.interrupt=np.full(m,-1)
    p.start_pos=np.full(m,-1)
    stop=max((f['wake'][idx]+W).max(),depart.max()+1)
    z=p.run(int(stop))
    assert p.alive.all() and (p.start_pos>=0).all()
    before=depart-1
    np.testing.assert_array_equal(p.start_pos,f['trace'][idx,before,0])
    np.testing.assert_array_equal(z[np.arange(m),before],f['trace'][idx,before])
    assert (distance(p.start_pos,p.goal)>=CFG['minimum_distance']).all()
    np.testing.assert_array_equal(z[np.arange(m),depart,5],10)
    hit=p.touch>=0
    assert (p.reach[hit]+1==p.touch[hit]).all()
    arrived=p.reach>=0
    assert (p.reach[arrived]==(depart+distance(p.start_pos,p.goal))[arrived]).all()
    assert (z[np.flatnonzero(hit),p.touch[hit],0]==p.goal[hit]).all()
    # Save just the changed suffix through the end of the observation window.
    length=f['wake'][idx]+W-depart
    trace=np.zeros((m,int(length.max()),16),'f')
    for k,(t,n) in enumerate(zip(depart,length)):
        trace[k,:n]=z[k,t:t+n]
    return dict(route=route,keys=keys,reach=p.reach,touch=p.touch,interrupt=p.interrupt,
                start_pos=p.start_pos,trace=trace)


def feedback(d):
    """Read a real outcome only at the time the selected intervention is executed."""
    test=np.full_like(d['take'],-1)
    predict=test.copy()
    answer=test.copy()
    for i,h,j in zip(*np.where(d['route']>=0)):
        k=d['route'][i,h,j]
        if not 0<=d['touch'][k]<d['wake'][i]+W:
            continue
        truth,demo,one,_,now,later=d['env'][i]
        action=d['command'][i,h,j]
        output=action==2 or action==(now if j==2 else truth)
        test[i,h,j]=int(output)
        p=observe(np.full(2,.5),2,True)
        if j==1:
            p=observe(p,demo,demo==truth)
        q=observe(p,action,output) if j!=2 else np.full(2,.5)
        predict[i,h,j]=round(2*q[1-one]) # twice P(open | other single lever)
        answer[i,h,j]=(1-one)==(later if j==2 else truth)
        if action!=2 and j!=2:
            assert predict[i,h,j]==2*answer[i,h,j]
    return dict(output=test,prediction2=predict,truth_other=answer)


def run(case):
    seed,arm=case
    key=f'{arm}-{seed}.npz'
    with np.load(NAT/f'life-{key}') as f:
        d={k:f[k] for k in f.files if k!='columns'}
    d['past']=transfer(seed,d['ids'],key)
    d['env'],d['info']=apparatus(seed,d['ids'])
    d.update(propose(seed,d,d['past'],d['env'],d['info']))
    paths=execute(seed,key,d,d['take'])
    d.pop('trace')
    d.update(paths)
    d.update(feedback(d))
    RAW.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(RAW/key,**d)
    print(seed,arm,len(d['ids']),int(d['eligible'].sum()),len(d['keys']),flush=True)


if __name__=='__main__':
    cases=[(s,a) for s in (list(map(int,sys.argv[1:])) or SEEDS) for a in CFG['arms']]
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,cases))
