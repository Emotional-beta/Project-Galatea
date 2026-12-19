"""Post-hoc. One fixed crank as the original K1 hand action, no time quota."""
from concurrent.futures import ProcessPoolExecutor
from bench import (CFG,SEEDS,OUT,BASE,T,G,LOC,initial,Garden,np)
from natural import dl

DIR=OUT/'native'


class Handle(Garden):
    def play(self,mask,draw):
        y=self.y
        t=self.tick-BASE
        site=LOC[y.pos]
        cand=mask&(site>=0)&(y.obj>=0).all(1)
        r=np.flatnonzero(cand)
        if len(r):
            p=y.pos[r,None]
            obj=y.obj[r]
            near=abs(G.X[obj]-G.X[p])+abs(G.Y[obj]-G.Y[p])
            dst=G.D[y.pos[r]]
            plain=(dst>24).all(1)&(p[:,0]>24)&(dst!=p).all(1)
            for j in (0,1):
                plain&=(dst!=y.bin[r,j,None]).all(1)&(p[:,0]!=y.bin[r,j])
            cand[r]=plain&(near>1).all(1)
            r=np.flatnonzero(cand)
        action=np.full(len(mask),10)
        if len(r):
            # All four walking gestures share the same ordinary terrain. The
            # crank is in reach, not underfoot, so there are no push actions.
            key=r,site[r]
            hist=np.stack([y.memory[r,0,4],self.finger[key]],axis=1)
            h=np.tanh(np.matmul(hist,y.m[r,:4])+y.m[r,None,4])
            score=np.einsum('nkj,nj->nk',h,y.v[r,:8])+y.v[r,8,None]
            val=dl.sigmoid(np.where(hist[:,:,3]==0,0,score))
            mass=np.exp((val-.5)*5/.48)
            total=4*mass[:,0]+mass[:,1]
            chance=.94*mass[:,1]/total+.06/5
            old=self.routine[r,0]
            u=draw[r,0]
            active=dl.sigmoid(np.log(u/(1-u))-4.15*old)<.05+.9*total/(5+total)
            self.routine[r,0]+=.012*(active-.5-old)
            grab=active&(draw[r,1]>=1-chance)
            move=active&~grab
            direction=np.floor(4*draw[r[move],1]/(1-chance[move])).astype(int)
            assert (direction<4).all()
            action[r[move]]=direction
            y.pos[r[move]]=G.D[y.pos[r[move]],direction]
            operated=r[grab]
            picked=operated,site[operated]
            self.progress[picked]+=1
            stage=1+(self.progress[picked]-1)%3
            self.stage[operated,t]=stage
            self.station[operated,t]=site[operated]
            self.offer[r,t]=chance
            self.signal[operated,t]=self.working[operated]&(stage==3)
            # Native sensory update. The predicted movement is an observation,
            # never an additive reward. Idle steps change only the activity habit.
            a=r[active]
            ix=active,grab[active].astype(int)
            hidden=h[ix]
            memory=hist[ix]
            effect=self.signal[a,t]
            pred=dl.sigmoid((hidden*y.u[a,:8]).sum(1)+y.u[a,8])
            grad=.12*(effect.astype(float)-pred)*(memory[:,3]!=0)
            delta=grad[:,None]*(1-hidden**2)*y.u[a,:8]
            y.m[a,:4]+=memory[:,:,None]*delta[:,None,:]
            y.m[a,4]+=delta
            y.u[a,:8]+=grad[:,None]*hidden
            y.u[a,8]+=grad
            neutral=.12*(.5-val[ix])
            y.v[a,:8]+=neutral[:,None]*hidden
            y.v[a,8]+=neutral
            memory[:,:3]=memory[:,1:].copy()
            memory[:,3]=np.where(effect,1,-1)
            y.memory[r[move],0,4]=memory[move[active]]
            self.finger[picked]=memory[grab[active]]
            y.hist[r,:5]=y.memory[r,0]
        other=mask&~cand
        if other.any():
            action[other]=super().play(other,draw)
        return action[mask]


def run(pair):
    seed,arm=pair
    p=initial(seed,arm)
    p.__class__=Handle
    p.expand(CFG['width'])
    n=len(p.ids)
    for obj in (p,p.y):
        for k,v in vars(obj).items():
            if isinstance(v,np.ndarray):
                setattr(obj,k,np.concatenate([v,v]))
    p.y.r=np.arange(n*2)
    p.working=p.y.r<n
    p.finger=np.zeros((n*2,2,4))
    p.progress=np.zeros((n*2,2),int)
    p.stage=np.zeros((n*2,T),'i1')
    p.station=np.full_like(p.stage,-1)
    p.signal=np.zeros_like(p.stage,bool)
    p.offer=np.zeros_like(p.stage,'f')
    z=p.run(T).reshape(2,n,T,16)
    assert p.alive.all() and (z[...,6]>0).all()
    same=np.cumsum(p.signal[:n],axis=1)-p.signal[:n]==0
    np.testing.assert_array_equal(z[0][same],z[1][same])
    np.testing.assert_array_equal(p.stage[:n][same],p.stage[n:][same])
    assert not p.signal[n:].any()
    assert (p.signal[:n]==(p.stage[:n]==3)).all()
    assert ((p.stage>0)==(p.station>=0)).all()
    archive={k:getattr(p,k).reshape(2,n,T) for k in ['stage','station','signal','offer']}
    DIR.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(DIR/f'{arm}-{seed}.npz',ids=p.ids[:n],trace=z,**archive)
    print(seed,arm,p.progress.sum(1).reshape(2,n).mean(1),flush=True)


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,[(s,a) for s in SEEDS for a in CFG['arms']]))
