"""002-F. Persistent weather and workshops, one uninterrupted life per branch."""
import sys
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tomorrow'))
from garden import Garden, DAY, grid, np, dl, write_csv
import habitat

CFG=json.loads((HERE/'config.json').read_text(encoding='utf-8'))
OUT=HERE/'results'
RAW=OUT/'life'
BASE=86*DAY
LENGTH=CFG['phase_days']*DAY
GROUPS={'old':CFG['old'],**{str(x):[x] for x in CFG['retests']+[CFG['new'],CFG['example']]}}
SEEDS=sum(GROUPS.values(),[])
G=grid(CFG['widths'][-1])
# Each row of REACH lists available physical slots in clockwise order.
PATCH=np.full(len(G.X),-1)
REACH=np.full((len(G.X),2),-1)
for j,(x,y) in enumerate(CFG['centers']):
    for k,(dx,dy) in enumerate(CFG['offsets']):
        pos=G.index[x+dx,y+dy]
        for q in [pos,*G.D[pos]]:
            assert PATCH[q] in (-1,j)
            PATCH[q]=j
            REACH[q,np.count_nonzero(REACH[q]>=0)]=k
assert (REACH[:,1]>=0).sum()==16


def key(s,a):
    return f'{a}-{s}.npz'


def rng(s,i,tag):
    return np.random.default_rng([CFG['seed'],int(s),int(i),tag])


def initial(s,a):
    src=OUT/'birth' if s==CFG['new'] else HERE.parent/'leisure/results/natural'
    p=Meadow.load(src/f'end86-{key(s,a)}')
    assert p.tick==BASE and p.width==45 and p.mode=='steady' and p.burn==.5
    p.expand(CFG['widths'][0])
    p.layout=np.stack([rng(s,i,1).permutation(4) for i in p.ids])
    p.estate=habitat.init(len(p.ids))
    p.finger=np.zeros((len(p.ids),4,4,4))
    return p


def episode(p,branch):
    # Record choice sets separately from post-action states. The time origin
    # stays at day 87 even when the second phase is loaded on another process.
    start=p.y.pos.copy()
    first=p.tick-BASE
    p.log=np.full((len(p.ids),LENGTH,5),-1,'i1')
    p.record_start=p.tick
    p.scene=np.empty((len(p.ids),LENGTH,4,4),'u1')
    z=p.run(LENGTH)
    assert p.alive.all() and (z[...,6]>0).all()
    log=p.log
    world=p.scene
    del p.log,p.record_start,p.scene
    token=key(p.seed,p.arm)
    np.savez_compressed(RAW/f'{branch}-{token}',ids=p.ids,layout=p.layout,start=start,
                        trace=z,note=log,state=world,first=first)
    name={'early':'end100','keep':'end114','swap':'swap114'}[branch]
    p.save(RAW/f'{name}-{token}')


class Meadow(Garden):
    def play(self,mask,draw):
        y=self.y
        site=PATCH[y.pos]
        eligible=mask&(site>=0)&(y.obj>=0).all(1)
        r=np.flatnonzero(eligible)
        if len(r):
            pos=y.pos[r,None]
            obj=y.obj[r]
            near=abs(G.X[obj]-G.X[pos])+abs(G.Y[obj]-G.Y[pos])
            dest=G.D[y.pos[r]]
            plain=(dest>24).all(1)&(pos[:,0]>24)&(dest!=pos).all(1)
            for j in (0,1):
                plain&=(dest!=y.bin[r,j,None]).all(1)&(pos[:,0]!=y.bin[r,j])
            eligible[r]=plain&(near>1).all(1)
            r=np.flatnonzero(eligible)
        action=np.full(len(mask),10)
        if len(r):
            slots=REACH[y.pos[r]]
            valid=slots>=0
            patch=site[r]
            kinds=self.layout[r[:,None],slots.clip(min=0)]
            ids=np.arange(len(r))
            hist=np.concatenate([y.memory[r,0,4,None,:],
                                 self.finger[r[:,None],patch[:,None],kinds]],axis=1)
            h=np.tanh(np.matmul(hist,y.m[r,:4])+y.m[r,None,4])
            score=np.einsum('nkj,nj->nk',h,y.v[r,:8])+y.v[r,8,None]
            val=dl.sigmoid(np.where(hist[:,:,3]==0,0,score))
            mass=np.exp((val-.5)*5/.48)
            weights=np.column_stack((np.repeat(mass[:,:1],4,axis=1),mass[:,1:]*valid))
            total=weights.sum(1)
            amount=4+valid.sum(1)
            u=draw[r,0]
            old=self.routine[r,0]
            active=dl.sigmoid(np.log(u/(1-u))-4.15*old)<.05+.9*total/(amount+total)
            self.routine[r,0]+=.012*(active-.5-old)
            prob=.94*weights/total[:,None]+.06*(weights>0)/amount[:,None]
            # Last legal option receives the tiny floating point remainder.
            index=np.minimum((prob.cumsum(1)<draw[r,1,None]).sum(1),amount-1)
            move=active&(index<4)
            pick=active&~move
            action[r[move]]=index[move]
            y.pos[r[move]]=G.D[y.pos[r[move]],index[move]]
            operators=r[pick]
            where=patch[pick]
            kind=kinds[ids[pick],index[pick]-4]
            t=self.tick-BASE
            effect=habitat.touch(self.estate,operators,where,kind,t,habitat.weather_at(t))
            if hasattr(self,'log'):
                col=self.tick-self.record_start
                self.log[r,col,0]=patch
                self.log[r,col,1:3]=np.where(valid,kinds,-1)
                self.log[operators,col,3]=kind
                self.log[operators,col,4]=effect
            # Same K1 sensory prediction rule as 002-E. A change in the object
            # is a sensory target only. Reaction strengths decay toward neutral.
            a=r[active]
            ix=active,np.maximum(index[active]-3,0)
            hidden=h[ix]
            memory=hist[ix]
            events=np.zeros(len(a),float)
            events[pick[active]]=effect
            pred=dl.sigmoid((hidden*y.u[a,:8]).sum(1)+y.u[a,8])
            grad=.12*(events-pred)*(memory[:,3]!=0)
            delta=grad[:,None]*(1-hidden**2)*y.u[a,:8]
            y.m[a,:4]+=memory[:,:,None]*delta[:,None,:]
            y.m[a,4]+=delta
            y.u[a,:8]+=grad[:,None]*hidden
            y.u[a,8]+=grad
            neutral=.12*(.5-val[ix])
            y.v[a,:8]+=neutral[:,None]*hidden
            y.v[a,8]+=neutral
            memory[:,:3]=memory[:,1:].copy()
            memory[:,3]=2*events-1
            y.memory[r[move],0,4]=memory[move[active]]
            self.finger[operators,where,kind]=memory[pick[active]]
            y.hist[r,:5]=y.memory[r,0]
        other=mask&~eligible
        if other.any():
            action[other]=super().play(other,draw)
        return action[mask]

    def step(self):
        t=self.tick-BASE
        habitat.advance(self.estate,t,habitat.weather_at(t))
        z=super().step()
        if hasattr(self,'scene'):
            self.scene[:,self.tick-self.record_start-1]=self.estate
        return z


def run(case):
    s,a=case
    token=key(s,a)
    p=initial(s,a)
    episode(p,'early')
    assert p.tick==100*DAY
    print('100',token,flush=True)
    for name in ('keep','swap'):
        q=Meadow.load(RAW/f'end100-{token}')
        q.expand(CFG['widths'][1])
        if name=='swap':
            q.layout=np.roll(q.layout,2,axis=1)
        episode(q,name)
        assert q.tick==114*DAY
        print(name,token,flush=True)


if __name__=='__main__':
    RAW.mkdir(exist_ok=True,parents=True)
    jobs=[(s,a) for s in (list(map(int,sys.argv[1:])) or SEEDS) for a in CFG['arms']]
    with ProcessPoolExecutor(max_workers=7) as pool:
        list(pool.map(run,jobs))
