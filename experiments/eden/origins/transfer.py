"""A one-off goal probe in isolated continuations. See TRANSFER.md."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from world import Grove, CFG, DAY, RAW, OUT, SEEDS, key, np, sys, f, recall

START=226*DAY
WINDOW=7*DAY
END=WINDOW+4*DAY
FORK=OUT/'transfer'
ARMS=['tie','open','avoid']


def comparison(net,r,today,options):
    # Sum of differences across six horizons. Each candidate model reads
    # only one lag. Thus the terms involving today's context occur once per
    # model in that sum; forecasts for all other dates cancel.
    pred=[]
    for k in options.T:
        local=today.copy()
        local[np.arange(len(r)),k]=1
        mem=np.repeat(local[:,None,:],recall.LAGS,axis=1)
        code=recall.codes(mem)
        pred.append((recall.weights(net.link_score[r,1])*recall.values(net,r,code,1)).sum(1))
    return pred[1]-pred[0]


def quantile(p,r,j,options,second):
    # Put the selection variate at the centre of the desired hand interval.
    # The usual K1 implementation still executes and learns from the gesture.
    y=p.y
    past=np.concatenate([y.memory[r,0,4,None,:],p.finger[r[:,None],j[:,None],options]],axis=1)
    h=np.tanh(past@y.m[r,:4]+y.m[r,None,4])
    score=np.einsum('nkj,nj->nk',h,y.v[r,:8])+y.v[r,8,None]
    value=f.dl.sigmoid(np.where(past[:,:,3]==0,0,score))
    mass=np.exp((value-.5)*5/.48)
    total=mass[:,0]*4+mass[:,1:].sum(1)
    prob=.94*mass[:,1:]/total[:,None]+.06/6
    return 1-np.where(second,prob[:,1]/2,prob[:,1]+prob[:,0]/2)


class GoalWorld(Grove):
    def play(self,mask,draw):
        dt=self.tick-START
        trial=self.session
        if self.goal=='tie':
            act=super().play(mask,draw)
            if dt<WINDOW:
                a=self.log[:,0]
                r=np.flatnonzero((a[:,2]>=0)&(a[:,3]>=0)&(trial.time<0))
                if len(r):
                    day=self.record[r,a[r,0]]
                    r=r[(day[:,4]==0)&~day[:,:4].any(1)]
                    if len(r):
                        site=a[r,0]
                        trial.time[r]=dt
                        trial.where[r]=site
                        trial.options[r]=a[r,1:3]
                        trial.natural[r]=a[r,3]
                        trial.margin[r]=comparison(self,r,self.record[r,site],a[r,1:3])
            return act
        r=np.flatnonzero(trial.time==dt)
        if len(r):
            assert mask[r].all()
            site=trial.where[r]
            options=trial.options[r]
            assert (self.record[r,site,:5]==0).all()
            advantage=trial.margin[r]*(1 if self.goal=='open' else -1)
            second=np.where(abs(advantage)>1e-12,advantage>0,trial.natural[r]==options[:,1])
            draw=draw.copy()
            draw[r,1]=quantile(self,r,site,options,second)
        act=super().play(mask,draw)
        if len(r):
            got=self.log[r,0]
            np.testing.assert_array_equal(got[:,0],site)
            np.testing.assert_array_equal(got[:,1:3],options)
            np.testing.assert_array_equal(got[:,3],options[np.arange(len(r)),second.astype(int)])
        return act


def run(job):
    s,a=job
    token=key(s,a)
    records={}
    for label in ARMS:
        p=GoalWorld.load(RAW/f'end226-{token}')
        n=len(p.ids)
        if label=='tie':
            session=SimpleNamespace(time=np.full(n,-1),where=np.full(n,-1),
                options=np.full((n,2),-1),natural=np.full(n,-1),margin=np.zeros(n))
        p.session=session
        p.goal=label
        z=np.empty((n,END,16),'f4')
        note=np.empty((n,END,5),'i1')
        flowers=[]
        seen=[]
        for t in range(END):
            z[:,t]=p.step()
            note[:,t]=p.latest
            if t%DAY==DAY-1:
                flowers.append(p.wild)
                seen.append(p.sight)
        assert p.alive.all() and (z[:,:,6]>0).all()
        if label=='tie':
            base=z
            base_note=note
        else:
            for i,t in enumerate(session.time):
                stop=t if t>=0 else END
                np.testing.assert_array_equal(base[i,:stop],z[i,:stop])
                np.testing.assert_array_equal(base_note[i,:stop],note[i,:stop])
        records.update({label+'_trace':z,label+'_note':note,label+'_bloom':np.stack(flowers,axis=1),
                        label+'_sight':np.stack(seen,axis=1)})
    np.savez_compressed(FORK/token,ids=p.ids,release=p.release,delay=p.delay,
                        **vars(session),**records)
    print(s,a,(session.time>=0).sum(),flush=True)


if __name__=='__main__':
    FORK.mkdir(parents=True,exist_ok=True)
    seeds=list(map(int,sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run,[(s,a) for s in seeds for a in CFG['arms']]))
