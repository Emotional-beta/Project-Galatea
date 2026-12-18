"""Can mixed experience teach useful query choices without a hard-coded preference for agreement?"""
import csv
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import effort as e
from rotation import agreement, PERIOD, DEMOS

WIDTH=12
MODES=("direct","mixed")
GROUPS=("fixed","fixed_replay","changing","changing_replay")
TESTS=("direct","inverse","weak","random")
WINDOWS=((0,1),(1,30),(30,120),(120,600))


def sensors(seed,n):
    gen=e.stream(seed,71)
    return gen.normal(0,2.5,(n,1,WIDTH)),gen.normal(0,1,(n,1,WIDTH))


def features(x,filters):
    a,b=filters
    return np.tanh(a*x[:,:,None]+b)/np.sqrt(WIDTH)


def choose(w,known,f,temp,draw):
    r=np.arange(len(w))
    z=w[r,known]
    q=z[:,:3].copy()
    q[:,:2]+=np.einsum('nji,ni->nj',f,z[:,3:])
    p=np.exp((q-q.max(1,keepdims=True))/temp[:,None])
    slot=(p[:,:2].cumsum(1)<draw[:,None]*p.sum(1,keepdims=True)).sum(1)
    return slot,q[r,slot]


def update(w,known,f,slot,q,rate,reward):
    r=np.arange(len(slot))
    delta=rate*(reward-q)
    w[r,known,slot]+=delta
    a=r[slot!=2]
    w[a,known[a],3:]+=delta[a,None]*f[a,slot[a]]


def train(seed,n,changing,mixed,replay=None,steps=e.STEPS):
    rate,temp,key=e.people(seed,n)
    filters=sensors(seed,n)
    stim,table,wiring,demos,signs=(e.stream(seed,k) for k in (81,82,83,84,85))
    actions=e.stream(seed,86 if replay is None else 87)
    r=np.arange(n)
    w=np.zeros((n,2,3+WIDTH))
    memo=np.full((n,e.SYMBOLS),-1,int)
    meals=np.empty((steps,n),np.uint8)
    for t in range(steps):
        if not t or (changing and t%120==0):
            lookup=table.integers(2,size=memo.shape)
            memo.fill(-1)
        if t%PERIOD==0:
            key=wiring.integers(2,size=n)
            invert=(signs.random(n)<.5)&mixed
            # Count direct matches in 24 paired observations of light and answer.
            true=demos.integers(2,size=(DEMOS,n))
            lure=demos.integers(2,size=(DEMOS,n))
            hits=np.zeros((n,2),int)
            hits[r,key]=((true^invert)==true).sum(0)
            hits[r,1-key]=(lure==true).sum(0)
        cue=stim.integers(e.SYMBOLS,size=n)
        answer=lookup[r,cue]
        seen=memo[r,cue]
        known=(seen>=0).astype(int)
        noise,guess=stim.integers(2,size=(2,n))
        x=agreement(hits,DEMOS+t%PERIOD)
        f=features(x,filters)
        a,q=choose(w,known,f,temp,actions.random(n))
        lights=np.where(np.arange(2)==key[:,None],(answer^invert)[:,None],noise[:,None])
        idx=r,a%2
        # Ability to decode a light pointing away is the same in both childhoods.
        read=lights[idx]^(x[idx]<0)
        prediction=np.where(known,seen,np.where(a==2,guess,read))
        meals[t]=np.where(prediction==answer,6+6*(a!=2),54) if replay is None else replay[t]
        update(w,known,f,a,q,rate,(54.-meals[t])/48)
        memo[r,cue]=answer
        hits+=lights==answer[:,None]
    return w,key,meals


def adult(seed,w,last):
    # No additional calibration, feedback or outcome after opening demonstrations.
    n=len(last)
    filterbank=sensors(seed,n)
    gen=e.stream(seed,90)
    rate,temp,_=e.people(seed,n)
    key=1-last
    r=np.arange(n)
    states=(np.zeros(n,int),np.ones(n,int))
    truth,lure=gen.integers(2,size=(2,DEMOS,n))
    same_rate=gen.random((DEMOS,n))
    results=[]
    for typ in TESTS:
        state=np.repeat(w[None,...],2,axis=0)
        a=truth^(same_rate>={"direct":1.,"inverse":0.,"weak":.75,"random":.5}[typ])
        hits=np.zeros((n,2),int)
        hits[r,key]=(a==truth).sum(0)
        hits[r,1-key]=(lure==truth).sum(0)
        f=features(agreement(hits,DEMOS),filterbank)
        actions=e.stream(seed,91)
        windows=[]
        for start,end in WINDOWS:
            tab=np.zeros((2,3))
            for t in range(start,end):
                u=actions.random(n)
                for known in (0,1):
                    choice,estimate=choose(state[known],states[known],f,temp,u)
                    tab[known]+=np.array([(choice==key).sum(),(choice==1-key).sum(),(choice==2).sum()])
                    update(state[known],states[known],f,choice,estimate,rate,0.)
            windows.append(tab/(n*(end-start)))
        windows[1]=(windows[0]+windows[1]*29)/30
        results.append(windows)
    return np.asarray(results)


def run(seed):
    data=[]
    keep={}
    for mode in MODES:
        groups=[]
        for changing in (False,True):
            meals=None
            for replay in (False,True):
                w,key,t=train(seed,e.N,changing,mode=="mixed",meals)
                if replay:
                    np.testing.assert_array_equal(meals,t)
                meals=t
                keep[mode+"_"+GROUPS[len(groups)]]=w
                groups.append(adult(seed,w,key))
        data.append(groups)
    keep["last"]=key
    keep["data"]=np.asarray(data)
    np.savez_compressed(e.OUT/f"flex-{seed}.npz",**keep)
    print("flex",seed,flush=True)
    return np.asarray(data)


def balance(seed):
    with np.load(e.OUT/f"flex-{seed}.npz") as z:
        original=np.asarray([[adult(seed,z[m+"_"+g],1-z["last"]) for g in GROUPS] for m in MODES])
        return .5*(original+z["data"])


def report(data,filename="flex.csv"):
    rows=[]
    for i,mode in enumerate(MODES):
        for j,signal in enumerate(TESTS):
            for t,(_,end) in enumerate(WINDOWS):
                x=data[:,i,:,j,t]
                gap=x[:,:,0,0]-x[:,:,0,1]-x[:,:,1,0]+x[:,:,1,1]
                for name,col in (("fixed_net",0),("changing_net",2)):
                    vals=(gap[:,col]-gap[:,col+1])*100
                    rows.append([mode,signal,end,name,"selective",*e.interval(vals)])
                for g,name in enumerate(GROUPS):
                    for state,known in enumerate(("unknown","known")):
                        for c,pick in enumerate(("signal","noise","skip")):
                            rows.append([mode,signal,end,name,pick+"_"+known,*e.interval(x[:,g,state,c]*100)])
    with (e.OUT/filename).open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("mode","signal","end","group","metric","mean","lo","hi","first8","new8"))
        writer.writerows(rows)


if __name__=="__main__":
    import sys
    with ProcessPoolExecutor(5) as pool:
        if "--balance-only" not in sys.argv:
            report(np.stack(list(pool.map(run,e.SEEDS))))
        report(np.stack(list(pool.map(balance,e.SEEDS))),"balanced.csv")
