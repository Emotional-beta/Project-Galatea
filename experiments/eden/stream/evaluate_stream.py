"""Prequential scores on sensor-only copies, and separate one-life survival trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from island import *

CASES={
    "change":("change",{}),
    "memory":("change",{"alarm":False}),
    "now":("change",{"limit":2}),
    "stable":("stable",{}),
    "null":("null",{}),
    "long":("long",{}),
    "extended":("long",{"limit":32}),
    "xor":("xor",{}),
    "products":("xor",{"pairs":True}),
    "jitter":("jitter",{}),
}


def score(w,z):
    n=len(w.at)
    idx=np.arange(n)
    # Rows are indexed by the second the outcome is revealed.
    truth=w.senses[2:,:,6:]>0
    p=z["p"][:-2]
    acc=(p>.5)==truth
    correct=np.where(p==.5,.5,acc)
    def average(v,start,span):
        return v[start+np.arange(span)[:,None]-2,idx].mean(0)
    delay=np.arange(64)[:,None]
    window=w.at+delay
    alarm=z["alarm"][window,idx,0]
    first=np.where(alarm.any(0),alarm.argmax(0),-1)
    out=dict(last=correct[-256:].mean(0),brier=((p[-256:]-truth[-256:])**2).mean(0),
             first64=correct[:64].mean(0),before=average(correct,w.at-64,64),
             recovery=average(correct,w.at,64),later=average(correct,w.at+64,64),
             trigger=first,alarms=z["alarm"].sum(0),
             curve=correct[w.at+np.arange(-32,161)[:,None]-2,idx,0].mean(1),
             onset=correct[:192,:,0].mean(1))
    for j in (0,1):
        # Match cues, direction and physical lag at the final forecast with observed outcome.
        col=2 if j else 1
        pick=z["src"][-3,:,j]
        match=pick==w.source[:,col]
        lag=z["lag"][-3,:,j]==w.delay[:,col]
        sign=z["sign"][-3,:,j]==w.sign[:,col]
        out["identified"+str(j)]=match&lag&sign
    return out


def simulate(seed):
    b=Start(seed)
    result={}
    for key,(kind,opts) in CASES.items():
        w=scene(b,kind)
        z=observe(w.senses,**opts)
        m=score(w,z)
        # Match the old source in every world without an actual change.
        if kind!="change":
            m["identified0"]=(z["src"][-3,:,0]==w.source[:,0])&(z["lag"][-3,:,0]==w.delay[:,0])&(z["sign"][-3,:,0]==w.sign[:,0])
        if kind=="null":
            m["identified0"]=np.zeros(b.n,bool)
        if kind=="xor":
            valid=np.zeros(b.n,bool)
            if key=="products":
                a,c=np.triu_indices(8,1)
                pair=z["src"][-3,:,0]-8
                right=(a[pair]==w.source[:,:2].min(1))&(c[pair]==w.source[:,:2].max(1))
                valid=(pair>=0)&right&(z["lag"][-3,:,0]==w.delay[:,0])&(z["sign"][-3,:,0]==w.sign[:,0])
            m["identified0"]=valid
        result.update({key+"_"+k:v for k,v in m.items()})
        policies=("E","detect","alone","ahead") if key=="change" else (key,)
        for v in policies:
            stats=life(b,w,v,z["p"])
            result.update({v+"_"+k:val for k,val in stats.items()})
    np.savez_compressed(OUT/f"island-{seed}.npz",**result)
    print(seed,b.n,round(result["detect_live"].mean(),3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=5)
    parser.add_argument("--seeds",type=int,nargs="+",default=ORIGINAL+REPEAT)
    args=parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        list(pool.map(simulate,args.seeds))
