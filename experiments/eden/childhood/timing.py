"""Test the first hour washout, and separate the learned valuation from sensory prediction."""
from grow import (np,h,N,OUT,SEEDS,SETS,ARMS,enter,rng,deepcopy,ProcessPoolExecutor)
from free_play import (resume_adult,three,copies,TOY_SEED,CLONE_SEED,replace_half)
from i_stats import activity, FIELDS, ci, write

def demonstrate(p,rule,perm):
    # Identical passive demonstrations. No choice or food training before the test.
    r=p.r
    slot=(perm==1).argmax(1)
    p.freeze=True
    for i in range(64):
        cue=np.full(p.n,i%16)
        p.life.base.hist[:,2:]=p.history[r[:,None],np.arange(3),cue[:,None]]
        hidden,q,_=p.prior()
        pred=.9*p.fast[r,slot,cue]+.1*q[r,slot]
        p.observe("shared",slot,p.life.room.alive,cue,rule[r,cue],hidden,pred)
    p.freeze=False
    copies(p,perm)


def run(seed):
    first=h.world(seed,N,TOY_SEED)
    second=h.world(seed,N,CLONE_SEED)
    third=h.world(seed,N,103)
    alt=replace_half(first[1],seed,CLONE_SEED)
    out={}
    with np.load(OUT/f"child-{seed}.npz") as z:
        for i,k in enumerate(ARMS):
            p=enter(seed,k,z)
            # Swap only the nine output weights, using a never-observed counterpart.
            v=deepcopy(p)
            v.v[:]=z[ARMS[i^1]+"_v"]
            a,_=h.segment(v,first,"shared","same",0,240)
            out[k+"_swapped"]=activity(a[:,:,0])
            # Could an immediate preference have been lost in an hour of zero returns?
            demonstrate(p,first[1],first[0])
            actions,tests=three(p,second,first[1],alt,length=240)
            out[k+"_immediate"]=activity(actions)
            out[k+"_accuracy"]=tests[:,-1,1,0]
            # After the first hour, place her in a different room with no object traces.
            prior=resume_adult(seed,k)
            blank=enter(seed,k,z)
            blank.life.base.m[:]=prior.life.base.m
            blank.life.base.u[:]=prior.life.base.u
            blank.v[:]=prior.v
            blank.life.at[:]=prior.life.at
            blank.life.rest.count[:]=prior.life.rest.count
            x,_=h.segment(blank,third,"shared","same",0,240)
            out[k+"_later"]=activity(x[:,:,0])
    np.savez_compressed(OUT/f"timing-{seed}.npz",**out)
    print("timing",seed,flush=True)


def report():
    rows=[]
    for group,seeds in {**SETS,"all":SEEDS}.items():
        parts=[]
        for seed in seeds:
            with np.load(OUT/f"timing-{seed}.npz") as d:
                parts.append(dict(d))
        data={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}
        for test in ("immediate","swapped","later"):
            for i in (0,2):
                name=ARMS[i]
                a,b=[data[k+"_"+test] for k in ARMS[i:i+2]]
                for metric in ("vs_random","vs_old","play"):
                    j=FIELDS.index(metric)
                    rows.append(dict(cohort=group,n=len(a),test=test,arm=name,metric=metric,
                                   active=a[:,j].mean(),replay=b[:,j].mean(),**ci(a[:,j]-b[:,j])))
    write("timing",rows)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run,SEEDS))
    report()
