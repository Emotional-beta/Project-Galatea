"""Do stable individual differences follow inherited predictions or the rest policy?"""
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from playroom import (world, Player, resume, SOURCES, SEEDS, SETS, BEFORE, AFTER, np, segment, OUT, restore)
from summarize_play import write, difference
from matched import replace_half


def swap_networks(player,partner):
    """Exchange a coherent G prediction network and its input memories, leaving the body intact."""
    m=player.life.base
    for key in ("z","u","m","hist"):
        x=getattr(m,key)
        x[:]=x[partner]
    player.v[:]=m.u


def transplant(seed,life,top):
    n=life.n
    t=np.flatnonzero(top)
    results=[]
    for rep in range(4):
        rng=np.random.default_rng([510,seed,31,rep])
        donor=rng.choice(np.flatnonzero(~top),len(t),replace=False)
        partner=np.arange(n)
        partner[t]=donor
        partner[donor]=t
        env=list(world(seed,n,32+rep))
        # Matched pairs encounter the very same toys, positions, and random draws.
        for x in env[:2]:
            x[donor]=x[t]
        for x in env[2:]:
            x[:,donor]=x[:,t]
        records=[]
        for switched in (False,True):
            p=Player(deepcopy(life),True)
            if switched:
                swap_networks(p,partner)
            log,_=segment(p,env,"shared","same",0,240)
            a=log[:,:,0]
            gap=(a==1).mean(1)-(a==2).mean(1)
            records.extend([gap[t],gap[donor]])
        results.append(np.stack(records,1))
    return np.mean(results,axis=0)


def twins(seed,mode):
    # Copy the familiar shell's local memories onto the second comparison shell.
    # The third shell stays simple. Competing slots have identical priors.
    player,perm,rule=restore(seed,0,mode)
    n=player.n
    r=player.r
    src=(perm==1).argmax(1)
    dst=(perm==2).argmax(1)
    for x in (player.fast,player.slow,player.visits,player.error,player.progress):
        x[r,dst]=x[r,src]
    if player.numbered:
        player.history[r,dst]=player.history[r,src]
    bank=player.life.base.hist
    bank[r,2+dst]=bank[r,2+src]
    _,_,cues,noise,draw,key=world(seed,n,41)
    # Shell 2 is implemented by replaying its fixed, known rule via the noise channel.
    noise[:,r,dst]=rule[r,cues[:,r,dst]]
    new=replace_half(rule,seed,41)
    records=[]
    for name,table,fork in (("known",rule,"same"),("relearn",new,"same"),("unstable",new,"matched")):
        env=(perm,table,cues,noise,draw,key)
        log,_=segment(deepcopy(player),env,"shared" if mode=="numbered" else mode,
                      fork,BEFORE,BEFORE+AFTER)
        a=log[:,:,0]
        cue=log[:,:,1]
        side=log[:,:,3]
        keep=a==2
        assert np.array_equal(side[keep],rule[r[:,None],cue][keep])
        if fork=="same":
            change=a==1
            assert np.array_equal(side[change],table[r[:,None],cue][change])
        rows=[]
        for x in np.split(a,3,axis=1):
            rows.append(np.stack([(x==1).mean(1),(x==2).mean(1)],1))
        records.append(np.stack(rows,1))
    return np.stack(records,1)


def run(seed):
    life=resume(seed,*SOURCES[0])
    with np.load(OUT/f"replica-{seed}.npz") as z:
        top=z["top"]
    changes=transplant(seed,life,top)
    z={mode:twins(seed,mode) for mode in ("numbered","gain")}
    np.savez_compressed(OUT/f"twins-{seed}.npz",top=top,changes=changes,**z)
    print(seed,flush=True)


def report():
    networks=[]
    benches=[]
    for group,seeds in {**SETS,"all":SEEDS}.items():
        data=[]
        for seed in seeds:
            with np.load(OUT/f"twins-{seed}.npz") as z:
                data.append(dict(z))
        d={k:np.concatenate([z[k] for z in data]) for k in data[0]}
        t,b,bt,tb=d["changes"].T
        # First column is the memory, second the original waiting history.
        for label,x in (("top_top",t),("other_other",b),("other_top",bt),("top_other",tb),
                        ("network_effect",.5*((t-bt)+(tb-b))),("wait_effect",.5*((t-tb)+(bt-b)))):
            networks.append(dict(cohort=group,case=label,n=len(x),**difference(x)))
        for mode in ("numbered","gain"):
            for which,mask in (("all",np.ones_like(d["top"])),("top",d["top"]),("others",~d["top"])):
                z=d[mode][mask]
                for end,window in ((120,z[:,:,0]),(240,z[:,:,1]),(360,z[:,:,2]),("full",z.mean(2))):
                    for i,name in enumerate(("known","relearn","unstable")):
                        target,reference=window[:,i].T
                        comp=difference(target-window[:,0,0])
                        benches.append(dict(cohort=group,mode=mode,group=which,case=name,n=len(z),end=end,
                            target=target.mean(),reference=reference.mean(),**difference(target-reference),
                            vs_known=comp["pp"],vs_lo=comp["lo"],vs_hi=comp["hi"]))
    write("network",networks)
    write("twins",benches)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,SEEDS))
    report()
