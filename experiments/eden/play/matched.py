"""Additional matched comparison: perturb half the symbols, give identical first samples."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from playroom import (world, Player, resume, SOURCES, SEEDS, SETS, BEFORE, AFTER,
                      np, segment, OUT, COMPLEX, restore)
from summarize_play import write, difference, windows

GROUPS=("numbered","inverse","frozen","gain","surprise")
NAMES=("next","first120","later120","restarter","after_gap","end120","all360",
       "after_first_disagreement","count_mismatch","repeat_opportunities","repeated_return")


def replace_half(rule,seed,source):
    # Flip exactly four old matches and four old opposites.
    n=len(rule)
    r=np.arange(n)[:,None]
    draw=np.random.default_rng([510,seed,source,7]).random(rule.shape)
    order=(rule+draw).argsort(1)
    updated=rule.copy()
    updated[r,order[:,[0,1,2,3,8,9,10,11]]]^=True
    assert (updated.sum(1)==8).all() and ((rule!=updated).sum(1)==8).all()
    return updated


def audit(log,env,fixed):
    perm,rule=env[:2]
    noise=env[3][BEFORE:]
    a,c,y=[log[:,:,j] for j in (0,1,3)]
    use=a==COMPLEX
    r=np.arange(len(log))
    slot=(perm==COMPLEX).argmax(1)
    seen=np.zeros_like(rule)
    n_seen=np.zeros_like(use)
    for i in range(AFTER):
        idx=r,c[:,i]
        repeated=seen[idx]
        target=rule[idx]
        if not fixed:
            target=np.where(repeated,noise[i,r,slot],target)
        assert ((target==y[:,i])|~use[:,i]).all()
        n_seen[:,i]=repeated&use[:,i]
        seen[idx]|=use[:,i]
    return n_seen


def endpoints(log,disconnect,repeat,rule):
    act=log[:,:,0]
    w=windows(act)
    target=act==COMPLEX
    t=np.arange(AFTER)
    later=((t>disconnect[:,None])&(t<=disconnect[:,None]+120))
    # Fraction of all opportunities with a return following at least one different activity.
    is_back=target[:,1:]&~target[:,:-1]&(target[:,:-1].cumsum(1)>0)
    mismatch=target&(log[:,:,3]!=rule[np.arange(len(log))[:,None],log[:,:,1]])
    return np.column_stack((w[:,[2,3,4,5,6,8]],target.mean(1),(target&later).sum(1)/120,
                            mismatch.sum(1)/np.maximum(1,target.sum(1)),repeat.mean(1),is_back.mean(1)))


def paired(seed,source):
    life=resume(seed,*SOURCES[source])
    env=world(seed,life.n,source)
    alternate=replace_half(env[1],seed,source)
    branch=(env[0],alternate,*env[2:])
    out={}
    for label in GROUPS:
        numbered=label in ("numbered","inverse","frozen")
        mode=dict(numbered="shared",inverse="reverse",frozen="shared").get(label,label)
        if label in ("numbered","gain"):
            player,perm,rule=restore(seed,source,label)
            np.testing.assert_array_equal(perm,env[0])
            np.testing.assert_array_equal(rule,env[1])
        else:
            player=Player(deepcopy(life),numbered,label=="frozen")
            log,_=segment(player,env,mode,"same",0,BEFORE)
            prefix="number" if numbered else "play"
            original="frozen" if label=="frozen" else mode
            with np.load(OUT/f"{prefix}-{source}-{seed}.npz") as z:
                np.testing.assert_array_equal(log,z[original])
        fixed,fp=segment(deepcopy(player),branch,mode,"same",BEFORE,BEFORE+AFTER)
        random,rp=segment(deepcopy(player),branch,mode,"matched",BEFORE,BEFORE+AFTER)
        fr=audit(fixed,branch,True)
        rr=audit(random,branch,False)
        diff=(fixed[:,:,3]!=random[:,:,3])
        disconnect=np.where(diff.any(1),diff.argmax(1),AFTER)
        past=np.arange(AFTER)<=disconnect[:,None]
        # Until the feedback diverges, actions, cues, key and prior forecast agree exactly.
        np.testing.assert_array_equal(fixed[past][:,[0,1,2,4]],random[past][:,[0,1,2,4]])
        idx=np.where(diff.any(1))[0],disconnect[diff.any(1)]
        assert fr[idx].all() and rr[idx].all()
        out[label]=np.stack([endpoints(fixed,disconnect,fr,env[1]),endpoints(random,disconnect,rr,env[1])],1)
        out[label+"_probe"]=np.stack([fp,rp],1)
        out[label+"_first"]=disconnect.astype(np.int16)
        # Keep shell choices for all and detailed records for the edited bench illustration.
        out[label+"_path"]=np.stack([fixed[:,:,0],random[:,:,0]],1)
    np.savez_compressed(OUT/f"matched-{source}-{seed}.npz",**out)
    print("paired",source,seed,flush=True)


def report():
    rows=[]
    batches=[]
    for source in (0,1):
        for label in GROUPS:
            d={}
            for s in SEEDS:
                with np.load(OUT/f"matched-{source}-{s}.npz") as z:
                    d[s]=z[label]
                batches.append(dict(source=source,mode=label,seed=s,**dict(zip(NAMES,100*(d[s][:,0]-d[s][:,1]).mean(0)))))
            for group,seeds in {**SETS,"all":SEEDS}.items():
                all_data=np.concatenate([d[s] for s in seeds])
                for k,x in zip(NAMES,all_data.transpose(2,1,0)):
                    rows.append(dict(cohort=group,source=source,mode=label,n=x.shape[1],metric=k,
                                     fixed=x[0].mean(),random=x[1].mean(),**difference(x[0]-x[1])))
    write("matched",rows)
    write("matched_batches",batches)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        for source in (0,1):
            list(pool.map(paired,SEEDS,[source]*len(SEEDS)))
    report()
