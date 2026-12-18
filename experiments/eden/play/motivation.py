"""One change at minute 60: add attraction to an already recorded signal. Extend to minute 120."""
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from playroom import world, BEFORE, AFTER, OUT, SETS, SEEDS, np, segment, restore
from matched import replace_half
from summarize_play import write, difference, windows

ARMS={"none":(0,0),"error10":(0,10),"gain10":(10,0),"gain40":(40,0)}
AFTER_LONG=720


def run(seed):
    base,perm,old=restore(seed,0,"numbered")
    env=world(seed,base.n,0,after=AFTER_LONG)
    np.testing.assert_array_equal(env[0],perm)
    np.testing.assert_array_equal(env[1],old)
    alternate=replace_half(old,seed,0)
    altered=(perm,alternate,*env[2:])
    result={}
    with np.load(OUT/f"matched-0-{seed}.npz") as m, np.load(OUT/f"number-0-{seed}.npz") as z:
        for label,weights in ARMS.items():
            out=[]
            for j,(table,fork) in enumerate(((altered,"same"),(altered,"matched"),(env,"same"))):
                player=deepcopy(base)
                player.add_gain,player.add_error=weights
                log,probe=segment(player,table,"shared",fork,BEFORE,BEFORE+AFTER_LONG)
                act=log[:,:,0]
                hits=act==1
                if label=="none":
                    expect=m["numbered_path"][:,j] if j<2 else z["shared_same"][:,:,0]
                    np.testing.assert_array_equal(act[:,:AFTER],expect)
                # First 120 responses aligned to first touch and six wall-clock bins.
                measure=[windows(act[:,:AFTER])[:,3]]
                for step,w in enumerate(np.split(hits,6,axis=1)):
                    measure.extend((w.mean(1),probe[:,step,1,0],probe[:,step,1,1]))
                out.append(np.stack(measure,1))
            result[label]=np.stack(out,1)
    np.savez_compressed(OUT/f"added-{seed}.npz",**result)
    print(seed,flush=True)


def report():
    rows=[]
    for group,seeds in {**SETS,"all":SEEDS}.items():
        for mode in ARMS:
            a=[]
            for s in seeds:
                with np.load(OUT/f"added-{s}.npz") as z:
                    a.append(z[mode])
            x=np.concatenate(a)
            for step in range(7):
                i=0 if not step else step*3-2
                f,u,o=x[:,:,i].T
                rows.append(dict(cohort=group,mode=mode,n=len(f),end=step*120,fixed=f.mean(),random=u.mean(),
                                 original=o.mean(),accuracy=x[:,0,i+1].mean() if step else "",
                                 brier=x[:,0,i+2].mean() if step else "",**difference(f-u)))
    write("added",rows)


if __name__=="__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,SEEDS))
    report()
