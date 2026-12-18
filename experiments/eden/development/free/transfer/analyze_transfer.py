"""The island is the paired unit. Two recipient bodies are repeated measurements."""
import csv
import numpy as np
from live_transfer import HERE, ARMS, MODES, SEEDS, NEW, ADULT


def save(name,rows):
    with (HERE/name).open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def collect(seeds):
    paired, natural = [], []
    for seed in seeds:
        with np.load(HERE/f"transfer-{seed}.npz") as f:
            both = f["both"]
            p = dict(seed=np.full(both.sum(),seed))
            a = dict(seed=np.full(len(both),seed))
            for k in f.files:
                if k.startswith(tuple(b+"_"+s+"_" for b in ARMS for s in ARMS)):
                    b,s,_ = k.split("_",2)
                    if b==s:
                        a[k] = f[k]
                        p[k] = a[k][both]
                    else:
                        p[k] = f[k]
                else:
                    a[k] = f[k]
                    p[k] = a[k][both]
            paired.append(p)
            natural.append(a)
    return [{k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
            for rows in (paired,natural)]


def summarize(stage,d,paired):
    for b in ARMS:
        mask = d[b+"_adult"]
        for s in ARMS if paired else (b,):
            for mode in MODES:
                def v(k):
                    return d[f"{b}_{s}_{mode}_{k}"][mask]
                yield dict(stage=stage,population="paired" if paired else "all",body=b,
                           weights=s,mode=mode,n=len(mask),entered=d["entered"].sum(),
                           adult=mask.sum(),events_mean=d[b+"_events"][mask].mean(),
                           rises_mean=d[b+"_rises"][mask].mean(),
                           early_alt=(v("early_alt")>0).sum(),
                           before_alt_eaten=(v("before_alt_eaten")>0).sum(),
                           probe=(v("probe")>0).sum(),no_probe=(v("probe")==0).sum(),
                           next_pick=(v("next")>0).sum(),next_alt=v("next_alt").sum(),
                           after_pick=(v("after")>0).sum(),after_alt=v("after_alt").sum(),
                           no_after=(v("after")==0).sum(),
                           extra_swallow=(v("intervening")>0).sum(),
                           alive=v("alive").sum())


def analyze(stage,d,seeds):
    # Axes: body, weight source, world, island.
    def stack(key):
        return np.array([[[d[f"{b}_{s}_{m}_{key}"] for m in MODES] for s in ARMS] for b in ARMS],float)
    def contrast(name,x,y,mask=None):
        if mask is None:
            mask = np.ones(len(x),bool)
        diff = (x-y)*100
        m = diff[mask].mean()
        leave = np.array([diff[mask & (d["seed"]!=s)].mean() for s in seeds])
        half = 2.364624*np.sqrt(7/8*np.sum((leave-leave.mean())**2))
        return dict(stage=stage,endpoint=name,pairs=mask.sum(),
                    cluster=100*x[mask].mean(),scatter=100*y[mask].mean(),
                    pp=m,low=m-half,high=m+half,
                    **{f"batch_{i+1}":diff[mask & (d["seed"]==s)].mean() for i,s in enumerate(seeds)})
    def change(x):
        return x[:,:,1]-x[:,:,0]
    alt = change(stack("after_alt"))
    no = change(1-(stack("after")>0))
    all_choose = (stack("after")[:,:,:2]>0).all(axis=(0,1,2))
    same = (stack("probe")[:,0,0]==stack("probe")[:,1,0])
    clean = same & (stack("probe")[:,0,0]>0) & (stack("early_alt")[:,:,0]==0).all(axis=1)
    complete = (d["cluster_opportunities"]>=24) & (d["scatter_opportunities"]>=24)
    yield contrast("after_weights", *alt.mean(0))
    yield contrast("after_no_pick_weights", *no.mean(0))
    yield contrast("after_original", alt[0,0],alt[1,1])
    yield contrast("after_weights_full24", *alt.mean(0),mask=complete)
    yield contrast("after_weights_all_choose", *alt.mean(0),mask=all_choose)
    yield contrast("after_weights_no_early_same_time", *alt.mean(0),mask=clean.all(0))
    yield contrast("next_weights", *change(stack("next_alt")).mean(0))
    for j,b in enumerate(ARMS):
        yield contrast("after_weights_body_"+b,*alt[j])
    for i,m in enumerate(MODES):
        alive = stack("alive")[:,:,i]
        yield contrast("alive_weights_"+m,*alive.mean(0))
        yield contrast("alive_original_"+m,alive[0,0],alive[1,1])


if __name__=="__main__":
    totals, effects = [],[]
    for label,seeds in (("previous",SEEDS),("new",NEW)):
        p,a = collect(seeds)
        totals.extend(summarize(label,p,True))
        totals.extend(summarize(label,a,False))
        effects.extend(analyze(label,p,seeds))
    save("totals.csv",totals)
    save("effects.csv",effects)
