"""Descriptive checks on existing graded pairs. No replay, learning or new choices."""
from collections import defaultdict
from neighbor_score import OUT,SCORED,read,np,csvout,check_snapshot,LAYOUTS,TASKS


def intervals(sample,delta):
    """Neighborhood draws for changes between already saved readings."""
    _,ix,n = np.unique([r["cluster"] for r in sample],return_inverse=True,return_counts=True)
    sums = np.zeros((len(n),delta.shape[1]))
    np.add.at(sums,ix,delta)
    draw = np.random.default_rng(404202).integers(len(n),size=(5000,len(n)))
    estimates = sums[draw].sum(1)/n[draw].sum(1)[:,None]
    lo,hi = np.quantile(estimates,[.025,.975],axis=0)
    return zip(delta.mean(0),lo,hi)


def direction(r,kind):
    if kind=="train":
        return [int(r["yes"+k])/int(r["train"+k]) for k in "01"]
    return [np.mean([int(r[lay+"_yes"+k])/int(r[lay+"_test"+k]) for lay in LAYOUTS])
            for k in "01"]


def stability(sample):
    pre,post = (np.array([direction(r,key) for r in sample]) for key in ("train","test"))
    x,y = (a[:,1]-a[:,0] for a in (pre,post))
    good = (x!=0) & (y!=0)
    corr = np.corrcoef(x,y)[0,1] if x.std()>0 and y.std()>0 else ""
    return dict(n=len(sample),births=len({(r["seed"],r["id"]) for r in sample}),
                clusters=len({r["cluster"] for r in sample}),
                consistent_training=int(np.isin(pre,[0.,1.]).sum()),
                consistent_test=int(np.isin(post,[0.,1.]).sum()),
                consistent_both=int(((pre==post)&np.isin(pre,[0.,1.])).sum()),
                gap_before=np.abs(x).mean(),gap_after=np.abs(y).mean(),corr=corr,
                non_ties=int(good.sum()),same_direction=int((x*y>0).sum()))


def describe():
    check_snapshot(SCORED)
    coverage = [r for r in read(OUT/"coverage.csv") if r["qualified"]=="1"]
    saved = defaultdict(dict)
    for r in read(OUT/"people.csv"):
        if r["layout"]=="both" and r["variant"] in ("day0","day4","day12","main"):
            saved[r["task"],r["seed"],r["arm"],r["id"]][r["variant"]] = r
    assert len(coverage)==len(saved)
    stages,behavior,spread = [],[],[]
    for task in TASKS:
        for group in ("initial","replication","pooled"):
            use = [r for r in coverage if r["task"]==task and (r["group"]==group or group=="pooled")]
            if not use:
                continue
            behavior.append(dict(task=task,group=group,**stability(use)))
            paired,parts = [],[]
            for r in use:
                x = saved[task,r["seed"],r["arm"],r["id"]]
                a,b,c,d = [float(x[k]["actual"]) for k in ("day0","day4","day12","main")]
                paired.append([a-b,b-c,c-d,a-d])
                # Write p = m + h, exchanged = m - h. The gain vs m is
                # 2*h*(y-m) - h^2. The gain vs exchanged is 4*h*(y-m).
                alignment = (float(x["main"]["swap"])-d)/2
                gain = float(x["main"]["mean"])-d
                parts.append([alignment,alignment-gain,gain])
            align,squared,gain = np.mean(parts,axis=0)
            spread.append(dict(task=task,group=group,n=len(paired),alignment=align,
                               squared_half_gap=squared,rms_gap=2*np.sqrt(squared),gain=gain))
            changes = intervals(use,np.array(paired))
            for label,(diff,lo,hi) in zip(("0-4","4-12","12-24","0-24"),changes):
                stages.append(dict(task=task,group=group,period=label,n=len(paired),
                                   diff=diff,lo=lo,hi=hi))
    csvout(OUT/"stability.csv",behavior)
    csvout(OUT/"stages.csv",stages)
    csvout(OUT/"spread.csv",spread)


if __name__=="__main__":
    describe()
