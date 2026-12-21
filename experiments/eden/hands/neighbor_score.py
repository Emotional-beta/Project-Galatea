"""004-D. Score only predictions fixed by day 805. One vote per growing history."""
from collections import defaultdict
from neighbors import (OUT, CODE, LOCK, FROZEN, FINAL, JOBS, LAYOUTS, CUT, DAY, read,
                       run_jobs, csvout, target, token, check_snapshot, snapshot)
from neighbor_eye import (TASKS, AGES, BLEND, cues, np, digest, readnp, eq, save,
                          following, roster)
from neighbor_stats import MODELS, summarize

TRAIN_MIN = dict(fruit=3,move=12)
TEST_MIN = dict(fruit=1,move=3)
ALL = ("old",)+LAYOUTS
EVENT = np.dtype([("id","i2"),("slot","i1"),("peer","i2"),("tick","i4"),
                  ("mark","i1"),("scene","i1"),("start","i1"),("finish","i1"),
                  ("y","i1"),("live","f4"),("p","f8",(len(AGES),len(MODELS)))])
SCORED = OUT/"scores.sha256"


def majority(y,task="fruit"):
    valid = (y >= 0).sum(1)
    ones = (y == 1).sum(1)
    if task == "fruit":
        return .5 + .5*np.sign(2*ones-valid)
    return np.divide(ones,valid,out=np.full(len(y),.5),where=valid > 0)


def record(v,task,fixed,pairs,marks,own):
    """Query without any target-side gaze, position, phase, availability or future labels."""
    label = v["fruit_test"] if task=="fruit" else v["move"]
    i,j = np.nonzero(label >= 0)
    a = np.empty(len(i),EVENT)
    s = v["scene"][i,j]
    m = v["mark"][i,j]
    assert (m >= 0).all() and v["both"][i,j].all()
    a["id"],a["slot"],a["peer"] = i,v["slot"][i,j],pairs[v["slot"][i,j],i]
    a["tick"],a["mark"],a["scene"] = CUT+j,m,s
    a["start"],a["finish"],a["y"] = v["actor"][i,j],v["actor"][i,j+1],label[i,j]
    a["live"] = v[task+"_live"][i,j]
    eq(m,marks[a["peer"]])
    for d in range(len(AGES)):
        raw = fixed[task][i,d,m,s].astype("f8")
        p = raw[:,BLEND]
        inverse = fixed[task+"_swap"][i,d,m,s].astype("f8")
        merged = fixed[task+"_merged"][i,d,s]
        other = marks[pairs[1-a["slot"],i]]
        eq(inverse,fixed[task][i,d,other,s,BLEND])
        cols = dict(zip(cues.MODELS,raw.T))
        cols.update(actual=p,swap=inverse,mean=.5*(p+inverse),merged=merged,own=own[i,d])
        a["p"][:,d] = np.column_stack([cols[meth] for meth in MODELS])
    assert np.all((a["p"] >= 0) & (a["p"] <= 1))
    eq(a["p"][:,0],.5)
    return a


def train_data(v,task):
    outcome = v[task]
    seen = [np.where(v["slot"]==k,outcome,-1) for k in (0,1)]
    counts = np.stack([(a>=0).sum(1) for a in seen],axis=1)
    ones = np.stack([(a==1).sum(1) for a in seen],axis=1)
    own = np.stack([majority(v["own_"+task][:,:days*DAY],task) for days in AGES],axis=1)
    return counts,ones,own


def question_counts(v,task):
    # Preserve all opportunities even in histories with no scored questions.
    seen = v["mark"] >= 0
    possible = v["eligible"] if task=="fruit" else seen & (v["actor"]//5 == 2)
    label = v["fruit_test"] if task=="fruit" else v["move"]
    return {k+str(slot):(mask & (v["slot"]==slot)).sum(1)
            for slot in (0,1) for k,mask in (
                ("visible",seen),("possible",possible),("tracked",possible & v["both"]),
                ("test",label>=0),("yes",label==1))}


def segments(events,n):
    edges = np.searchsorted(events["id"],np.arange(n+1))
    return [events[l:r] for l,r in zip(edges,edges[1:])]


def pair(events):
    return tuple(events[events["slot"]==k] for k in (0,1))


def outcome(trials,d=-1):
    return ((trials["p"][:,d]-trials["y"][:,None])**2).mean(0)


def estimate(pair_of_trials,variant,d=-1,keep=(True,True)):
    a,b = pair_of_trials
    by_peer = (a,b)
    if variant=="matched":
        keys = [z["start"]+25*z["scene"] for z in by_peer]
        shared = np.intersect1d(*keys)
        if not len(shared):
            return None
        scores,counts = [],[]
        for k,z in zip(keys,by_peer):
            scores.append(np.mean([outcome(z[k==q],d) for q in shared],axis=0))
            counts.append(int(np.isin(k,shared).sum()))
        return np.mean(scores,axis=0),np.array(counts)
    cap = 1 if variant=="first" else min(len(a),len(b)) if variant=="balanced" else None
    selected = [z[:cap] if use else z[:0] for use,z in zip(keep,by_peer)]
    counts = np.array(list(map(len,selected)))
    scores = [outcome(z,d) for z in selected if len(z)]
    return (np.mean(scores,axis=0),counts) if scores else None


def aggregate(meta,variant,layout,estimates):
    if any(e is None for e in estimates):
        return None
    err = np.mean([e[0] for e in estimates],axis=0)
    n0,n1 = np.sum([e[1] for e in estimates],axis=0)
    return dict(meta,variant=variant,layout=layout,n0=int(n0),n1=int(n1),
                **dict(zip(MODELS,err)))


def stats(meta,q,main,old,conflict):
    rows = []
    def add(variant,layout,keys,d=-1,keep=(True,True)):
        estimates = [estimate(q[k],variant,d,keep) for k in keys]
        row = aggregate(meta,variant,layout,estimates)
        if row is not None:
            rows.append(row)
    if old:
        add("main","old",["old"])
    if main:
        for k in LAYOUTS:
            add("main",k,[k])
        for var in ("main","first","balanced","matched"):
            add(var,"both",LAYOUTS)
        for d in range(len(AGES)-1):
            add("day"+str(AGES[d]),"both",LAYOUTS,d)
        if meta["task"]=="fruit" and any(conflict):
            add("unlike_self","both",LAYOUTS,keep=conflict)
        if old:
            add("common","both",LAYOUTS)
            add("common","old",["old"])
    return rows


def verified(name,stage,c):
    manifest = "learning.csv" if stage=="learn" else "archives.csv"
    row, = [r for r in read(OUT/manifest) if r["condition"]==c and r["file"]==name]
    f = target(c,stage)
    assert digest(f/"view"/name)==row["view_hash"]
    return readnp(f/"view"/name)


def score_job(job):
    seed,arm = job
    name = token(seed,arm)
    records,pairs,phase,marks = roster(seed)
    n = len(records)
    fixed = readnp(target("linked","learn")/"forecast"/name)
    assert int(fixed["tick"])==CUT
    eq(fixed["ages"],AGES)
    eq(fixed["models"],cues.MODELS)
    earlier = verified(name,"learn","linked")
    training = {k:train_data(earlier,k) for k in TASKS}
    tests,coverage,events = {},{},{}
    for layout in ALL:
        v = verified(name,"test","linked" if layout=="old" else layout)
        for task in TASKS:
            events[task+"_"+layout] = e = record(v,task,fixed,pairs,marks,training[task][2])
            tests[task,layout] = segments(e,n)
            coverage[task,layout] = question_counts(v,task)
    save(OUT/"questions"/name,models=MODELS,ages=AGES,**events)
    distribution,estimates = [],[]
    cnt,ones,own = training["fruit"]
    common_food = .5+.5*np.sign(2*ones-cnt)
    for i,r in enumerate(records):
        x,y = common_food[i]
        diet = "tie" if .5 in (x,y) else ("same" if x==y else "different")
        conflict = (common_food[i]!=own[i,-1]) & (common_food[i]!=.5) & (own[i,-1]!=.5)
        a,b = pairs[:,i]
        for task in TASKS:
            meta = dict(group=r["group"],seed=seed,id=i,cluster=r["cluster"],arm=arm,task=task,
                        collision=int(marks[a]==marks[b]),diet=diet)
            counts,positives,self_answer = training[task]
            q = {k:pair(tests[task,k][i]) for k in ALL}
            exposure = (counts[i]>=TRAIN_MIN[task]).all()
            enough = {k:all(len(z)>=TEST_MIN[task] for z in q[k]) for k in ALL}
            main = exposure and all(enough[k] for k in LAYOUTS)
            old = exposure and enough["old"]
            base = dict(meta,peer0=a,peer1=b,mark0=marks[a],mark1=marks[b],
                        own=self_answer[i,-1],food0=x,food1=y,train0=counts[i,0],
                        train1=counts[i,1],yes0=positives[i,0],yes1=positives[i,1],
                        trained=int(exposure),qualified=int(main),old_qualified=int(old))
            for layout in ALL:
                base[layout+"_enough"] = int(enough[layout])
                for field,values in coverage[task,layout].items():
                    base[layout+"_"+field] = values[i]
                for j in (0,1):
                    assert len(q[layout][j])==base[layout+"_test"+str(j)]
            distribution.append(base)
            estimates.extend(stats(meta,q,main,old,conflict))
    return distribution,estimates


def opportunity(rows):
    for task in TASKS:
        for group in ("initial","replication","pooled"):
            sample = [r for r in rows if r["task"]==task and (group=="pooled" or r["group"]==group)]
            eligible = [r for r in sample if r["qualified"]]
            common = dict(task=task,group=group,assigned=len(sample),qualified=len(eligible),
                          trained=sum(r["trained"] for r in sample),
                          old_qualified=sum(r["old_qualified"] for r in sample),
                          trained_but_short=sum(r["trained"]-r["qualified"] for r in sample),
                          unseen=sum(min(r["train0"],r["train1"])==0 for r in sample),
                          collision=sum(r["collision"] for r in sample))
            for layout in ALL:
                def total(k,base=sample):
                    return sum(r[layout+"_"+k+str(j)] for j in (0,1) for r in base)
                yield dict(common,layout=layout,enough=sum(r[layout+"_enough"] for r in sample),
                           **{k:total(k) for k in ("visible","possible","tracked","test","yes")},
                           on_main=total("test",eligible),yes_main=total("yes",eligible))


def score(workers=6):
    for f in (LOCK,CODE,FROZEN,FINAL):
        check_snapshot(f)
    if SCORED.exists():
        check_snapshot(SCORED)
        return
    job_rows = run_jobs(score_job,JOBS,workers)
    coverage = [r for a,b in job_rows for r in a]
    trials = [r for a,b in job_rows for r in b]
    assert len(coverage)==2304
    summary,contrasts,gates = summarize(trials)
    files = [FINAL] + [OUT/"questions"/token(*job) for job in JOBS]
    for label,rows in (("coverage",coverage),("opportunities",opportunity(coverage)),
                       ("people",trials),("summary",summary),("contrasts",contrasts),("gates",gates)):
        path = OUT/(label+".csv")
        csvout(path,rows)
        files.append(path)
    for row in gates:
        print(row)
    snapshot(SCORED,files)
    check_snapshot(SCORED)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    score()
