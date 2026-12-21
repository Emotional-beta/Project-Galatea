"""004-H. Read the old fading record and the visible changes, without updating a learner."""
from glimpse_base import (np,eq,OUT,JOBS,BLOCKS,STUDY,SPAN,CYCLE,CYCLES,QUERY,Q,RHYTHMS,
                          previous,folder,token,readnp,read,save,csvout,roster)
from glimpse_replay import path
from glimpse_score import describe,identity,sample,avg,GROUPS

AMPLITUDES = .15*(.85**(QUERY-1-RHYTHMS)).sum(1)
MID = AMPLITUDES.mean()
REPEAT = Q**2+(1-Q)**2
RENEW = (Q**5+(1-Q)**5)/(Q**4+(1-Q)**4)
assert AMPLITUDES[0]>MID>AMPLITUDES[1]
assert REPEAT==.625 and abs(RENEW-61/82)<1e-12
TRACE = ("sign","amplitude_a","amplitude_b","rate_a","rate_b","balanced","corrected",
         "residual","abs_residual","abs_est_change")
LEARN = ("fraction_a","fraction_b","pre_changed","pre_same","rule_correct")
ERROR = ("actual","estimate","live_loss","physics_loss","one_loss","four_loss","last_loss",
         "feedback_loss","pool_loss","physics_pool_gain","physics_one_gain","physics_four_gain",
         "physics_live_gain","feedback_gain","feedback_live_gain","feedback_correct")


def rebuild(prior,observed):
    n,span = observed.shape
    assert span%CYCLE==0
    state = prior.copy()
    start,query = (np.empty((n,span//CYCLE)) for _ in range(2))
    for j,x in enumerate(observed.T):
        r,slot = divmod(j,CYCLE)
        if slot==0:
            start[:,r] = state
        if slot==QUERY:
            query[:,r] = state
        state = .85*state+.15*x
    return start,query,state


def trace_batch(job):
    name = token(*job)
    c = "linked"
    result = []
    for b in range(BLOCKS):
        dest,past = folder(c,b),previous(c,b)
        with np.load(past/"net"/name) as old,np.load(dest/"light"/name) as light:
            dark = np.flatnonzero(light["dark"])
            prior = old["trace"][dark,12]
            vis = (light["awake"]&~light["dim"])[dark]
            signals = np.where(vis,2.*light["truth"][dark]-1.,0.)
        start,query,end = rebuild(prior,signals)
        with np.load(dest/"net"/name) as actual:
            eq(end,actual["trace"][dark,12])
            eq(end,-actual["trace"][dark,13])
        result.append((start.ravel(),query.ravel()))
    return tuple(np.concatenate(a) for a in zip(*result))


def decoded(d,start,query):
    take = d["same"]
    x = 2.*d["four"][take,0]-1.
    r = d["rhythm"][take]
    residual = (.85**QUERY)*start[take]
    current = query[take]
    corrected = current-residual
    np.testing.assert_allclose(corrected,x*AMPLITUDES[r],rtol=0,atol=8e-16)
    eq((abs(corrected)<MID).astype(int),r)
    return dict(id=d["id"][take],tick=d["tick"][take],block=d["block"][take],rhythm=r,
                x=x,start=start[take],query=current,residual=residual,clean=corrected,
                sign=np.sign(current)==x,correct=(abs(current)<MID)==r,
                recovered=(abs(corrected)<MID)==r,
                abs_est_change=abs(d["prob"][take]-d["alt_prob"][take]))


def trace_person(d,i):
    use = (d["id"]==i) & (d["block"]>=2)
    a,b = use & (d["rhythm"]==0),use & (d["rhythm"]==1)
    na,nb = int(a.sum()),int(b.sum())
    both = na>0 and nb>0
    ra,rb = (avg(d["correct"][w]) for w in (a,b))
    return dict(n_a=na,n_b=nb,n_same=na+nb,n_sign=int(d["sign"][use].sum()),
                n_correct=int(d["correct"][use].sum()),sign=avg(d["sign"][use]),
                amplitude_a=avg(abs(d["query"][a])),amplitude_b=avg(abs(d["query"][b])),
                rate_a=ra if na else "",rate_b=rb if nb else "",
                balanced=(ra+rb)/2 if both else "",corrected=avg(d["recovered"][use]),
                residual=avg(d["residual"][use]),abs_residual=avg(abs(d["residual"][use])),
                abs_est_change=avg(d["abs_est_change"][use]))


def estimate_rule(d):
    """Use only an individual's first 48 days with all four presentations visible."""
    early = (d["block"]<2)&d["exact"]
    changed = (d["four"]!=d["four"][:,:1]).any(1)
    eq(d["same"],d["exact"]&~changed)
    aa,bb = (early&(d["rhythm"]==h) for h in (0,1))
    na,nb = int(aa.sum()),int(bb.sum())
    ca,cb = int(changed[aa].sum()),int(changed[bb].sum())
    more = np.sign(cb*na-ca*nb) if na and nb else 0
    return dict(a_n=na,b_n=nb,a_changes=ca,b_changes=cb,
                fraction_a=ca/na if na else "",fraction_b=cb/nb if nb else "",
                pre_changed=ca+cb,pre_same=na+nb-ca-cb,b_is_four=(1.+more)/2)


def reference(d,c,obs):
    fit = estimate_rule(d)
    q = fit["b_is_four"]
    # In the mixed branch there is no fixed mapping to be learned.
    if c!="mixed":
        b_is_four = 1 ^ int(d["flip"][0]) ^ int(c=="reverse")
        fit["rule_correct"] = q if b_is_four else 1.-q
        assert (fit["a_changes"] if b_is_four else fit["b_changes"])==0
    else:
        fit["rule_correct"] = ""
    da,db = float(obs["a"]),float(obs["b"])
    fit["feedback_correct"] = ("" if c=="mixed" else .5 if da==db else
                               float((db>da)==b_is_four))
    use = (d["block"]>=2)&d["same"]
    rhythm = d["rhythm"][use]
    first = d["four"][use,0]
    hit = (first==d["truth"][use]).astype(float)
    p = np.where(first==1,d["prob"][use],1.-d["prob"][use])
    physics = REPEAT+(RENEW-REPEAT)*np.where(rhythm==1,q,1.-q)
    feedback = np.where(rhythm==1,db,da)
    models = dict(live=p,physics=physics,one=REPEAT,four=RENEW,last=1.,
                  feedback=feedback,pool=float(obs["pool"]))
    scores = {key:avg((estimate-hit)**2) for key,estimate in models.items()}
    losses = {key+"_loss":v if len(hit) else "" for key,v in scores.items()}
    gains = {"physics_"+key+"_gain":scores[key]-scores["physics"]
             for key in ("pool","one","four","live")}
    gains.update(feedback_gain=scores["pool"]-scores["feedback"],
                 feedback_live_gain=scores["live"]-scores["feedback"])
    return dict(fit,n_late=len(hit),actual=avg(hit) if len(hit) else "",
                estimate=avg(p) if len(hit) else "",**losses,**gains)


def summarize_reference(rows):
    out = []
    for g in GROUPS:
        for c in STUDY:
            pop = [r for r in sample(rows,g) if r["condition"]==c]
            for k in LEARN+ERROR:
                kept = [r for r in pop if r[k]!=""]
                if not kept:
                    continue
                out += describe(kept,(k,),dict(group=g,condition=c,
                                early=sum(r["a_n"]+r["b_n"] for r in kept),
                                late=sum(r["n_late"] for r in kept)),404612)
    return out


def readings():
    people = [r for r in roster() if r["dark"]]
    observers = {(identity(r),r["condition"]):r for r in read(OUT/"observer.csv")}
    previous_scores = {(identity(r),r["condition"]):r for r in read(OUT/"events_people.csv")
                       if r["stage"]=="late"}
    trace,reference_rows,files = [],[],[]
    for job in JOBS:
        persons = [r for r in people if (r["seed"],r["arm"])==job]
        assert len(persons)==64
        for c in STUDY:
            d = readnp(path(c,job))
            if c=="linked":
                stream = decoded(d,*trace_batch(job))
                dest = OUT/"trace"/token(*job)
                save(dest,**stream)
                files.append(dest)
                trace += [dict(r,**trace_person(stream,r["id"])) for r in persons]
            for r in persons:
                ix = identity(r),c
                mask = d["id"]==r["id"]
                one = {k:v[mask] for k,v in d.items()}
                fit = reference(one,c,observers[ix])
                old = previous_scores[ix]
                assert int(old["same"])==fit["n_late"]
                for k,j in (("network_loss","live_loss"),("probe_gain","feedback_gain")):
                    if old[k]=="":
                        assert fit[j]==""
                    else:
                        assert abs(fit[j]-float(old[k]))<1e-14
                reference_rows.append(dict(r,condition=c,**fit))
    assert len(trace)==576 and len(reference_rows)==len(STUDY)*576
    trace_summary = []
    for g in GROUPS:
        pop = [r for r in sample(trace,g) if r["balanced"]!=""]
        meta = dict(group=g,total=sum(r["n_same"] for r in pop),
                    correct=sum(r["n_correct"] for r in pop),signs=sum(r["n_sign"] for r in pop),
                    expected_a=AMPLITUDES[0],expected_b=AMPLITUDES[1],threshold=MID)
        trace_summary += describe(pop,TRACE,meta,404610)
    for name,rows in (("trace_people",trace),("trace_summary",trace_summary),
                      ("reference_people",reference_rows),("reference",summarize_reference(reference_rows))):
        target = OUT/(name+".csv")
        csvout(target,rows)
        files.append(target)
    return files
