"""004-H. First average observations within an individual, then resample whole neighborhoods."""
from collections import defaultdict
from glimpse_base import (np, eq, roster, read, readnp, csvout, OUT, STUDY, JOBS,
                          BLOCKS, CYCLE, CYCLES, QUERY, BEGIN, SPAN)
from glimpse_panel import panel, SNAPSHOTS
from glimpse_replay import replay, path
from glimpse_window import GROUPS, STAGES, window
from canopy_score import bootstrap, utility
from visit_stats import denominator

PANEL = ("L","R","L_gain","R_gain","L_mixed","R_mixed","both")
USE = ("swap_gain","middle_gain")
COUNTS = ("cycles","exact","same","seen_after","repeat","renew","repeat_hit","renew_hit",
          "departure","correct","wrong","changed","reversed","better","worse","tied","alt_walk")
OUTCOMES = ("estimate","actual","swap","middle","network_loss","swap_loss","middle_loss",
            "chance_gain","swap_gain","middle_gain","probe_loss","pool_loss","probe_gain",
            "direction","walk","alt_direction","direction_gain","change_rate","abs_change",
            "swap_effect","no_actor_loss","present_only_loss")
BY_SOURCE = ("repeat_actual","renew_actual","actual_gap","repeat_est","renew_est","est_gap",
             "repeat_alt","renew_alt","alt_gap","repeat_effect","renew_effect","effect_gap")
HEALTH = ("cost","deficit","pressure","low","sleep","meals","rich","minimum")
GAINS = tuple(k for k in OUTCOMES if k.endswith("_gain"))
ABSOLUTE = tuple(k for k in OUTCOMES if k not in GAINS)


def identity(row):
    return (int(row["seed"]),row["arm"],int(row["id"]))


def sample(rows,group):
    return [r for r in rows if group=="pooled" or r["group"]==group]


def describe(rows,keys,labels,seed):
    """No missing values within the specified population. Report its own denominators."""
    base = dict(labels,**denominator(rows))
    if not rows:
        return [dict(base,metric=k,mean="",lo="",hi="") for k in keys]
    values = np.asarray([[r[k] for k in keys] for r in rows],float)
    assert np.isfinite(values).all()
    return [dict(base,metric=k,mean=m,lo=l,hi=h) for k,(m,l,h) in
            zip(keys,bootstrap(rows,values,seed=seed))]


def panel_values(history,lookups,b):
    def get(c,t):
        data = lookups[c,t]
        sign = 1-2*int(history["flip"])
        return sign*(data["b_score"]-data["a_score"])
    base = get("start",-1)
    L,R,M = (get("linked",b),-get("reverse",b),get("mixed",b))
    return dict(D0=base,L=L,R=R,M=M,L_gain=L-base,R_gain=R+base,L_mixed=L-M,R_mixed=R+M,
                both=.5*(L+R),bias=.5*(L-R))


def panel_report(people,records):
    by = defaultdict(dict)
    for r in records:
        by[identity(r)][r["condition"],r["block"]] = r
    assert len(records)==len(people)*len(SNAPSHOTS) and len(by)==len(people)
    rows = []
    for p in people:
        ix = by[identity(p)]
        assert set(ix)==set(SNAPSHOTS)
        n = ix["start",-1]["clips"]
        assert all(r["clips"]==n for r in ix.values())
        for b in range(BLOCKS):
            row = dict(p,block=b,clips=n,**panel_values(p,ix,b))
            for (c,q),r in ix.items():
                if q==b or c=="start":
                    for k in ("a_score","b_score"):
                        row[c+"_"+k] = r[k]
            rows.append(row)
    keys = [k for k in rows[0] if k not in people[0] and k not in ("block","clips")]
    results = []
    for g in GROUPS:
        for b in range(BLOCKS):
            pop = [r for r in sample(rows,g) if r["block"]==b]
            covered = [r for r in pop if r["clips"]]
            meta = dict(group=g,block=b,day=1109+(b+1)*24,clips=sum(r["clips"] for r in pop),
                        covered=len(covered),yards=denominator(covered)["clusters"],
                        correct_sign=sum(r["L"]>0 and r["R"]>0 for r in pop))
            results += describe(pop,keys,meta,404603)
    return rows,results


def avg(a):
    return float(np.mean(a)) if len(a) else 0.


def probe(data):
    """Estimate a different match frequency for each timing using only observed feedback."""
    mask = data["same"] & (data["block"]<2) & data["seen_after"]
    hit = data["truth"]==data["four"][:,0]
    total = int(mask.sum())
    pool = float(hit[mask].mean()) if total else .5
    p,n = [],[]
    for a in (0,1):
        rows = mask & (data["rhythm"]==a)
        n.append(int(rows.sum()))
        p.append((hit[rows].sum()+6.*pool)/(n[-1]+6))
    return dict(training=total,training_a=n[0],training_b=n[1],pool=pool,a=p[0],b=p[1])


def paired(scores,given,kind):
    """Conditional contrasts are defined only within histories with both samples."""
    left,right = ~given,given
    if not left.any() or not right.any():
        return {"repeat_"+kind:"","renew_"+kind:"",kind+"_gap":""}
    a,b = avg(scores[left]),avg(scores[right])
    return {"repeat_"+kind:a,"renew_"+kind:b,kind+"_gap":b-a}


def person(d,c,blocks,fit):
    part = np.isin(d["block"],blocks)
    use = part & d["same"]
    seen = d["four"][use,0]
    y = d["truth"][use]
    hit = (y==seen).astype(float)
    actual = d["renew"][use].astype(bool)
    rhythm = d["rhythm"][use]
    cue = (rhythm ^ d["flip"][use] ^ int(c=="reverse")).astype(bool)
    if c!="mixed":
        eq(cue,actual)
    values = {}
    for k in ("prob","alt_prob","blind","now"):
        values[k] = np.where(seen==1,d[k][use],1.-d[k][use])
    p,q = values["prob"],values["alt_prob"]
    assert np.isfinite(p+q).all()
    mid = (p+q)/2
    observer = np.array([fit["a"],fit["b"]])[rhythm]
    u = d["opts"][use,0]
    v = d["alt_choice"][use]
    assert np.isin(np.r_[u,v],[-1,0,1,2,3]).all()
    live,alternate = utility(np.column_stack((u,v)),y,d["fertile"][use]).T
    improvement = live-alternate
    walk,other = live!=0,alternate!=0
    changed = u!=v
    count = dict(cycles=int(part.sum()),exact=int((part & d["exact"]).sum()),same=int(use.sum()),
                 seen_after=int((use & d["seen_after"]).sum()),repeat=int((~actual).sum()),
                 renew=int(actual.sum()),repeat_hit=int(hit[~actual].sum()),renew_hit=int(hit[actual].sum()),
                 departure=int(walk.sum()),correct=int((live>0).sum()),wrong=int((live<0).sum()),
                 changed=int(changed.sum()),reversed=int((walk & other & changed).sum()),
                 better=int((improvement>0).sum()),worse=int((improvement<0).sum()),
                 tied=int(((improvement==0) & changed).sum()),alt_walk=int(other.sum()))
    assert tuple(count)==COUNTS
    assert count["changed"]==count["better"]+count["worse"]+count["tied"]
    assert count["departure"]==count["correct"]+count["wrong"]
    error = (p-hit)**2
    pool_error,probe_error = (fit["pool"]-hit)**2,(observer-hit)**2
    e = (p-q)*np.where(cue,1.,-1.)
    scores = dict(estimate=avg(p),actual=avg(hit),swap=avg(q),middle=avg(mid),
                  network_loss=avg(error),swap_loss=avg((q-hit)**2),middle_loss=avg((mid-hit)**2),
                  chance_gain=avg(.25-error),swap_gain=avg((q-hit)**2-error),
                  middle_gain=avg((mid-hit)**2-error),probe_loss=avg(probe_error),
                  pool_loss=avg(pool_error),probe_gain=avg(pool_error-probe_error),
                  direction=avg(live),walk=avg(walk),alt_direction=avg(alternate),
                  direction_gain=avg(improvement),change_rate=avg(changed),abs_change=avg(abs(p-q)),
                  swap_effect=avg(e),no_actor_loss=avg((values["blind"]-hit)**2),
                  present_only_loss=avg((values["now"]-hit)**2))
    assert tuple(scores)==OUTCOMES
    if not count["same"]:
        scores.update({k:"" for k in ABSOLUTE})
    paired_scores = {}
    for k,s in (("actual",hit),("est",p),("alt",q),("effect",p-q)):
        paired_scores.update(paired(s,actual,k))
    assert tuple(paired_scores)==BY_SOURCE
    # For mixed, timing and physical source are independent. Give each its own sample.
    for k,s in (("actual",hit),("est",p)):
        delta = paired(s,cue,k)
        paired_scores["cue_"+k+"_gap"] = delta[k+"_gap"]
    return dict(count,**scores,**paired_scores)


def people_events(people):
    values,observers = [],[]
    index = {identity(r):r for r in people}
    for job in JOBS:
        ids = sorted(k[2] for k in index if k[:2]==job)
        assert len(ids)==64
        for c in STUDY:
            d = readnp(path(c,job))
            for k,v in d.items():
                d[k] = v.reshape(BLOCKS,len(ids),CYCLES,*v.shape[1:])
            for j,i in enumerate(ids):
                single = {k:v[:,j].reshape(BLOCKS*CYCLES,*v.shape[3:]) for k,v in d.items()}
                r = index[*job,i]
                eq(single["id"],i)
                eq(single["tick"],np.arange(BEGIN+QUERY,BEGIN+BLOCKS*SPAN,CYCLE))
                eq(single["block"],np.repeat(np.arange(BLOCKS),CYCLES))
                eq(single["flip"],r["flip"])
                fit = probe(single)
                observers.append(dict(r,condition=c,**fit))
                for stage,blocks in STAGES.items():
                    values.append(dict(r,condition=c,stage=stage,**person(single,c,blocks,fit)))
    return values,observers


def events_report(values):
    counts,actual,action,timing = [],[],[],[]
    for g in GROUPS:
        by = sample(values,g)
        for c in STUDY:
            for stage in STAGES:
                pop = [r for r in by if r["condition"]==c and r["stage"]==stage]
                common = dict(group=g,condition=c,stage=stage)
                both = [r for r in pop if r["actual_gap"]!=""]
                timed = [r for r in pop if r["cue_actual_gap"]!=""]
                totals = {k:sum(r[k] for r in pop) for k in COUNTS}
                counts.append(dict(common,**denominator(pop),any_same=sum(r["same"]>0 for r in pop),
                                   both=len(both),**totals))
                actual += describe(both,BY_SOURCE,common,404604)
                timing += describe(timed,("cue_actual_gap","cue_est_gap"),common,404604)
                action += describe([r for r in pop if r["same"]],ABSOLUTE,common,404605)
                action += describe(pop,GAINS,common,404605)
    return counts,actual,action,timing


def health_report(people):
    by = defaultdict(dict)
    for r in read(OUT/"health_people.csv"):
        by[identity(r)][r["condition"],int(r["block"])] = r
    assert len(by)==len(people)
    health = []
    for stage,blocks in STAGES.items():
        rows = []
        for person in people:
            ix = by[identity(person)]
            assert len(ix)==BLOCKS*len(STUDY)
            one = dict(person)
            for c in STUDY:
                for k in HEALTH:
                    vals = [float(ix[c,b][k]) for b in blocks]
                    f = min if k=="minimum" else (avg if k in ("cost","deficit","pressure") else sum)
                    one[c+"_"+k] = f(vals)
                    if c!="linked":
                        one["vs_"+c+"_"+k] = one["linked_"+k]-one[c+"_"+k]
            rows.append(one)
        for g in GROUPS:
            keys = [k for k in rows[0] if k not in people[0]]
            health += describe(sample(rows,g),keys,dict(group=g,stage=stage),404606)
    return health


def gates(background,actual,action):
    def passed(r):
        return r["lo"]!="" and float(r["lo"])>0
    results = []
    for g in GROUPS:
        bg = {r["metric"]:r for r in background if r["group"]==g and r["block"]==BLOCKS-1}
        a = {(r["condition"],r["metric"]):r for r in actual+action
             if r["group"]==g and r["stage"]=="late"}
        cover = bg["L"]["covered"]>=48 and bg["L"]["yards"]>=12
        flags = {}
        for c in ("linked","reverse"):
            x = a[c,"actual_gap"]
            flags[c+"_coverage"] = int(x["n"]>=48 and x["clusters"]>=12)
            flags[c+"_signal"] = int(passed(x))
        info = int(all(flags.values()))
        flags["backgrounds"] = int(cover)
        flags.update({k:int(passed(bg[k])) for k in PANEL})
        learned = int(all(flags.values()))
        timing = {c+"_"+k:int(passed(a[c,k]))
                  for c in ("linked","reverse") for k in ("est_gap",*USE)}
        results.append(dict(group=g,**flags,**timing,information=info,learned=learned,
                            useful=int(info and all(timing.values()))))
    for k in ("information","learned","useful"):
        final = int(all(r[k] for r in results if r["group"]!="pooled"))
        for r in results:
            r["replicated_"+k] = final
    return results


def score(workers):
    people = [r for r in roster() if r["dark"]]
    assert len(people)==576
    records,files = panel(workers)
    paired_panel,background = panel_report(people,records)
    print("Standardized backgrounds",sum(r["clips"] for r in records if r["block"]==-1),flush=True)
    files += replay(workers)
    print("Private network and action replays complete",flush=True)
    values,observers = people_events(people)
    counts,actual,action,timing = events_report(values)
    files += window(workers)
    for name,rows in (("panel_readings",records),("panel_people",paired_panel),("background",background),
                      ("events_people",values),("observer",observers),("opportunities",counts),
                      ("conditional",actual),("timing",timing),("effects",action),
                      ("health",health_report(people)),("gates",gates(background,actual,action))):
        target = OUT/(name+".csv")
        csvout(target,rows)
        files.append(target)
    return files
