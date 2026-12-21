"""004-C. First opportunities, actual first bouts and subsequent experience in each life."""
from transfer_c import *
from transfer_stats import stats
from collections import defaultdict


def first(mask):
    return int(mask.argmax()) if mask.any() else -1


def tick(j):
    return BEGIN+j if j>=0 else -1


def behavior(op,phase,drop,eat,rule,last):
    # Phase zero after two failed touches can be inside one continuous bout.
    # The first new bout starts only following an interruption.
    n = len(op)
    idle = np.r_[last<0,op[:-1]<0]
    use = op>=0
    free = (phase==0)&idle
    start = use&idle
    assert not (start&~free).any()
    offer,j = first(free),first(start)
    stop = j
    if j>=0:
        while stop<n and use[stop]:
            stop += 1
    sequence = "".join(str(a) for a in op[j:stop]) if j>=0 else ""
    complete = len(sequence)>=2
    direct = bool(complete and drop[j+1])
    whole = bool(j>=0 and drop[stop-1])
    assert not direct or whole
    # Do not count fruit from the previous day or a bout already under way at the boundary.
    active = (np.arange(n)>=j)&(j>=0)
    attempts = active & use & (phase==0)
    wins = active & drop
    a = first(wins)
    new_bite = first(eat & (np.arange(n)>a)) if a>=0 else -1
    before = a+1 if a>=0 else n
    waited = before-j if j>=0 else -1
    old_order = complete and op[j]==rule and op[j+1]==1-rule
    opposite = complete and op[j]==1-rule and op[j+1]==rule
    same = complete and op[j]==op[j+1]
    assert int(old_order)+int(opposite)+int(same)==int(complete)
    half = n//2
    return dict(offer=int(offer>=0),tried=int(j>=0),complete=int(complete),
                direct=int(direct),bout=int(whole),old_order=int(old_order),
                opposite=int(opposite),same=int(same),ever=int(a>=0),
                fresh=int(new_bite>=0),again=int(wins.sum()>=2),
                week1=int(wins[:half].any()),week2=int(wins[half:].any()),
                first_offer=tick(offer),first_touch=tick(j),first_drop=tick(a),
                first_bite=tick(new_bite),sequence=sequence,first_length=len(sequence),
                interrupted=int(j>=0 and stop<n and not whole),
                unfinished=int(j>=0 and stop==n and not whole),
                starts=int(start.sum()),attempts=int(attempts.sum()),wins=int(wins.sum()),
                attempts1=int(attempts[:half].sum()),attempts2=int(attempts[half:].sum()),
                wins1=int(wins[:half].sum()),wins2=int(wins[half:].sum()),
                wait_minutes=before*10,from_touch=waited*10 if j>=0 else "",
                burn=waited*.5 if j>=0 else "",
                attempts_to_drop=int(attempts[:before].sum()) if j>=0 else "")


def get_rows(name,c,old,tool,z,prior,meta):
    assert z["begin"]==BEGIN and z["op"].shape==(len(meta),SPAN)
    assert (z["eligible"]==((old["opened"]["tick"]<0)&(old["last"]<0))).all()
    eq(old["kind"],tool["kind"])
    eq(old["loaded"],z["full"][:,0])
    for i,r in enumerate(meta):
        rule = int(old["rule"][i])
        assert rule==int(r["rule"]) and int(old["site"][i])==24-int(r["site"])
        result = behavior(z["op"][i],z["phase"][i],z["drop"][i],z["eat"][i],rule,prior[i])
        assert result["direct"]==result["old_order" if tool["rule"][i]==rule else "opposite"]
        a = result["first_offer"]-BEGIN
        b = result["first_touch"]-BEGIN
        q = z["prob"][i,a] if a>=0 else None
        initial = bool(old["loaded"][i])
        old_bite = first(z["eat"][i]) if initial else -1
        yield dict(seed=int(r["seed"]),arm=r["arm"],id=i,group=r["group"],cluster=r["cluster"],
                   condition=c,file=name,rule=rule,current=int(tool["rule"][i]),kind=int(tool["kind"][i]),
                   eligible=int(z["eligible"][i]),prior_site=int(old["site"][i]),site=int(tool["site"][i]),
                   start_distance=int(z["d"][i,0]),near=int((z["d"][i]<=1).any()),
                   initial_full=int(initial),old_bite=tick(old_bite),old_eaten=int(old_bite>=0),
                   old_personal=int((old["own"][i]["fruit"]>=0).any()),
                   old_seen=int(r["old_seen"]),preferred=int(r["preferred"]),
                   probability=float(q[rule]/q[:2].sum()) if a>=0 else "",
                   engagement=float(q[:2].sum()) if a>=0 else "",
                   touch_prob=float(z["prob"][i,b,rule]) if b>=0 else "",
                   touch_draw=float(z["draw"][i,b]) if b>=0 else "",
                   start_correct=int(b>=0 and z["op"][i,b]==tool["rule"][i]),
                   hungry=int((z["trace"][i,:,6]<34).sum())*10,
                   meals=int(np.isin(z["trace"][i,:,5],(11,12)).sum()),**result)


def score_job(job):
    seed,arm = job
    name = token(seed,arm)
    roster = sorted([r for r in read(ROOT/"results/young/assignment.csv") if int(r["seed"])==seed],
                    key=lambda r:int(r["id"]))
    eq([int(r["id"]) for r in roster],np.arange(Y["n"]))
    records = {r["condition"]:r for r in read(OUT/"archives.csv") if r["file"]==name}
    data = []
    for src in NATURAL:
        path = START/src
        old = readnp(path/"tool"/name)
        with np.load(path/"raw"/name) as raw:
            prior = raw["op"][:,-1]
        eyes = readnp(COMMON/src/name)
        known = (eyes["observed"]["fruit"]>=0).any((1,2))
        p = Days.load(path/"body"/name)
        preferred = old["kind"]==p.belief.argmax(1)
        meta = [dict(r,arm=arm,old_seen=known[i],preferred=preferred[i]) for i,r in enumerate(roster)]
        for c in CONDS:
            if source(c)!=src:
                continue
            r = records[c]
            f = target(c)
            assert r["code"]==digest(CODE) and int(r["tick"])==END
            assert digest(f/"raw"/name)==r["raw_hash"] and digest(f/"tool"/name)==r["tool_hash"]
            z = readnp(f/"raw"/name)
            t = readnp(f/"tool"/name)
            data.extend(get_rows(name,c,old,t,z,prior,meta))
    return data


def summarize(rows):
    counts = ("near","initial_full","old_eaten","offer","tried","start_correct","complete",
              "old_order","opposite","same","direct","bout","interrupted","unfinished",
              "ever","fresh","again","week1","week2","starts","attempts","wins",
              "attempts1","attempts2","wins1","wins2")
    totals = []
    for group in ("initial","replication","pooled"):
        sample = [r for r in rows if group=="pooled" or r["group"]==group]
        for c in CONDS:
            people = [r for r in sample if r["condition"]==c]
            eligible = [r for r in people if r["eligible"]]
            for label,rr in (("all",people),("eligible",eligible),
                     ("offer",[r for r in eligible if r["offer"]]),
                     ("tried",[r for r in eligible if r["tried"]]),
                     ("full",[r for r in eligible if r["initial_full"]]),
                     ("empty",[r for r in eligible if not r["initial_full"]]),
                     ("preferred",[r for r in eligible if r["preferred"]]),
                     ("other",[r for r in eligible if not r["preferred"]]),
                     ("seen",[r for r in eligible if r["old_seen"]]),
                     ("unseen",[r for r in eligible if not r["old_seen"]])):
                entry = dict(group=group,condition=c,population=label,n=len(rr),
                             clusters=len({r["cluster"] for r in rr}),
                             births=len({(r["seed"],r["id"]) for r in rr}))
                entry.update({k:sum(r[k] for r in rr) for k in counts})
                for key in ("start_distance","probability","engagement","wait_minutes","from_touch",
                            "burn","attempts_to_drop","meals","hungry"):
                    values = [r[key] for r in rr if r[key]!=""]
                    entry["avg_"+key] = np.mean(values) if values else ""
                for key in ("wait_minutes","from_touch","burn","attempts_to_drop"):
                    values = [r[key] for r in rr if r["ever"]]
                    entry["success_median_"+key] = np.median(values) if values else ""
                totals.append(entry)
    return totals


def score():
    check_snapshot(LOCK)
    check_snapshot(CODE)
    rows = [r for batch in run_jobs(score_job,JOBS,4) for r in batch]
    assert len(rows)==1152*len(CONDS)
    assert sum(r["eligible"] for r in rows if r["condition"]=="linked")==1137
    csvout(OUT/"people.csv",rows)
    csvout(OUT/"summary.csv",summarize(rows))
    stats(rows, OUT, csvout)
    for r in read(OUT/"gates.csv"):
        print(r)


if __name__=="__main__":
    score()
