"""Read the fixed 662-683 timeline without resetting bouts at day boundaries."""
from follow import (BEGIN,END,DAY,DAYS,OUT,B,TEST,Y,CODE,LOCK,CONDS,branch,source,
        sight,COMMON,eq,old_rows,read,readnp,np,token,check_snapshot,digest,csvout,
        run_jobs,JOBS,stream,events,anchor)
from score_b import compare

WEEK = (683-7)*DAY


def flags(ev):
    start = np.array([x[0] for x in ev],int)
    direct = np.array([x[4] for x in ev],bool)
    match = np.array([x[3] for x in ev],bool)
    return start,direct,match


def assess(ev,pattern):
    new = [x for x in ev if x[0]>=BEGIN]
    final = [x for x in new if x[0]>=WEEK]
    last = final[-3:]
    stable = len(last)==3 and len({x[0]//DAY for x in last})>=2 and all(x[4] for x in last)
    return dict(attempts=len(new),tried=int(bool(new)),direct=sum(x[4] for x in new),
        copies=sum(x[3] for x in new),last_count=len(final),three=int(len(final)>=3),
        stable=int(stable),relapse=int(any(x[3] for x in final)),
        last_direct=sum(x[4] for x in final),last_copy=sum(x[3] for x in final),
        last_extra=sum(bool(pattern) and x[1][:2]==pattern[:2] for x in final),
        last_three='/'.join(x[1] for x in last),last_days='/'.join(str(x[0]//DAY+1) for x in last))


def after(ev,omit):
    later = [x for x in ev if omit>=0 and x[0]>omit+1]
    return dict(returned=int(bool(later)),next_tick=later[0][0] if later else -1,
        next_ops=later[0][1] if later else "",next_direct=int(bool(later) and later[0][4]),
        next_match=int(bool(later) and later[0][3]),after_count=len(later),
        ever_again=int(any(x[3] for x in later)),ever_direct=int(any(x[4] for x in later)))


def run(job):
    seed,arm = job
    name = token(seed,arm)
    index = {x["condition"]:x for x in read(OUT/"archives.csv") if x["file"]==name}
    old = {c:old_rows(seed,arm,c) for c in ("linked","short","split")}
    people,days,bouts = [],[],[]
    for c in CONDS:
        folder = branch(OUT,c)
        rec = index[c]
        assert digest(folder/"raw"/name)==rec["raw_hash"]
        z = readnp(folder/"raw"/name)
        pre = readnp(branch(B,source(c))/"raw"/name)
        op,drop = (stream(pre,z,k) for k in ("op","drop"))
        if c=="linked":
            base = z
            anchors = [anchor(events(op[i],drop[i],r["pattern"])) for i,r in enumerate(old["linked"])]
        for i,r in enumerate(old["linked"]):
            fixed = int(r["match"]) and not any(int(old[k][i]["match"]) for k in ("short","split"))
            pattern = r["pattern"]
            ev = events(op[i],drop[i],pattern)
            copyj,omit = anchors[i]
            paired = c in ("linked","masked")
            if paired:
                assert anchor(ev)==(copyj,omit)
            novel = paired and omit>=0 and not (int(r["own_before"]) or int(r["short_linked"])
                                               or any(x[4] and x[0]<omit for x in ev))
            who = dict(seed=seed,arm=arm,id=i,cluster=r["cluster"],group=r["group"],condition=c)
            time,direct,match = flags(ev)
            for start,ops,good,m,s in ev:
                bouts.append(dict(**who,tick=start,day=start//DAY+1,ops=ops,success=int(good),
                                  copied=int(m),short=int(s)))
            trace = z["trace"][i]
            food = (trace[:,5]==11)|(trace[:,5]==12)
            for start in range(BEGIN,END,DAY):
                part = slice(start-BEGIN,start-BEGIN+DAY)
                touched = (time>=start)&(time<start+DAY)
                days.append(dict(**who,day=start//DAY+1,fruit=int(z["fertile"][i,(start-BEGIN)//DAY]),
                         tool_kind=int(r["kind"]),tree0=int(trace[start-BEGIN,10]),
                         tree1=int(trace[start-BEGIN,11]),attempts=int(touched.sum()),
                         direct=int((touched&direct).sum()),copies=int((touched&match).sum()),
                         offers=int((z["phase"][i,part]>=0).sum()),full=int(z["full"][i,part].sum()),
                         meals=int(food[part].sum()),tray=int(z["eat"][i,part].sum()),
                         drop=int(z["drop"][i,part].sum()),low=float(trace[part,6].min()),
                         high=float(trace[part,6].max()),calories=float(trace[part,12].sum())))
            people.append(dict(**who,pattern=pattern,fixed=int(fixed),entry_copy=int(int(r["copy_tick"])>=0),
                    entry_omit=int(r["eligible"]),entry_first=int(r["match"]),
                    linked_copy=copyj,linked_omit=omit,eligible=int(paired and omit>=0),
                    novel=int(novel),old_own=r["own_before"],old_seen=r["short_linked"],
                    changed_prob=int((np.abs(z["prob"][i]-base["prob"][i])>1e-12).any()),
                    changed_op=int((z["op"][i]!=base["op"][i]).any()),
                    offers=int((z["phase"][i]>=0).sum()),full=int(z["full"][i].sum()),
                    meals=int(food.sum()),tray=int(z["eat"][i].sum()),drop=int(z["drop"][i].sum()),
                    min_energy=float(trace[:,6].min()),**assess(ev,pattern),
                    **after(ev,omit if paired else -1)))
    for key,items in (("days",days),("bouts",bouts)):
        csvout(OUT/key/(name+".csv"),items)
    return people


def summarize(rows):
    gen = np.random.default_rng(404041)
    stats,comparisons,gates = [],[],[]
    for group in ("initial","replication"):
        sets = {c:[r for r in rows if r["group"]==group and r["condition"]==c] for c in CONDS}
        for c in CONDS:
            assert len(sets[c])==(384 if group=="initial" else 768)
        main = sets["linked"]
        first,habit = True,True
        for label,indices in (
            ("all",range(len(main))),
            ("eligible",[i for i,x in enumerate(main) if x["eligible"]]),
            ("novel",[i for i,x in enumerate(main) if x["novel"]]),
            ("entry_copy",[i for i,x in enumerate(main) if x["entry_copy"]]),
            ("entry_omit",[i for i,x in enumerate(main) if x["entry_omit"]]),
            ("entry_new",[i for i,x in enumerate(main) if x["novel"] and x["entry_omit"]]),
            ("fixed",[i for i,x in enumerate(main) if x["fixed"]]),
            ("both_three",[i for i,x in enumerate(main) if x["fixed"] and x["three"] and sets["frozen"][i]["three"]])):
            habit_test = label in ("fixed","both_three")
            ctrl = "frozen" if habit_test else "masked"
            a = [main[i] for i in indices]
            for c in (CONDS if label=="all" else ("linked",ctrl)):
                b = [sets[c][i] for i in indices]
                get = lambda k:sum(x[k] for x in b)
                clusters = lambda k:len({x["cluster"] for x in b if x[k]})
                stats.append(dict(group=group,subset=label,condition=c,n=len(b),
                  clusters=len({x["cluster"] for x in b}),return_clusters=clusters("returned"),
                  three_clusters=clusters("three"),**{k:get(k) for k in ("tried","attempts","direct","copies",
                  "meals","tray","drop","eligible","novel","returned","next_direct","next_match",
                  "ever_again","ever_direct","three","stable","relapse","last_count","last_direct",
                  "last_copy","last_extra","changed_prob","changed_op")}))
                if label=="eligible" and c=="linked":
                    first &= get("returned")>=12 and clusters("returned")>=8
                if label=="fixed":
                    habit &= get("three")>=12 and clusters("three")>=8
            if label not in ("eligible","novel","fixed","both_three"):
                continue
            for outcome in (("stable","relapse") if habit_test else ("next_direct","next_match")):
                rec = compare(a,b,outcome,gen)
                comparisons.append(dict(group=group,subset=label,control=ctrl,outcome=outcome,**rec))
                passed = rec["n"]>0 and (rec["lo"]>0 if outcome in ("stable","next_direct") else rec["hi"]<0)
                if label=="eligible":
                    first &= passed
                if label=="fixed":
                    habit &= passed
        gates.append(dict(group=group,one_episode=int(first),sustained=int(habit)))
    csvout(OUT/"summary.csv",stats)
    csvout(OUT/"contrasts.csv",comparisons)
    csvout(OUT/"gates.csv",gates)
    print(gates)


if __name__=="__main__":
    check_snapshot(LOCK)
    check_snapshot(CODE)
    rows = [r for block in run_jobs(run,JOBS,4) for r in block]
    csvout(OUT/"people.csv",rows)
    summarize(rows)
