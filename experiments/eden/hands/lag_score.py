"""Fixed prediction and behaviour tests. Use the blind stream to check predictions."""
from lag import *
from sensation import H,LIMIT
from collections import defaultdict


def error(record,other,actual):
    # H postdecision body states. The decision tick ends at actual[0].
    length = int(record["size"]-record["depth"])
    data = {}
    for tag,forecast in (("path",record["curve"]),("prior",record["oldcurve"]),("pooled",other)):
        e,s = (forecast-actual).T
        loss = (e/18.)**2+4.*s**2
        data.update({tag:loss.mean(),tag+"_early":loss[:2].mean(),tag+"_late":loss[2:].mean(),tag+"_during":loss[:length].mean(),
                tag+"_after":loss[length:].mean(),tag+"_energy":np.abs(e).mean(),
                tag+"_pressure":np.abs(s).mean()})
    return data


def evaluate(rows,z):
    by_tick = defaultdict(list)
    for r in rows[rows["paired"]&rows["best"]]:
        by_tick[int(r["id"]),int(r["tick"])-BEGIN].append(r)
    scores = defaultdict(list)
    for (i,j),records in by_tick.items():
        if j+H>END-BEGIN:
            continue
        choices = [[r for r in records if r["action"]==a] for a in (0,1)]
        assert all(choices)
        # Blind to the selected path. Equal weight per next action, then per tied continuation.
        pooled = np.mean([np.mean([r["curve"] for r in part],axis=0) for part in choices],axis=0)
        for rec in records:
            d,n = int(rec["depth"]),int(rec["size"])
            length = n-d
            if not np.array_equal(z["op"][i,j:j+length],rec["acts"][d:n]):
                continue
            if n<LIMIT and z["op"][i,j+length]>=0:
                continue
            actual = z["trace"][i,j:j+H,6:8].astype(float)
            actual[:,1] /= 100
            scores[i].append(dict(tick=BEGIN+j,depth=d,path_code=''.join(map(str,rec["acts"][:n])),
                                **error(rec,pooled,actual)))
            break
    return scores


def segments(z,i,pattern,prev):
    a = z["op"][i]
    starts = np.flatnonzero((a>=0)&np.r_[prev<0,a[:-1]<0])
    out = []
    for j in starts:
        k = j+1
        while k<len(a) and a[k]>=0:
            k += 1
        ops = ''.join(map(str,a[j:k]))
        good = int(z["drop"][i,k-1])
        out.append(dict(tick=BEGIN+j,day=(BEGIN+j)//DAY+1,ops=ops,drop=good,
                direct=int(len(ops)==2 and good),copied=int(pattern==ops and good)))
    return out


def person(z,i,ev):
    late = [e for e in ev if e["tick"]>=WEEK]
    last = late[-3:]
    stable = len(last)==3 and len({e["day"] for e in last})>=2 and all(e["direct"] for e in last)
    act = z["trace"][i,:,5]
    reports = np.isfinite(z["cost"][i,:,0])
    diff = np.abs(z["prob"][i]-z["base"][i]).max(1)>1e-12
    return dict(offer=int((z["phase"][i]>=0).any()),near=int((z["d"][i]<=1).any()),
        tried=int(bool(ev)),attempts=len(ev),direct=sum(e["direct"] for e in ev),
        copies=sum(e["copied"] for e in ev),tray=int(z["eat"][i].sum()),
        drops=int(z["drop"][i].sum()),meals=int(((act==11)|(act==12)).sum()),
        low=float(z["trace"][i,:,6].min()),comparisons=int(reports.sum()),possible=int(reports.any()),
        adjusted=int(diff.any()),changes=int(diff.sum()),last_count=len(late),
        last_direct=sum(e["direct"] for e in late),last_copy=sum(e["copied"] for e in late),
        three=int(len(late)>=3),stable=int(stable),relapse=int(any(e["copied"] for e in late)),
        last_three="/".join(e["ops"] for e in last),last_days="/".join(str(e["day"]) for e in last))


def run(job):
    s,a = job
    name = token(s,a)
    before = [x for x in read(B/"people.csv") if int(x["seed"])==s and x["arm"]==a and x["condition"]=="linked"]
    eq([int(x["id"]) for x in before],np.arange(Y["n"]))
    arch = {x["condition"]:x for x in read(OUT/"archives.csv") if x["file"]==name}
    people,errors,bouts,changes = [],[],[],[]
    for c in CONDS:
        f = target(c)
        for k in ("raw","predict"):
            assert digest(f/k/name)==arch[c][k+"_hash"]
        z = readnp(f/"raw"/name)
        src = arch[c]["source"]
        with np.load(branch(B,src)/"raw"/name) as data:
            prev = data["op"][:,-1]
        if c=="linked":
            main = z
        if c=="blind":
            evaluation = evaluate(readnp(f/"predict"/name)["rows"],z)
        for i,x in enumerate(before):
            who = dict(seed=s,arm=a,id=i,cluster=x["cluster"],group=x["group"],fixed=int(x["fixed"]),
                       old_repeat=int(x["fixed"])*int(x["relapse"]),pattern=x["pattern"])
            ev = segments(z,i,x["pattern"],prev[i])
            bouts.extend(dict(**who,condition=c,**e) for e in ev)
            vals = person(z,i,ev)
            changed = -1
            if c=="blind":
                errors.extend(dict(**who,**e) for e in evaluation[i])
            if c=="previous":
                m = np.flatnonzero(main["op"][i]!=z["op"][i])
                if len(m):
                    j = m[0]
                    changed = int(BEGIN+j)
                    changes.append(dict(**who,tick=changed,day=changed//DAY+1,
                        need=z["need"][i,j],draw=z["draw"][i,j],
                        old_turn_cost=z["cost"][i,j,0],old_pull_cost=z["cost"][i,j,1],
                        turn_cost=main["cost"][i,j,0],pull_cost=main["cost"][i,j,1],
                        before=z["prob"][i,j,0],after=main["prob"][i,j,0],
                        previous=z["op"][i,j],chosen=main["op"][i,j]))
            people.append(dict(**who,condition=c,first_diff=changed,**vals))
    csvout(OUT/"bouts"/(name+".csv"),bouts)
    return people,errors,changes


def interval(rows,values,gen):
    clusters = sorted({r["cluster"] for r in rows})
    n = len(clusters)
    if n==0:
        return dict(n=0,clusters=0,diff="",lo="",hi="")
    ix = [clusters.index(r["cluster"]) for r in rows]
    num = np.bincount(ix,weights=values)
    den = np.bincount(ix)
    draw = gen.integers(n,size=(5000,n))
    lo,hi = np.quantile(num[draw].sum(1)/den[draw].sum(1),[.025,.975])
    return dict(n=len(rows),clusters=n,diff=np.mean(values),lo=lo,hi=hi)


def average(errors):
    by = defaultdict(list)
    for r in errors:
        by[r["seed"],r["arm"],r["id"]].append(r)
    return [dict(**{k:rr[0][k] for k in ("seed","arm","id","cluster","group","fixed","old_repeat")},
            moments=len(rr),**{k:np.mean([x[k] for x in rr]) for k in rr[0] if k.startswith(("pooled","prior"))
                      or (k.startswith("path") and k!="path_code")}) for rr in by.values()]


def summarize(people,errors):
    comparisons,counts,gates = [],[],[]
    gen = np.random.default_rng(404061)
    for group in ("initial","replication"):
        acc = [r for r in errors if r["group"]==group]
        valid = False
        for suffix in ("","_early","_late","_during","_after","_energy","_pressure"):
            x = [r["path"+suffix] for r in acc]
            y = [r["prior"+suffix] for r in acc]
            stat = interval(acc,np.subtract(x,y),gen)
            if suffix=="":
                valid = len(acc)>=48 and stat["clusters"]>=12 and stat["hi"]<0
            comparisons.append(dict(group=group,subset="validation",metric="loss"+suffix,
                    forecast=np.mean(x) if x else "",control=np.mean(y) if y else "",**stat))
        for suffix in ("","_early","_late"):
            x = [r["path"+suffix] for r in acc]
            y = [r["pooled"+suffix] for r in acc]
            stat = interval(acc,np.subtract(x,y),gen)
            comparisons.append(dict(group=group,subset="vs_pooled",metric="loss"+suffix,
                 forecast=np.mean(x) if x else "",control=np.mean(y) if y else "",**stat))
        sub = {c:[r for r in people if r["group"]==group and r["condition"]==c] for c in CONDS}
        valid_action = True
        opportunity = True
        for label,idx in (("all",range(len(sub["linked"]))),
                          ("fixed",[i for i,r in enumerate(sub["linked"]) if r["fixed"]]),
                          ("old_repeat",[i for i,r in enumerate(sub["linked"]) if r["old_repeat"]]),
                          ("both_three",[i for i,r in enumerate(sub["linked"]) if r["fixed"] and
                                            r["three"] and sub["previous"][i]["three"]])):
            for c in CONDS if label=="all" else ("linked","previous"):
                part = [sub[c][i] for i in idx]
                get = lambda k:sum(x[k] for x in part)
                families = lambda k:len(set(x["cluster"] for x in part if x[k]))
                counts.append(dict(group=group,subset=label,condition=c,n=len(part),
                      cmp_clusters=families("possible"),three_clusters=families("three"),
                      changed_lives=sum(r["first_diff"]>=0 for r in part),
                      **{k:get(k) for k in ("offer","near","tried","attempts","direct","copies",
                        "meals","tray","drops","comparisons","possible","adjusted","changes",
                        "three","stable","relapse","last_count","last_direct","last_copy")}))
                if label=="fixed":
                    opportunity &= get("three")>=12 and families("three")>=8
                    if c in ("linked","previous"):
                        opportunity &= get("possible")>=12 and families("possible")>=8
            for outcome in ("stable","relapse"):
                a = [sub["linked"][i] for i in idx]
                b = [sub["previous"][i] for i in idx]
                assert all((x["seed"],x["arm"],x["id"])==(y["seed"],y["arm"],y["id"]) for x,y in zip(a,b))
                x,y = [r[outcome] for r in a],[r[outcome] for r in b]
                stat = interval(a,np.subtract(x,y),gen)
                comparisons.append(dict(group=group,subset=label,metric=outcome,
                           forecast=np.mean(x) if x else "",control=np.mean(y) if y else "",**stat))
                if label=="fixed":
                    valid_action &= stat["n"]>0 and (stat["lo"]>0 if outcome=="stable" else stat["hi"]<0)
        gates.append(dict(group=group,accuracy=int(valid),opportunity=int(opportunity),behaviour=int(valid_action)))
    csvout(OUT/"contrasts.csv",comparisons)
    csvout(OUT/"summary.csv",counts)
    csvout(OUT/"gates.csv",gates)
    print(gates)


if __name__=="__main__":
    check_snapshot(CODE)
    check_snapshot(LOCK)
    results = run_jobs(run,JOBS,4)
    people,events,changes = [[item for block in results for item in block[j]] for j in range(3)]
    errors = average(events)
    for name,items in (("people",people),("validation",errors),("events",events),("changes",changes)):
        if items:
            csvout(OUT/(name+".csv"),items)
    summarize(people,errors)
