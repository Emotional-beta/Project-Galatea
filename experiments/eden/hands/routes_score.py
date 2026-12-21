"""Paired pathway observations, individual means and original-household resampling."""
from routes import *
from routefork import W
from feel_score import interval
from collections import defaultdict

TIMES = ("meal","gain","tray","tray_gain","recover")
METRICS = TIMES+("low","pain","minimum")


def first(mask):
    return np.where(mask.any(1),mask.argmax(1)+1,W+1)


def measures(x,c):
    z = x[c+"_trace"]
    act,energy = z[:,:,5],z[:,:,6].astype(float)
    m = first((act==11)|(act==12))
    tray = first(x[c+"_eat"])
    gain = first((z[:,:,12]>0)&(np.arange(W)>=2))
    eq(gain,np.minimum(W+1,m+2))
    return dict(meal=m,gain=gain,tray=tray,tray_gain=np.minimum(W+1,tray+2),
                recover=first(energy>=34),low=(energy<34).sum(1)*10,
                pain=((np.maximum(0.,34-energy)/18)**2).sum(1),minimum=energy.min(1))


def sequence(op,drop):
    for j,a in enumerate(op):
        if a<0:
            return 0,"".join(map(str,op[:j]))
        if drop[j]:
            return j+1,"".join(map(str,op[:j+1]))
    return -1,"".join(map(str,op))


def load_events(name):
    arch, = [r for r in read(OUT/"archives.csv") if r["file"]==name and r["condition"]=="linked"]
    path = OUT/"paired"/name
    f = target("linked")
    assert digest(path)==arch["paired"] and digest(f/"raw"/name)==arch["raw_hash"]
    z,x = readnp(f/"raw"/name),readnp(path)
    seed,arm = int(arch["seed"]),arch["arm"]
    people = [r for r in read(ROOT/"results/lag/people.csv") if int(r["seed"])==seed and
              r["arm"]==arm and r["condition"]=="linked"]
    eq([int(r["id"]) for r in people],np.arange(len(people)))
    with np.load(B/"natural/children/linked/raw"/name) as old:
        prev = np.column_stack((old["op"][:,-1],z["op"][:,:-1]))
    eq(z["source"],(prev<0)&(z["op"]>=0))
    eq(z["eligible"],z["source"]&((np.arange(END-BEGIN)%24)<=24-W))
    base = [dict(seed=seed,arm=arm,id=i,cluster=r["cluster"],group=r["group"],
                 fixed=int(r["fixed"]),pattern=r["pattern"]) for i,r in enumerate(people)]
    coverage = [dict(**b,starts=int(z["source"][i].sum()),eligible=int(z["eligible"][i].sum()),
                  drops=int(z["drop"][i].sum()),tray=int(z["eat"][i].sum()),
                  pairs=0,exact=0,near=0) for i,b in enumerate(base)]
    outcomes = {s:measures(x,s) for s in ("main","alt")}
    events = []
    for j,i in enumerate(x["id"]):
        a,b = [sequence(x[c+"_op"][j],x[c+"_drop"][j]) for c in ("main","alt")]
        two,four = ("main","alt") if a[0]==2 else ("alt","main")
        pair = {a[0],b[0]}=={2,4}
        long,short = (b,a) if a[0]==2 else (a,b)
        exact = pair and long[1]==base[i]["pattern"]
        e,k = float(x["energy"][j]),int(x["kind"][j])
        pending = bool(x["expected"][j].any())
        item = dict(**base[i],file=name,row=j,tick=int(x["tick"][j]),
                    main=a[0],alt=b[0],main_ops=a[1],alt_ops=b[1],pair=int(pair),exact=int(exact),
                    energy=e,pending=int(pending),due=float(x["due"][j].sum()),
                    old_gain=int(first((x["due"][j:j+1]>0))[0]) if pending else "",
                    favored=int(x["belief"][j,k]>x["belief"][j,1-k]))
        if pair:
            assert short[1]==long[1][-2:]
            eq(x["main_trace"][j,:2,6:8],x["alt_trace"][j,:2,6:8])
            coverage[i]["pairs"]+=1
            coverage[i]["exact"]+=int(exact)
            coverage[i]["near"]+=int(exact and e<36 and not pending)
        for s,c in (("two",two),("four",four)):
            for key in METRICS:
                item[s+"_"+key] = outcomes[c][key][j] if pair and (key!="recover" or e<34) else ""
        events.append(item)
    return coverage,events


def stats(events):
    rng = np.random.default_rng(404082)
    summary,individual,tests = [],[],[]
    for group in ("initial","replication"):
        rr = [x for x in events if x["group"]==group and x["pair"]]
        exact = [x for x in rr if x["exact"]]
        clear = [x for x in exact if not x["pending"]]
        for label,rows in (("exact",exact),("near",[x for x in clear if x["energy"]<36]),
                   ("low",[x for x in clear if x["energy"]<34]),
                   ("cross",[x for x in clear if 34<=x["energy"]<36]),
                   ("above",[x for x in clear if 36<=x["energy"]]),
                   ("pending",[x for x in exact if x["pending"]]),
                   ("favored",[x for x in exact if x["favored"]]),
                   ("other",[x for x in exact if not x["favored"]]),
                   ("fixed",[x for x in exact if x["fixed"]]),("any",rr)):
            for key in METRICS:
                data = [x for x in rows if x["two_"+key]!=""]
                ids = defaultdict(list)
                for r in data:
                    ids[r["seed"],r["arm"],r["id"],r["cluster"]].append(r)
                meta = dict(group=group,condition=label,metric=key)
                def get(r,side):
                    value = float(r[side+"_"+key])
                    return min(W,value)*10 if key in TIMES else value
                people = []
                for (seed,arm,i,cluster),obs in ids.items():
                    a,b = [np.mean([get(r,s) for r in obs]) for s in ("two","four")]
                    people.append(dict(**meta,seed=seed,arm=arm,id=i,cluster=cluster,events=len(obs),
                                       two=a,four=b,diff=b-a))
                individual.extend(people)
                ci = interval(people,[p["diff"] for p in people],rng)
                def mean(s):
                    return np.mean([p[s] for p in people]) if people else ""
                diff = np.array([get(r,"four")-get(r,"two") for r in data])
                def lost(s):
                    return sum(r[s+"_"+key]>W for r in data) if key in TIMES else ""
                info = dict(**meta,events=len(data),two=mean("two"),four=mean("four"),**ci,
                            positive=sum(diff>0),tie=sum(diff==0),negative=sum(diff<0),
                            missing_two=lost("two"),missing_four=lost("four"))
                summary.append(info)
                if (label=="exact" and key in ("meal","gain","low")) or (label=="near" and key=="low"):
                    n,g = (24,8) if label=="exact" else (8,4)
                    enough = ci["n"]>=n and ci["clusters"]>=g
                    direction = (int(ci["lo"]>0)-int(ci["hi"]<0)) if enough else 0
                    tests.append(dict(**info,enough=int(enough),direction=direction))
    csvout(OUT/"individual.csv",individual)
    csvout(OUT/"summary.csv",summary)
    csvout(OUT/"gates.csv",tests)
    for r in tests:
        print(r["group"],r["condition"],r["metric"],r["n"],r["clusters"],r["diff"],r["lo"],r["hi"])


if __name__=="__main__":
    check_snapshot(LOCK)
    check_snapshot(CODE)
    rows,events = [],[]
    for job in JOBS:
        a,b = load_events(token(*job))
        rows.extend(a)
        events.extend(b)
    assert len(rows)==1152 and sum(r["eligible"] for r in rows)==len(events)
    csvout(OUT/"coverage.csv",rows)
    csvout(OUT/"events.csv",events)
    stats(events)
