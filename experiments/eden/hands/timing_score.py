"""Matched windows, averaged per childhood before elder-cluster resampling."""
from timing import *
from timefork import W
from feel_score import interval
from collections import defaultdict


def first(mask):
    return np.where(mask.any(1),mask.argmax(1)+1,W+1)


def measures(cases,c):
    z = cases[c+"_trace"]
    act = z[:,:,5]
    meal = (act==11)|(act==12)
    energy = z[:,:,6]
    below = energy<34
    cost = ((np.maximum(0.,34-energy)/18)**2).sum(1)
    return dict(meal=first(meal),tray=first(cases[c+"_eat"]),gain=first(z[:,:,12]>0),
                recover=first(~below),low=below.sum(1),pain=cost,
                hungry=below.any(1).astype(int),meals=meal.sum(1),final=energy[:,-1])


def load_events(name):
    arch, = [r for r in read(OUT/"archives.csv") if r["file"]==name and r["condition"]=="linked"]
    path = OUT/"paired"/name
    assert digest(path)==arch["paired"]
    f = target("linked")
    assert digest(f/"raw"/name)==arch["raw_hash"]
    z = readnp(f/"raw"/name)
    x = readnp(path)
    early,late = measures(x,"early"),measures(x,"late")
    seed,arm = int(arch["seed"]),arch["arm"]
    people = [r for r in read(B/"people.csv") if int(r["seed"])==seed and
              r["arm"]==arm and r["condition"]=="linked"]
    eq([int(r["id"]) for r in people],np.arange(len(people)))
    base = [dict(seed=seed,arm=arm,id=i,cluster=r["cluster"],group=r["group"],
                 fixed=int(r["fixed"])) for i,r in enumerate(people)]
    events = []
    for j,i in enumerate(x["id"]):
        a,b = int(early["recover"][j]),int(late["recover"][j])
        e,k = float(x["energy"][j]),int(x["kind"][j])
        item = dict(**base[i],file=name,row=j,tick=int(x["tick"][j]),
                 source="new" if x["source"][j]==1 else "return",energy=e,
                 level="deep" if e<30 else ("low" if e<34 else "above"),
                 pending=int((x["expected"][j]>0).any()),due=float(x["due"][j].sum()),
                 favored=int(x["belief"][j,k]>x["belief"][j,1-k]),
                 at_tree=int(x["pos"][j]==x["tree"][j,k] and x["stock"][j,k]>1),
                 ground=int(x["stock"][j,k]-1),pos=int(x["pos"][j]),
                 saved=(min(b,W)-min(a,W))*10 if e<34 else 0,
                 earlier=int(e<34 and a<b),later=int(e<34 and a>b),
                 earlier_meal=int(early["meal"][j]<late["meal"][j]),
                 later_meal=int(early["meal"][j]>late["meal"][j]),
                 earlier_gain=int(early["gain"][j]<late["gain"][j]),
                 low_saved=(int(late["low"][j])-int(early["low"][j]))*10,
                 pain_saved=float(late["pain"][j]-early["pain"][j]),
                 early_lost=int(e<34 and a>W),late_lost=int(e<34 and b>W))
        for c,data in (("early",early),("late",late)):
            item.update({c+"_"+key:v[j].item() for key,v in data.items()})
        events.append(item)
    for i,r in enumerate(base):
        r.update(drops=int(z["drop"][i].sum()),tray=int(z["eat"][i].sum()),
                 meals=int(np.isin(z["trace"][i,:,5],[11,12]).sum()),
                 full=int(z["full"][i].sum()),min_energy=float(z["trace"][i,:,6].min()))
        for value,label in ((1,"new"),(2,"return")):
            arrived = z["source"][i]==value
            r[label+"_all"] = int(arrived.sum())
            r[label+"_eligible"] = int((arrived&z["eligible"][i]).sum())
    return base,events


def key(x):
    return x["seed"],x["arm"],x["id"]


def fold(sub):
    grouped = defaultdict(list)
    for x in sub:
        grouped[key(x)].append(x)
    stats = ("saved","earlier","later","earlier_meal","later_meal","earlier_gain","low_saved",
             "pain_saved","early_lost","late_lost","early_hungry","late_hungry")
    output = {}
    for k,rr in grouped.items():
        v = {j:rr[0][j] for j in ("seed","arm","id","cluster","group")}
        v.update(n_events=len(rr),**{j:sum(x[j] for x in rr)/len(rr) for j in stats},
                 early_min=np.mean([min(x["early_recover"],W)*10 for x in rr]),
                 late_min=np.mean([min(x["late_recover"],W)*10 for x in rr]))
        output[k] = v
    return output


def stats(events):
    gen = np.random.default_rng(404071)
    summary,people,checks = [],[],[]
    for group in ("initial","replication"):
        data = [r for r in events if r["group"]==group]
        separated = {}
        for source in ("return","new"):
            group_data = [x for x in data if x["source"]==source]
            for label,select in (
                    ("low_clear",lambda r:r["energy"]<34 and not r["pending"]),
                    ("low_pending",lambda r:r["energy"]<34 and r["pending"]),
                    ("above_clear",lambda r:r["energy"]>=34 and not r["pending"]),
                    ("above_pending",lambda r:r["energy"]>=34 and r["pending"])):
                rr = [r for r in group_data if select(r)]
                reduced = fold(rr)
                separated[source,label] = reduced
                people.extend(dict(source=source,condition=label,**x) for x in reduced.values())
                def summarize(tag,sub):
                    folded = list(fold(sub).values()) if tag!="all" else list(reduced.values())
                    low = label.startswith("low")
                    metric = "saved" if low else "low_saved"
                    ci = interval(folded,[x[metric] for x in folded],gen)
                    def mean(k):
                        return np.mean([x[k] for x in folded]) if folded else ""
                    summary.append(dict(group=group,source=source,condition=label,stratum=tag,
                        events=len(sub),metric=metric,**ci,
                        early_minutes=mean("early_min") if low else "",late_minutes=mean("late_min") if low else "",
                        helped=sum(x["saved"]>0 for x in folded) if low else "",
                        harmed=sum(x["saved"]<0 for x in folded) if low else "",
                        **{k:mean(k) for k in ("earlier","later","earlier_meal","later_meal","earlier_gain",
                            "low_saved","pain_saved","early_lost","late_lost","early_hungry","late_hungry")}))
                    return ci
                ci = summarize("all",rr)
                if label=="low_clear":
                    n,g = (48,12) if source=="return" else (24,8)
                    checks.append(dict(group=group,test=source,**ci,
                         passed=int(ci["n"]>=n and ci["clusters"]>=g and ci["lo"]>0)))
                for field,values in (("level",("deep","low")),("favored",(0,1)),("at_tree",(0,1))):
                    for val in values:
                        sub = [x for x in rr if x[field]==val]
                        if sub:
                            summarize(field+"_"+str(val),sub)
        clear = separated["return","low_clear"]
        pending = separated["return","low_pending"]
        both = sorted(clear.keys()&pending.keys())
        ci = interval([clear[k] for k in both],[clear[k]["saved"]-pending[k]["saved"] for k in both],gen)
        checks.append(dict(group=group,test="within",**ci,
                 passed=int(ci["n"]>=48 and ci["clusters"]>=12 and ci["lo"]>0)))
    csvout(OUT/"individual.csv",people)
    csvout(OUT/"summary.csv",summary)
    csvout(OUT/"gates.csv",checks)
    print(checks)


if __name__=="__main__":
    check_snapshot(LOCK)
    check_snapshot(CODE)
    rows,events = [],[]
    for job in JOBS:
        a,b = load_events(token(*job))
        rows.extend(a)
        events.extend(b)
    assert len(rows)==1152
    csvout(OUT/"coverage.csv",rows)
    csvout(OUT/"events.csv",events)
    stats(events)
