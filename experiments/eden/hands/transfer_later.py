"""Exploratory only: compare saved action probabilities on the next week's first fresh offer."""
from transfer_c import *
from transfer_stats import _intervals


def week_probability(name,c,meta):
    z = readnp(target(c)/"raw"/name)
    mid = SPAN//2
    available = (z["phase"][:,mid:]==0)&(z["op"][:,mid-1:-1]<0)
    out = {}
    for i in np.flatnonzero(available.any(1)&z["eligible"]):
        j = int(available[i].argmax())+mid
        q = z["prob"][i,j,:2]
        assert q.sum()>0
        rule = int(meta[name,i]["rule"])
        out[i] = (BEGIN+j,float(q[1-rule]/q.sum()),float(q.sum()),int(z["drop"][i,:j].sum()))
    return out


def later():
    check_snapshot(OUT/"end.sha256")
    meta = {(r["file"],int(r["id"])):r for r in read(OUT/"people.csv")
            if r["condition"]=="new" and int(r["eligible"])}
    rows = []
    for job in JOBS:
        name = token(*job)
        sides = {c:week_probability(name,c,meta) for c in ("new","reverse")}
        for i in range(Y["n"]):
            if (name,i) not in meta:
                continue
            r = meta[name,i]
            if r["offer"]=="0":
                continue
            row = {k:r[k] for k in ("file","id","group","cluster","old_order","first_offer")}
            row.update(initial_alt=1-float(r["probability"]),paired=int(all(i in s for s in sides.values())))
            for c in sides:
                row.update({c+"_"+k:v for k,v in zip(("tick","alt","engagement","prior_drops"),
                            sides[c].get(i,(-1,"","","")))})
            rows.append(row)
    csvout(OUT/"week2.csv",rows)
    rng = np.random.default_rng(404102)
    table = []
    for group in ("initial","replication","pooled"):
        for label in ("all","opened_old"):
            full = [r for r in rows if (group=="pooled" or group==r["group"])
                    and (label=="all" or r["old_order"]=="1")]
            subset = [r for r in full if r["paired"]]
            pairs = [{c:dict(cluster=r["cluster"],prob=r[c+"_alt"]) for c in sides} for r in subset]
            ci, = _intervals(pairs,[("reverse-new","prob")],rng)
            table.append(dict(group=group,subset=label,total=len(full),
                   new_offer=sum(r["new_tick"]>=0 for r in full),
                   reverse_offer=sum(r["reverse_tick"]>=0 for r in full),
                   initial_alt=np.mean([r["initial_alt"] for r in subset]),
                   new_alt=np.mean([r["new_alt"] for r in subset]),
                   reverse_alt=np.mean([r["reverse_alt"] for r in subset]),**ci))
    csvout(OUT/"week2_summary.csv",table)
    print(len(rows))


if __name__=="__main__":
    later()
