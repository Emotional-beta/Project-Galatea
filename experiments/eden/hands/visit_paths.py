"""004-E. Read-only breakdown of where recorded paths separated and meals changed."""
from visit_base import *
from visit_record import scenes
from visit_probe import field
from visit_kernel import WIDTH
from sensation import bodily_cost, H
from follow import Y,Days


def first(flag):
    i = np.flatnonzero(flag)
    return int(i[0]) if len(i) else -1


def key(r):
    return int(r["seed"]),r["arm"],int(r["id"])


def near(trace,meal,j,begin):
    both = {}
    for c in ("live","replay"):
        path = trace[c]
        if j<0:
            when = dose = low = immediate = -1
            cost = -1.
        else:
            # Keep clock and pending nutrition. A new bite registers two ticks later.
            when = first(np.isin(path[j:,5],(11,12)))
            if when>=0:
                when += j
                dose = float(path[when+2,12]) if when+2<SPAN else -1
                assert dose in (-1,4,28)
            else:
                dose = -1
            low = 10*int((path[j:j+DAY,6]<34).sum())
            immediate = float(path[j-1,6])
            curve = path[j:j+DAY,6:8].astype(float)
            curve[:,1] /= 100
            h = np.arange(0,DAY,H)
            # Shape the phase index the same way as sensation.bodily_cost.
            cost = float(bodily_cost(curve.reshape(-1,H,2),
                             begin-Y["days_start"]+j+h[:,None]).sum()/DAY)
        both.update({c+"_next":when+begin if when>=0 else -1,c+"_dose":dose,c+"_first_low":low,
                     c+"_before":immediate,c+"_first_cost":cost,
                     c+"_basket":int(meal[c][when]) if when>=0 else -1})
    assert both["live_before"]==both["replay_before"]
    return both


def directions(m):
    return ((m[:,0]>m[:,1]+1.e-12)&(m[:,3]>m[:,2]+1.e-12))


def process(job):
    names = {(key(r)):r for r in read(OUT/"people.csv")}
    name = token(*job)
    details = []
    for b in range(BLOCKS):
        begin = BEGIN+b*SPAN
        group,z = scenes(job,b,("child_trace","child_eat","child_raw_dir","child_mask",
                                "live_gaze","fixed_gaze","child_key","live_raw_dir"))
        idx = np.array([r["id"] for r in group])
        prior = folder("linked",b-1) if b else OLD/"natural"/"children"/"linked"
        e = Days.load(prior/"body"/name).y.energy[idx]
        trace = z["child_trace"][:,:OPEN]
        low = np.column_stack((e,trace[:,:-1,6]))<34
        seeing = z["child_key"][:,:OPEN]<9
        seen = z["live_gaze"][:,:OPEN]<9
        move = z["child_raw_dir"][:,:OPEN]
        walk = (move>=0)&(WIDTH[z["child_mask"][:,:OPEN]]>=2)
        sensitive = seeing & walk
        replaced = sensitive & (move!=trace[...,5])
        exposure = dict(low_ticks=low,low_seen=low&seen,low_seeing=low&seeing,
                        low_mutual=low&seen&seeing,low_ordinary=low&walk,
                        low_directed=low&np.isin(trace[...,5],[11,12,14,15]),
                        low_sleep=low&(trace[...,5]==13),
                        sensitive=sensitive,low_sensitive=sensitive&low,
                        replaced=replaced,low_replaced=replaced&low)
        with np.load(folder("replay",b)/"raw"/name) as f:
            tr,food = f["trace"][idx],f["eat"][idx]
        with np.load(folder("replay",b)/"window"/name) as f:
            view = f["key"][idx]
        data = readnp(period(b)/"probes"/name)
        eq(data["ids"],idx)
        a = field(data,"front")
        x,y = a["row"],a["j"]+1
        moving = z["child_raw_dir"][x,y]>=0
        see = a["received"]
        returned = a["returned"]
        options = WIDTH[z["child_mask"][x,y]]>=2
        relevant = dict(child_walk=see & moving,child_options=see & moving & options,
                        child_dist=see & (a["tv_child"]>1.e-12),
                        elder_walk=returned & (z["live_raw_dir"][x,y+1]>=0),
                        strict_mass=a["both_mass"] & directions(a["mass_child"]) &
                                    directions(a["mass_elder"]))
        for i,r in enumerate(group):
            row = names[key(r)]
            child,seen,elder,reply,ret = [int(row[k])-begin if int(row[k])>=0 else -1 for k in
                        ("first_child","first_input","first_elder","first_reply","first_return")]
            # A habit acquired at the window can affect a later encounter with
            # the old partner after closure. It cannot then reach this visitor.
            assert (0<=elder<OPEN)==bool(int(row["adjusted"]))
            late = elder>=OPEN
            if late:
                assert 0<=seen<OPEN and reply==ret==-1
                assert z["live_gaze"][i,elder]==z["fixed_gaze"][i,elder]==9
                elder = -1
            assert (ret>=0)==bool(int(row["feedback"]))
            if seen>=0:
                assert 0<=child<seen<OPEN
            if elder>=0:
                assert 0<=seen<=elder<OPEN
            if reply>=0:
                assert 0<=elder<reply<OPEN
            if ret>=0:
                assert 0<=reply<=ret<OPEN
            # Both visitors still visible at the first difference in input, at the
            # first changed step, or the change was between presence and absence.
            d = dict(r,late_elder=int(late))
            for k,vals in relevant.items():
                d[k] = int(vals[x==i].sum())
            for k,mask in exposure.items():
                d[k] = int(mask[i].sum())
            for which,stamp in (("input",seen),("elder",elder),("reply",reply),("return",ret)):
                if which in ("input","elder"):
                    left,right = z["live_gaze"],z["fixed_gaze"]
                else:
                    left,right = z["child_key"],view
                a0,a1 = (int(left[i,stamp]),int(right[i,stamp])) if stamp>=0 else (-1,-1)
                d[which+"_view"] = ("none" if stamp<0 else "same" if a0==a1 else
                                    "positions" if max(a0,a1)<9 else "presence")
                d[which+"_live"],d[which+"_other"] = a0,a1
                if which in ("input","reply") and stamp>=0:
                    assert a0!=a1
            for k in ("now","feedback_now","initiated","adjusted","feedback","eligible",
                      "strict","changed","returned","both_mass","elder_dist","received"):
                d[k] = int(row[k])
            d["delay_elder"] = (elder-child)*10 if elder>=0 else -1
            d["delay_return"] = (ret-elder)*10 if ret>=0 else -1
            d["delay_total"] = (ret-child)*10 if ret>=0 else -1
            d.update(near(dict(live=z["child_trace"][i],replay=tr[i]),
                          dict(live=z["child_eat"][i],replay=food[i]),ret,begin))
            d["matched_meals"] = int(d["live_next"]>=0 and d["replay_next"]>=0)
            assert not d["now"] or d["elder_view"] in ("positions","presence")
            assert not d["feedback_now"] or d["return_view"] in ("positions","presence")
            d["early_minutes"] = 10*(d["replay_next"]-d["live_next"]) if d["matched_meals"] else 0
            d["gain"] = float(row["replay_all_cost"])-float(row["live_all_cost"])
            if ret<0:
                assert d["gain"]==0
            details.append(d)
    return details


def summarize(rows):
    total = {}
    for k in ("eligible","received","child_walk","child_options","child_dist","changed","returned",
              "elder_walk","elder_dist","strict","both_mass","strict_mass","initiated","adjusted",
              "now","late_elder","feedback","feedback_now","matched_meals","low_ticks","low_seen","low_seeing",
              "low_mutual","low_ordinary","low_directed","low_sleep","sensitive","low_sensitive",
              "replaced","low_replaced"):
        total[k] = sum(r[k] for r in rows)
    for k in ("input","elder","reply","return"):
        for mode in ("same","presence","positions"):
            total[k+"_"+mode] = sum(r[k+"_view"]==mode for r in rows)
    for var,when in (("now","elder"),("feedback_now","return")):
        total[var+"_positions"] = sum(r[var] and r[when+"_view"]=="positions" for r in rows)
    for k in ("delay_elder","delay_return","delay_total"):
        taken = [r[k] for r in rows if r[k]>=0]
        total[k+"_median"] = float(np.median(taken)) if taken else -1
        total[k+"_min"] = min(taken) if taken else -1
    for which,subset in (("next",[r for r in rows if r["matched_meals"]]),
                         ("first",[r for r in rows if r["feedback"]])):
        values = [r["early_minutes"] if which=="next" else
                  r["replay_first_cost"]-r["live_first_cost"] for r in subset]
        for k,sign in (("better",1),("same",0),("worse",-1)):
            total[which+"_"+k] = sum(int(np.sign(x)==sign) for x in values)
    total["already_low"] = sum(r["feedback"] and r["live_before"]<34 for r in rows)
    return total


def run():
    check_snapshot(SCORED)
    rows = [r for part in run_jobs(process,JOBS,3) for r in part]
    assert len(set(map(key,rows)))==len(rows)==1152
    stats = [dict(group=g,**summarize([r for r in rows if g=="pooled" or r["group"]==g]))
             for g in ("initial","replication","pooled")]
    csvout(OUT/"path_details.csv",rows)
    csvout(OUT/"paths.csv",stats)
    for row in stats:
        print(row)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run()
