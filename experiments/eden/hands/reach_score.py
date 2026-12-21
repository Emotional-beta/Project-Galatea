"""004-F. Scores fixed before exposure. One vote per child history."""
from reach_base import *
from reach_life import scenes
from reach_plate import AWAY, SLOT, aligned, differences
from reach_health import measure, paired, bootstrap
from visit_stats import denominator
from visit_kernel import projection,KID_KEY,CENTER
from room import CFG as ROOM
from workshop import CFG as WORK


def rows_for(seed,arm,b,c,ids):
    name = token(seed,arm)
    root = folder(c,b)
    d = {"begin":BEGIN+SPAN*b}
    for part,keys in (("raw",("trace","op","phase","drop","full","eat","table_eat","pos","draw")),
                      ("window",("h0","u","key")),
                      ("plate",("command","loaded","access","picture","kind","fertile","scheduled",
                                "open_read","closed_read"))):
        with np.load(root/part/name) as f:
            eq(f["ids"][ids],ids)
            assert f["begin"]==d["begin"]
            for k in keys:
                d[k] = f[k][ids]
    return d


def proof(z):
    """Reconstruct the two conditional tables and the marginal law independently."""
    n = len(z["ids"])
    good = z["allowed"]
    now = z["wheel0"].copy()
    before = np.zeros((n,TRIES,4,2),"i4")
    unseen = np.zeros_like(before)
    for k in range(TRIES):
        i = np.flatnonzero(good[:,k])
        a,c = z["seat"][i,k],z["other"][i,k]
        before[i,k] = now[i,a,c]
        unseen[i,k] = now[i,a,AWAY]
        now[i,a,c,z["dish_picture"][i,k],z["chosen"][i,k].astype(int)] += 1
    eq(now,z["wheel"])
    i,k = np.nonzero(good)
    eq(z["seat"][i,k],SLOT[z["elder_sky"][i,k*CYCLE]])
    eq(z["other"][i,k],np.minimum(z["elder_gaze"][i,k*CYCLE],AWAY))
    assert z["dish_loaded"][i,k*CYCLE].all() and z["empty"][i,k].all()
    assert z["elder_free"][i,k*CYCLE].all()
    for h,old,name in ((before,"pre","q"),(unseen,"alone","hide")):
        prior = z[old][i,k]
        neutral = 1/(1+np.exp(-4.15*z["level"][i,k]))/5
        w = ROOM["condition_weight"]
        base = (1-w)*neutral+w*(6*neutral+prior[:,4])/(6+prior.sum(1))
        if name=="q":
            np.testing.assert_allclose(z["base"][i,k],base,atol=1.e-14,rtol=0)
        v = h[i,k]
        a,m = WORK["habit_weight"],WORK["prior_moves"]
        q = (1-a)*base[:,None]+a*(m*base[:,None]+v[...,1])/(m+v.sum(-1))
        np.testing.assert_allclose(q,z[name][i,k],atol=1.e-14,rtol=0)
        assert ((q>0)&(q<1)).all()
        eq(z[name][~good],0)
    eq(z["q"][good & (z["other"]==AWAY)],z["hide"][good & (z["other"]==AWAY)])
    return before


def audit_child(c,sky):
    t = c["trace"]
    eq(c["scheduled"],True)
    eq(c["key"],np.where((t[...,5]!=13)&CENTER[c["pos"]],sky,9))
    eq(c["pos"][:,1:],t[:,:-1,0])
    eq(c["access"][:,OPEN:],False)
    eq(c["loaded"][:,OPEN:],False)
    eq(c["table_eat"][:,OPEN:],False)
    k = c["kind"]
    meal = t[...,5]==11+k[:,None]
    s = t[np.arange(len(k)),:,8+k].astype(int)
    prior = s+meal
    dish = c["loaded"]
    eq(dish[:,:OPEN:CYCLE],prior[:,:OPEN:CYCLE]>=2)
    eq(c["access"][:,:OPEN:CYCLE],False)
    through = aligned(c["picture"]^c["command"].astype("i1"))
    for a in range(1,CYCLE):
        old = slice(a-1,OPEN,CYCLE)
        nxt = slice(a,OPEN,CYCLE)
        eq(dish[:,nxt],dish[:,old] & ~c["table_eat"][:,old] & (s[:,old]>=2))
        eq(c["access"][:,nxt],dish[:,nxt]&through)
    table = c["access"] & STAND[c["pos"]]
    eq(c["table_eat"],table & meal)
    assert not (dish & (prior<2)).any()
    tree = np.take_along_axis(t[...,10:12].astype(int),np.broadcast_to(k[:,None,None],(*s.shape,1)),axis=2)[...,0]
    eq(meal & ~c["table_eat"],meal & (c["pos"]==tree))
    eq(c["open_read"]!=-2,(dish & STAND[c["pos"]])[:,1:OPEN:CYCLE])
    eq(c["closed_read"]!=-2,c["open_read"]!=-2)
    eq(c["table_eat"][:,1:OPEN:CYCLE],
       (c["open_read"]==11+k[:,None])&through)


def initial_divergence(c,x):
    """The first different action must be a real bite through the opening."""
    eq(c["h0"],x["h0"])
    eq(c["picture"],x["picture"])
    eq(c["u"],x["u"])
    eq(c["draw"],x["draw"])
    change = (c["trace"][...,5]!=x["trace"][...,5])|(c["op"]!=x["op"])
    meal = c["table_eat"]!=x["table_eat"]
    def first(mask):
        return np.where(mask.any(1),mask.argmax(1),SPAN)
    j = first(change)
    eq(j,first(meal))
    assert ((j<OPEN)|(j==SPAN)).all()
    earlier = np.arange(SPAN)[None,:]<j[:,None]
    eq(c["trace"][earlier],x["trace"][earlier])
    eq(c["key"][earlier],x["key"][earlier])
    i = np.flatnonzero(j<OPEN)
    where = i,j[i]
    eq(c["pos"][where],x["pos"][where])
    assert (c["access"][where]!=x["access"][where]).all()
    return np.where(j<SPAN,int(c["begin"])+j,-1)


def derive(records,z,live,loose,neutral):
    past = proof(z)
    c = live
    n = len(records)
    for k in ("trace","pos","op","phase","drop","full","eat","table_eat","h0","key","u","draw"):
        eq(live[k],z["kid_"+k])
    eq(c["pos"],z["elder_kid"])
    eq(c["command"],z["chosen"])
    eq(neutral["command"],z["control"])
    eq(loose["command"],False)
    sky = projection(z["elder_pos"],z["elder_partner_pos"],z["elder_side"][:,None],z["elder_partner_side"][:,None])
    sky[:,OPEN:] = 9
    eq(sky,z["elder_sky"])
    eq(z["elder_gaze"],np.where((sky<9)&(z["elder_trace"][...,5]!=13),KID_KEY[c["pos"]],9))
    for kid in (live,loose,neutral):
        audit_child(kid,sky)
    loose_time = initial_divergence(c,loose)
    neutral_time = initial_divergence(c,neutral)
    pic = z["dish_picture"]
    u = z["roll"]
    q = z["q"]
    selection = (u[...,None]<q)
    chosen = z["chosen"]
    eligible = z["allowed"]
    visible = eligible & (z["other"]<AWAY)
    eq(chosen,np.take_along_axis(selection,pic[...,None],axis=2)[...,0])
    eq(z["control"],np.where(visible,u<q.mean(-1),chosen))
    assert not (chosen & ~eligible).any()
    assert (z["elder_trace"][:,:OPEN:CYCLE,5][chosen]==10).all()
    def swapped(bit):
        return np.take_along_axis(selection,(pic^bit)[...,None],axis=2)[...,0]
    flip = visible & (swapped(2)!=chosen)
    other = visible & (swapped(1)!=chosen)
    dq,dh,db = differences(q),differences(z["hide"]),differences(selection.astype(float))
    blocked = ~aligned(pic)
    moved = z["chosen"]^z["control"]
    eq(moved & ~visible,False)
    def period_any(x):
        return x[:,:OPEN].reshape(n,TRIES,CYCLE)[:,:,1:].any(2)
    got = period_any(c["table_eat"])
    eq(got.sum(1),c["table_eat"].sum(1))
    possible = period_any(c["loaded"] & STAND[c["pos"]] & (c["trace"][...,5]!=13))
    would = c["open_read"]==11+c["kind"][:,None]
    eq(would & (chosen==blocked),c["table_eat"][:,1:OPEN:CYCLE])
    assert not (got & (chosen!=blocked)).any()
    assert not (got & ~possible).any()
    alive = z["kid_trace"][:,:OPEN:CYCLE,5]!=13
    # This only labels the physical outcome after the decisions are frozen.
    tallies = dict(presentations=c["loaded"][:,:OPEN:CYCLE],eligible=eligible,
        visible=visible,awake=visible&alive,alone=eligible&~visible,turned=chosen,turned_here=chosen&visible,
        blocked=visible&blocked,aligned=visible&~blocked,turned_blocked=visible&blocked&chosen,
        turned_aligned=visible&~blocked&chosen,flips=flip,flips_plate=other,
        diff_neutral=moved,affected=possible&chosen,affected_neutral=possible&moved,
        old_only=visible&((u<z["base"])!=chosen),opened=chosen&blocked,withdrawn=chosen&~blocked,
        possible_open=possible&chosen&blocked,possible_lost=possible&chosen&~blocked,
        delivered=got&chosen&blocked,delivered_here=got&chosen&blocked&visible,
        delivered_self=got&~chosen&~blocked,immediate=would&blocked&chosen,
        immediate_lost=would&~blocked&chosen,immediate_here=would&blocked&chosen&visible,
        lost_here=would&~blocked&chosen&visible,want_here=would&visible,
        match_full=visible&(past.sum(-1)>0).all(-1),different=visible&(np.ptp(q,axis=-1)>1.e-12),
        willing=would,now_open=would&blocked&chosen&~np.isin(c["closed_read"],(11,12)),
        neutral_gain=would&moved&(chosen==blocked),neutral_loss=would&moved&(chosen!=blocked))
    # Log all readouts including no switch, not only successful occasions.
    facts = dict(visible=visible,swap_opening=swapped(2),swap_plate=swapped(1),
                 dp=dq,hidden=dh,db=db,would=would,possible=possible,got=got)
    measures = {label:measure(z0,np.arange(n)) for label,z0 in
                (("live",live),("loose",loose),("neutral",neutral))}
    data = []
    for i,r in enumerate(records):
        fields = {k:int(v[i].sum()) for k,v in tallies.items()}
        result = dict(r,**fields,kind=int(c["kind"][i]),fertile=int(c["fertile"][i]),
                      rich=int(c["kind"][i]==c["fertile"][i]),
                      first_loose=int(loose_time[i]),first_neutral=int(neutral_time[i]))
        def avg(x,mask=visible):
            return float(x[i,mask[i]].mean()) if mask[i].any() else 0.
        result.update(any_flip=int(flip[i].any()),p_off=avg((q[...,1]+q[...,2])/2),
                      p_on=avg((q[...,0]+q[...,3])/2),p_change=avg(dq),choice_change=avg(db),
                      hidden_change=avg(dh),specific=avg(dq-dh),
                      original_rate=avg(z["base"]),neutral_rate=avg(q.mean(-1)),
                      variation=avg(np.ptp(q,axis=-1)),
                      early=avg(dq,visible & (np.arange(TRIES)<TRIES//2)),
                      late=avg(dq,visible & (np.arange(TRIES)>=TRIES//2)),
                      first_net=fields["immediate"]-fields["immediate_lost"],
                      first_neutral_net=fields["neutral_gain"]-fields["neutral_loss"])
        for label,health in measures.items():
            result.update({label+"_"+k:v for k,v in health[i].items()})
        assert result["live_all_table"]==result["delivered"]+result["delivered_self"]
        data.append(result)
    return data,facts


def batch(job):
    rows = []
    for b in range(BLOCKS):
        records,z = scenes(*job,b)
        ids = np.array([r["id"] for r in records])
        kids = [rows_for(*job,b,c,ids) for c in ("linked","loose","neutral")]
        data,answers = derive(records,z,*kids)
        rows.extend(data)
        save(period(b)/"probes"/token(*job),ids=ids,begin=BEGIN+b*SPAN,**answers)
    return rows


def summarize(rows):
    counts,rates,benefits,gates = [],[],[],[]
    keys = list(rows[0])
    totals = keys[keys.index("presentations"):keys.index("kind")]
    metrics = keys[keys.index("any_flip"):keys.index("live_all_basket")]
    for group in ("initial","replication","pooled"):
        sample = [v for v in rows if group=="pooled" or v["group"]==group]
        subgroups = [("all",sample),("window",[v for v in sample if v["visible"]]),
                     ("original",[v for v in sample if v["original"]]),
                     ("rich",[v for v in sample if v["rich"]]),("light",[v for v in sample if not v["rich"]])]
        if group=="pooled":
            subgroups += [("visit"+str(b+1),[v for v in sample if v["block"]==b]) for b in range(BLOCKS)]
        for sub,part in subgroups:
            if not part:
                continue
            labels = dict(group=group,subset=sub)
            basic = dict(labels,**denominator(part))
            total = dict(basic,**{k:sum(x[k] for x in part) for k in totals})
            for key in ("visible","flips","flips_plate","diff_neutral","affected","affected_neutral",
                        "delivered","immediate","immediate_lost","turned","blocked","aligned","match_full"):
                met = [v for v in part if v[key]>0]
                total[key+"_n"] = len(met)
                total[key+"_clusters"] = denominator(met)["clusters"]
            for comp in ("loose","neutral"):
                total[comp+"_diverged"] = sum(v["first_"+comp]>=0 for v in part)
                benefits.extend(paired(part,labels,comp))
            counts.append(total)
            values = np.array([[v[k] for k in metrics] for v in part])
            for k,(mean,lo,hi) in zip(metrics,bootstrap(part,values)):
                rates.append(dict(basic,metric=k,mean=mean,lo=lo,hi=hi))
        raw, = [x for x in counts if x["group"]==group and x["subset"]=="all"]
        mean = {r["metric"]:r for r in rates if r["group"]==group and r["subset"]=="all"}
        effect = {(r["comparison"],r["metric"]):r for r in benefits if r["group"]==group and r["subset"]=="all"}
        def sufficient(k):
            return raw[k+"_n"]>=48 and raw[k+"_clusters"]>=12
        response = sufficient("visible") and raw["flips_clusters"]>=3 and mean["any_flip"]["lo"]>0
        target = response and all(mean[k]["lo"]>0 for k in ("p_change","choice_change","specific"))
        effects = dict(opportunity=sufficient("visible"),response=response,target=target,
                       transmission=sufficient("affected"),adjustment=sufficient("diff_neutral"))
        for comp in ("loose","neutral"):
            enough = effects["transmission"] and (comp=="loose" or effects["adjustment"])
            effects[comp+"_item"] = enough and effect[comp,"open_table"]["lo"]>0
            effects[comp+"_body"] = enough and effect[comp,"all_cost"]["lo"]>0
        effects["selective_help"] = effects["target"] and effects["neutral_item"]
        if group=="pooled":
            effects = {k:all(g[k] for g in gates) for k in effects}
        gates.append(dict(group=group,**denominator(sample),**{k:int(v) for k,v in effects.items()}))
    return counts,rates,benefits,gates


def score(workers):
    for f in (PLAN,CODE,LIVED):
        check_snapshot(f)
    if SCORED.exists():
        check_snapshot(SCORED)
        return
    rows = [r for part in run_jobs(batch,JOBS,workers) for r in part]
    assert len(rows)==len({(r["seed"],r["arm"],r["id"]) for r in rows})==1152
    counts,rates,effects,gates = summarize(rows)
    files = [LIVED,*(period(b)/"probes"/token(*job) for job in JOBS for b in range(BLOCKS))]
    for name,d in (("opportunities",counts),("people",rows),("responses",rates),("effects",effects),
                   ("gates",gates)):
        csvout(OUT/(name+".csv"),d)
        files.append(OUT/(name+".csv"))
    snapshot(SCORED,files)
    check_snapshot(SCORED)
    for r in gates:
        print(r,flush=True)
