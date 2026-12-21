"""004-F descriptive follow-up. Locate opportunities lost after the loading tick.

Only the saved trajectory is followed. On each of the three unlocked ticks,
compare both immediate decisions up to the first bite that would differ.
There is no extrapolation of a changed body after that first bite.
"""
from copy import copy
from types import SimpleNamespace
from reach_base import *
from reach_life import scenes,Children,Plate
from reach_plate import aligned,Child,distance,AWAY
from visit_stats import denominator


def read_both(group,valid):
    # This read is made only on non-restocking ticks after a loading tick.
    # Neither the pre-drawn tape nor the body can advance in decide().
    original = group.p
    assert original.tick%24 and original._date==original.tick//DAY
    p = copy(original)
    p.__class__ = Child
    p.instrument = SimpleNamespace(loaded=group.day.loaded,kind=group.day.kind,
                                   close=distance(p.y.pos,group.day.site)<=1)
    draw = original.draws()
    shut,ds = p.decide(draw)
    def available():
        d,known,go = Child.orient(p)
        r = np.flatnonzero(valid)
        d[r,group.kind[r]] = 0
        known[r,group.kind[r]] = True
        return d,known,go
    p.orient = available
    opened,do = p.decide(draw)
    eating = valid & (opened==11+group.kind)
    assert not (valid & (shut==11+group.kind)).any()
    # Until the first bite, action AND walking direction must still match.
    assert not ((opened!=shut)&~eating).any()
    assert not ((do!=ds)&~eating&(shut>=14)).any()
    return opened,shut,eating


def opening(records,z,b):
    seed,arm = records[0]["seed"],records[0]["arm"]
    ids = np.array([r["id"] for r in records])
    g = Children(seed,arm,"linked",b,ids)
    plate = Plate(g,np.ones(len(ids),bool))
    first = np.zeros_like(z["other"])
    shut_act = np.full_like(first,-2)
    for j in range(OPEN):
        k,a = divmod(j,CYCLE)
        valid = z["allowed"][:,k] & (first[:,k]==0) & plate.hold & STAND[g.p.y.pos]
        if a and valid.any():
            opened,shut,take = read_both(g,valid)
            if a==1:
                eq(opened[valid],z["dish_open_read"][valid,k])
                eq(shut[valid],z["dish_closed_read"][valid,k])
            first[take,k] = a
            shut_act[take,k] = shut[take]
        plate.step(g,j,z["elder_sky"][:,j],z["chosen"][:,k])
        if a and valid.any():
            decision = np.where(plate.access[:,j],opened,shut)
            act = g.day.trace[:,j%DAY,5]
            assert (np.where(act<=10,-1,act)[valid]==decision[valid]).all()
    trace = np.concatenate([log["trace"] for log in g.logs],1)
    eq(trace,z["kid_trace"][:,:OPEN])
    eq(g.table_eat[:,:OPEN],z["kid_table_eat"][:,:OPEN])
    eq(plate.loaded[:,:OPEN],z["dish_loaded"][:,:OPEN])
    eq(plate.access[:,:OPEN],z["dish_access"][:,:OPEN])
    return first,shut_act


def compare(records,z,first,shut,probe):
    a = z["allowed"]
    turn = z["chosen"]
    visible = a & (z["other"]<AWAY)
    eq(visible,probe["visible"])
    flip = visible & (turn!=probe["swap_opening"])
    def without_child(layout):
        prob = np.take_along_axis(z["hide"],layout[...,None],axis=2)[...,0]
        return z["roll"]<prob
    absent = without_child(z["dish_picture"])
    masked_flip = visible & (absent!=without_child(z["dish_picture"]^2))
    diff = turn!=z["control"]
    blocked = ~aligned(z["dish_picture"])
    live = turn==blocked
    want = first>0
    here = visible & want
    eq(first==1,a & probe["would"])
    eq(a & probe["got"],want & live)
    found = z["kid_table_eat"][:,:OPEN].reshape(len(a),TRIES,CYCLE).argmax(2)
    eq(found[a],np.where(live,first,0)[a])
    # How much experience did this particular view have before the decision?
    seen = z["wheel0"].sum(-1)
    present = np.zeros_like(first,dtype=int)
    similar = present.copy()
    for k in range(TRIES):
        i = np.flatnonzero(a[:,k])
        h = (i,z["seat"][i,k],z["other"][i,k])
        x = z["dish_picture"][i,k]
        present[i,k] = seen[(*h,x)]
        similar[i,k] = seen[h].sum(-1)
        seen[(*h,x)] += 1
    eq(seen,z["wheel"].sum(-1))
    awake = visible & (z["kid_trace"][:,:OPEN:CYCLE,5]!=13)
    usable = ~np.isin(shut,[11,12])
    flags = dict(eligible=a,near=visible,both_awake=awake,
         new_seats=visible&(similar==0),seen_picture=visible&(present>0),
         would=want,would_near=here,would_away=want&~visible,
         would_awake=awake&want,would1=here&(first==1),would2=here&(first==2),would3=here&(first==3),
         would_blocked=here&blocked,would_aligned=here&~blocked,
         would_new_meal=here&usable,flip_good=flip&live,flip_bad=flip&~live,
         presence_change=visible&(turn!=absent),mask_flip=masked_flip,
         flip_only_here=flip&~masked_flip,flip_only_away=masked_flip&~flip,
         flip_both_same=flip&masked_flip&(turn==absent),flip_both_opposite=flip&masked_flip&(turn!=absent),
         flip_awake=awake&flip,flip_awake_good=awake&flip&live,
         flip_would_good=flip&here&live,flip_would_bad=flip&here&~live,
         turned=turn,turned_near=turn&visible,helped=turn&want&live,hindered=turn&want&~live,
         helped_near=turn&here&live,hindered_near=turn&here&~live,
         helped_away=turn&want&~visible&live,hindered_away=turn&want&~visible&~live,
         new_meal=turn&want&live&usable,missed_meal=turn&want&~live&usable,
         changed=diff,changed_open=diff&live,changed_shut=diff&~live,
         changed_usable=diff&probe["possible"],changed_would=diff&want,
         changed_gain=diff&want&live,changed_loss=diff&want&~live)
    rows = []
    for i,r in enumerate(records):
        row = dict(r,**{k:int(v[i].sum()) for k,v in flags.items()})
        for c,x in (("loose",turn),("neutral",diff)):
            at = np.flatnonzero(x[i]&want[i])
            k = int(at[0]) if len(at) else -1
            row["first_"+c] = int(r["begin"]+k*CYCLE+int(first[i,k])) if k>=0 else -1
            row["gain_"+c] = int(live[i,k]) if k>=0 else -1
        rows.append(row)
    return rows


KEYS = ["allowed","other","seat","chosen","control","wheel0","wheel","dish_picture","hide","roll",
        "dish_open_read","dish_closed_read","dish_loaded","dish_access","elder_sky",
        "kid_table_eat","kid_trace"]


def one(job):
    seed,arm,b = job
    name = token(seed,arm)
    records,z = scenes(seed,arm,b,KEYS)
    probe = readnp(period(b)/"probes"/name)
    eq(probe["ids"],[r["id"] for r in records])
    first,shut = opening(records,z,b)
    rows = compare(records,z,first,shut,probe)
    save(period(b)/"first_bites"/name,ids=probe["ids"],begin=probe["begin"],first=first,shut=shut)
    return rows


def run(workers=6):
    check_snapshot(SCORED)
    jobs = [(*job,b) for b in range(BLOCKS) for job in JOBS]
    rows = [r for batch in run_jobs(one,jobs,workers) for r in batch]
    expected = {(int(x["seed"]),x["arm"],int(x["id"])):x for x in read(OUT/"people.csv")}
    assert len(rows)==len(expected)==1152
    for r in rows:
        x = expected.pop((r["seed"],r["arm"],r["id"]))
        for k in ("first_loose","first_neutral","eligible","turned"):
            assert r[k]==int(x[k]),(r,k,x[k])
        assert r["helped"]==int(x["delivered"]) and r["helped_near"]==int(x["delivered_here"])
        assert r["near"]==int(x["visible"]) and r["changed"]==int(x["diff_neutral"])
        assert r["flip_good"]+r["flip_bad"]==int(x["flips"])
    keys = list(rows[0])
    labels = keys[keys.index("eligible"):keys.index("first_loose")]
    merged = []
    for sample in ("initial","replication","pooled"):
        part = [r for r in rows if sample=="pooled" or r["group"]==sample]
        total = {k:sum(r[k] for r in part) for k in labels}
        for c in ("loose","neutral"):
            for v,sign in enumerate(("against","for")):
                total[c+"_"+sign] = sum(r["gain_"+c]==v for r in part)
        merged.append(dict(group=sample,**denominator(part),**total))
    csvout(OUT/"path_details.csv",rows)
    csvout(OUT/"paths.csv",merged)
    print(merged[-1])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    run()
