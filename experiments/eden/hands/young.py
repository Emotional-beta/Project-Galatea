"""004-A. Freeze the test code before letting anyone see the device."""
from meeting import (Y, OUT, ROOT, np, T1,T2,T3,LOCK,ASSIGN,check_snapshot,read,token,
                     snapshot,digest,run_jobs,DAY,csvout,save)
from sight import W, observe, recall, coverage, roster, column, environment
from apprentice import Days, Test
from g_life import readnp
from pathlib import Path
import argparse

BIRTH = OUT/"birth"
NAT = OUT/"natural"/"children"
OBS = OUT/"observation"
BRANCH = OUT/"test"
CODE = OUT/"implementation.sha256"
eq = np.testing.assert_array_equal


def plan():
    check_snapshot(LOCK)
    if not CODE.exists():
        files = [ROOT/k for k in ("young.py","sight.py","apprentice.py","young_score.py",
                                  "test_young.py","device.py")]
        snapshot(CODE,files+[LOCK,OUT/"elders.csv"]+[BIRTH/f"audit-{s}.csv" for s in Y["seeds"]])
    check_snapshot(CODE)


def checkpoint(p,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    p.save(path)
    q = Days.load(path)
    for obj,obj2 in ((p,q),(p.y,q.y)):
        for k,v in vars(obj).items():
            if isinstance(v,np.ndarray) and k!="_random":
                eq(v,getattr(obj2,k),err_msg=k)
    return digest(path)


def watch(job):
    seed,arm = job
    name = token(seed,arm)
    source = BIRTH/("days-"+name)
    audit, = [r for r in read(BIRTH/f"audit-{seed}.csv") if r["arm"]==arm]
    assert digest(source)==audit["sha256"]
    p = Days.load(source)
    eq(p.ids,np.arange(Y["n"]))
    eq(p.y.at,96000)
    assert p.seed==seed and p.arm==arm and p.tick==0 and (p.seen>0).all()
    with np.load(BIRTH/("log-"+name)) as z:
        a = z["last"][:,:,5]
        picked,placed,pushed = [(mask.sum(1)) for mask in (a==9,a==4,(a>=5)&(a<=8))]
    assert (picked>0).all() and (placed>0).all()
    initial = p.y.pos.copy()
    past = p.run(T1-Y["days_start"])
    assert p.alive.all()
    pre = checkpoint(p,NAT/"before"/name)
    rows = roster(seed)
    view = environment(rows)
    # All four conditions share this path exactly. Before contact, no action reads sight.
    start = p.y.pos.copy()
    trace = p.run(T2-T1)
    pos = np.column_stack((start,trace[:,:W-1,0])).astype(int)
    sleep = trace[:,:,5]==13
    assert p.alive.all() and p.tick+Y["days_start"]==T2
    eq(p.y.at,96000+p.tick*600)
    test_hash = checkpoint(p,NAT/"morning"/name)
    masks = coverage(view,pos,sleep)
    save(NAT/"trace"/name,ids=p.ids,initial=initial,pre=past,watch=trace,pos=pos,
         picked=picked,placed=placed,pushed=pushed,**masks)
    save(OBS/"projection"/name,ids=p.ids,begin=T1,**view)
    pages_hash = {}
    for c in Y["groups"]:
        pages = observe(view,pos,sleep,column(rows,"site"),column(rows,"wheel_x"),c)
        freq,counts = recall(pages)
        if c in ("solo","fruit"):
            assert not counts.any()
        if c=="solo":
            assert not (pages["tick"]>=0).any()
        save(OBS/c/name,ids=p.ids,tick=T2,body_hash=test_hash,pages=pages)
        pages_hash[c] = digest(OBS/c/name)
    return [dict(**r,arm=arm,pre=pre,morning=test_hash,**{c+"_hash":h for c,h in pages_hash.items()},
                 picked=picked[i],placed=placed[i],pushed=pushed[i],
                 **{k:int(v[i]) for k,v in masks.items()}) for i,r in enumerate(rows)]


def gate(rows):
    ok = True
    for group in ("initial","replication"):
        subset = [r for r in rows if r["group"]==group and int(r["opportunity"])]
        families = len(set(r["cluster"] for r in subset))
        print(group,len(subset),families,flush=True)
        ok &= len(subset)>=Y["min_opportunities"] and families>=Y["min_clusters"]
    return ok


def measure(r,arm,c,loc,i,t):
    starts = np.flatnonzero((t.phase[i]==0)&(t.op[i]>=0))
    offers = np.flatnonzero(t.phase[i]==0)
    drops = np.flatnonzero(t.drop[i])
    first = int(starts[0]) if len(starts) else -1
    rule = int(r["rule"])
    tried = first>=0
    elapsed = int(drops[0]+1-first) if len(drops) else 0
    q = t.prob[i,offers[0]] if len(offers) else None
    return dict(**{k:r[k] for k in ("group","seed","id","cluster","elder_seed","elder_arm","elder_id",
                                    "kind","rule","site","wheel_x","opportunity","left","saw_arrival",
                                    "saw_contact","clear_count","complete_count","demonstration","observed_ticks")},
                arm=arm,condition=c,location=loc,exposed=r[c],test_site=t.site[i],
                start_distance=t.d[i,0],near=int((t.d[i]<=1).any()),offer=int(len(offers)>0),
                tried=int(tried),correct=int(tried and t.op[i,first]==rule),
                success=int(tried and first+1<DAY and t.drop[i,first+1]),ever=int(len(drops)>0),
                ate=int(t.eat[i].any()),attempts=len(starts),
                attempts_to_drop=int((starts<drops[0]).sum()) if elapsed else "",
                minutes_to_drop=10*elapsed if elapsed else "",burn_to_drop=.5*elapsed if elapsed else "",
                first_prob=q[rule] if q is not None else "",other_prob=q[2] if q is not None else "",
                first_conditional=q[rule]/q[:2].sum() if q is not None else "",
                offer_tick=T2+offers[0] if len(offers) else "",
                first_tick=T2+first if tried else "",first_op=t.op[i,first] if tried else "",
                drop_tick=T2+drops[0] if elapsed else "",wait_minutes=10*first if tried else "",
                food_predictions=t.other[i].sum(),min_energy=t.trace[i,:,6].min())


def test(job):
    seed,arm = job
    name = token(seed,arm)
    rows = sorted((r for r in read(OUT/"coverage.csv") if int(r["seed"])==seed and r["arm"]==arm),
                  key=lambda r:int(r["id"]))
    src = NAT/"morning"/name
    assert digest(src)==rows[0]["morning"]
    result = []
    for loc in Y["locations"]:
        site = column(rows,"site")
        if loc=="moved":
            site = 24-site
        for c in Y["groups"]:
            p = Days.load(src)
            assert p.tick+Y["days_start"]==T2
            path = OBS/c/name
            assert digest(path)==rows[0][c+"_hash"]
            eyes = readnp(path)
            eq(eyes["ids"],p.ids)
            assert eyes["tick"]==T2 and eyes["body_hash"]==rows[0]["morning"]
            t = Test(p,site,column(rows,"kind"),column(rows,"rule"),eyes["pages"]).run(p)
            if c=="solo":
                base = t
            # Exposure may change action from the first eligible draw only.
            eq(t.phase.max(1)>=0,base.phase.max(1)>=0)
            eq((t.phase>=0).argmax(1),(base.phase>=0).argmax(1))
            eq(t.draw,base.draw)
            eq((t.d<=1).any(1),(base.d<=1).any(1))
            uninformative = ~t.other.any((1,2,3))
            eq(t.trace[uninformative],base.trace[uninformative])
            eq(t.op[uninformative],base.op[uninformative])
            eq(t.prob[uninformative],base.prob[uninformative])
            assert p.tick+Y["days_start"]==T3
            folder = BRANCH/loc/c
            h = checkpoint(p,folder/"body"/name)
            save(folder/"tool"/name,ids=p.ids,tick=T3,local_tick=p.tick,body_hash=h,
                 observation_hash=digest(path),**t.state())
            save(folder/"raw"/name,ids=p.ids,begin=T2,**t.raw())
            result.extend(measure(r,arm,c,loc,i,t) for i,r in enumerate(rows))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=["plan","watch","test"])
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    if args.stage=="plan":
        plan()
        return
    check_snapshot(LOCK)
    check_snapshot(CODE)
    jobs = [(s,a) for s in Y["seeds"] for a in Y["arms"]]
    if args.stage=="watch":
        rows = sum(run_jobs(watch,jobs,args.workers),[])
        csvout(OUT/"coverage.csv",rows)
        if not gate(rows):
            raise SystemExit("Insufficient observation. Stop at morning.")
    else:
        if not gate(read(OUT/"coverage.csv")):
            raise SystemExit("Insufficient observation. Stop at morning.")
        csvout(OUT/"people.csv",sum(run_jobs(test,jobs,args.workers),[]))


if __name__=="__main__":
    main()
