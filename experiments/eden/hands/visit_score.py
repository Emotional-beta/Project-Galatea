"""Compare same-person trajectories, single-turn responses and physical outcomes."""
from visit_base import *
from visit_record import scenes
from visit_probe import events,Read,field
from visit_health import measure
from visit_kernel import CENTER,KID_KEY,projection,eligible_mask
from visit_stats import summarize

SENSE = ("key","raw_dir","mask","chance","u","h0","h")
MOTOR = ("pos","op","phase","drop","eat","trace","draw","prob","holding","full")


def raw_child(job,b,c,ids):
    name = token(*job)
    f = folder(c,b)
    out = dict(begin=BEGIN+b*SPAN)
    for keys,label in ((MOTOR,"raw"),(SENSE,"window")):
        with np.load(f/label/name,allow_pickle=False) as z:
            assert int(z["begin"])==out["begin"]
            eq(z["ids"][ids],ids)
            for k in keys:
                out[k] = z[k][ids]
    return out


def check_panel(a,c):
    """Independent ray test, ignoring marks and using only current positions."""
    eq(a["kid"],c["pos"])
    sky = projection(a["pos"],a["partner_pos"],a["side"][:,None],a["partner_side"][:,None])
    sky[:,OPEN:] = 9
    eq(a["sky"],sky)
    eq(a["gaze"],np.where((sky<9)&(a["trace"][...,5]!=13),KID_KEY[c["pos"]],9))
    eq(a["key"],np.where(a["old"]<9,a["old"],a["gaze"]))
    eq(a["pos"][:,1:],a["trace"][:,:-1,0])


def check_child(c,sky):
    eq(c["pos"][:,1:],c["trace"][:,:-1,0])
    eq(c["key"],np.where(CENTER[c["pos"]] & (c["trace"][...,5]!=13),sky,9))
    i,j = np.nonzero(c["raw_dir"]>=0)
    eq(eligible_mask(c["pos"][i,j],c["trace"][i,j,3:5],c["raw_dir"][i,j]),c["mask"][i,j])
    eq(c["h0"],0)


def first(mask):
    return np.where(mask.any(1),mask.argmax(1),SPAN)


def divergence(x,y,child):
    """First decision to diverge, not the accumulated mismatch of later positions."""
    op = "op" if child else "specific_op"
    j = first((x["trace"][...,5]!=y["trace"][...,5])|(x[op]!=y[op]))
    pre = np.arange(SPAN)<j[:,None]
    eq(x["trace"][pre],y["trace"][pre])
    eq(x["pos"][pre],y["pos"][pre])
    if child:
        eq(x["draw"],y["draw"])
        eq(x["u"],y["u"])
        eq(x["prob"][pre],y["prob"][pre])
    i = np.flatnonzero(j<SPAN)
    idx = i,j[i]
    eq(x["pos"][idx],y["pos"][idx])
    eq(x["raw_dir"][idx],y["raw_dir"][idx])
    eq(x["u"][idx],y["u"][idx])
    assert (x["raw_dir"][idx]>=0).all()
    if child:
        eq(x["mask"][idx],y["mask"][idx])
    assert (x["trace"][idx][:,0]!=y["trace"][idx][:,0]).all()
    eq(x["trace"][idx][:,1:5],y["trace"][idx][:,1:5])
    eq(x["trace"][idx][:,6:],y["trace"][idx][:,6:])
    # A view can affect an old count before it affects an actual movement.
    source = first(x["key"]!=y["key"])
    assert (source<=j).all()
    model = Read(x,child)
    action,prob = model.ask(i,j[i],y["key"][idx])
    current = np.zeros(len(j),bool)
    current[i] = action!=model.act[idx]
    return j,source,current


def elder_body(a,start):
    trace = a["trace"]
    hours = ((start+np.arange(1,SPAN+1)-12)/6+8)%24
    e = trace[...,6].astype(float)
    s = trace[...,7].astype(float)/100.
    v = (np.maximum(0.,34-e)/18)**2+(np.maximum(0.,e-84)/18)**2
    w = 4*np.maximum(0.,s-.42-.125*np.cos((hours-15)*np.pi/12))**2
    return dict(elder_cost=(v+w).mean(1),elder_low=10*(e<34).sum(1),
                elder_sleep=10*(trace[...,5]==13).sum(1))


def count(n,record,field_name=None):
    return np.bincount(record["row"],record[field_name] if field_name else None,
                       minlength=n).astype(int)


def absolute(start,t):
    return int(start)+int(t) if t<SPAN else -1


def comparisons(z,actual,blind,replay,records):
    n = len(records)
    a,b = field(z,"live"),field(z,"fixed")
    eq(a["h0"],b["h0"])
    check_panel(a,actual)
    check_panel(b,blind)
    for c,sky in ((actual,a["sky"]),(blind,np.full_like(a["sky"],9)),(replay,b["sky"])):
        check_child(c,sky)
    for k in SENSE+MOTOR:
        eq(actual[k],z["child_"+k],err_msg=k)
    # Also verify alternative paths against their own online states and draws.
    Read(b)
    Read(replay,True)
    child_t,child_source,_ = divergence(actual,blind,True)
    adult_t,adult_source,adult_now = divergence(a,b,False)
    reply_t,reply_source,reply_now = divergence(actual,replay,True)
    assert ((child_t<adult_source)|(adult_source==SPAN)).all()
    assert ((adult_t<reply_source)|(reply_source==SPAN)).all()
    assert ((reply_t<OPEN)|(reply_t==SPAN)).all()
    eq(blind["h"],0)
    for k in ("trace","pos","op","prob","phase","eat","mask","key","chance"):
        idx = adult_t==SPAN
        eq(actual[k][idx],replay[k][idx])
    front,back = events(z)
    tally = {k:count(n,front,k) for k in ("received","changed","returned","strict",
                                          "both_mass","broad","elder_dist")}
    tally.update(eligible=count(n,front),reverse=count(n,back),
                 reverse_received=count(n,back,"received"),reverse_shift=count(n,back,"shift"),
                 both=((a["gaze"]<9)&(actual["key"]<9)).sum(1),
                 child_saw=(actual["key"]<9).sum(1),elder_saw=(a["gaze"]<9).sum(1),
                 child_replay_saw=(replay["key"]<9).sum(1),elder_fixed_saw=(b["gaze"]<9).sum(1))
    start = int(actual["begin"])
    health = {key:measure(c,np.arange(n)) for key,c in
              (("live",actual),("replay",replay),("blind",blind))}
    for key,adult in (("live",a),("replay",b)):
        cost = elder_body(adult,start)
        for i,r in enumerate(health[key]):
            r.update({k:float(v[i]) for k,v in cost.items()})
    data = []
    for i,meta in enumerate(records):
        row = dict(meta,**{k:int(v[i]) for k,v in tally.items()})
        row.update(initiated=int(child_t[i]<OPEN),adjusted=int(adult_t[i]<OPEN),
                   now=int(adult_now[i] and adult_t[i]<OPEN),feedback=int(reply_t[i]<OPEN),
                   feedback_now=int(reply_now[i] and reply_t[i]<OPEN),
                   first_seen=absolute(start,child_source[i]),
                   first_child=absolute(start,child_t[i]),
                   first_input=absolute(start,adult_source[i]),
                   first_elder=absolute(start,adult_t[i]),
                   first_reply=absolute(start,reply_source[i]),
                   first_return=absolute(start,reply_t[i]))
        for label,rows in health.items():
            row.update({label+"_"+k:v for k,v in rows[i].items()})
        data.append(row)
    return data,front,back


def score_job(job):
    rows = []
    for block in range(BLOCKS):
        records,z = scenes(job,block)
        ids = np.array([r["id"] for r in records])
        active,blind,replay = (raw_child(job,block,c,ids) for c in ("linked","blind","replay"))
        data,front,back = comparisons(z,active,blind,replay,records)
        rows.extend(data)
        arrays = {pre+"_"+k:v for pre,rec in (("front",front),("back",back)) for k,v in rec.items()}
        save(period(block)/"probes"/token(*job),ids=ids,begin=BEGIN+block*SPAN,**arrays)
    return rows


def run(workers=5):
    for path in (PLAN,CODE,BASELINE,ADULT,RECORDED):
        check_snapshot(path)
    if SCORED.exists():
        check_snapshot(SCORED)
        return
    rows = [r for group in run_jobs(score_job,JOBS,workers) for r in group]
    assert len(rows)==len({(r["seed"],r["arm"],r["id"]) for r in rows})==1152
    assert sum(r["original"] for r in rows)==384
    totals,rates,effects,gates = summarize(rows)
    files = [RECORDED]+[period(b)/"probes"/token(*job) for b in range(BLOCKS) for job in JOBS]
    for k,v in (("people",rows),("opportunities",totals),("rates",rates),
                ("effects",effects),("gates",gates)):
        f = OUT/(k+".csv")
        files.append(f)
        csvout(f,v)
    snapshot(SCORED,files)
    check_snapshot(SCORED)
    for r in gates:
        print(r)
