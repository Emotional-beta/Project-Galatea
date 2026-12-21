"""004-G. Reconstruct visibility and physical accounting, then score held-out lesions."""
from canopy_base import (BEGIN, BLOCKS, CODE, COMMON, CONDS, CYCLE, DAY, Days, JOBS, NATURAL,
                         OUT, SHADE, SITES, SPAN, Y, csvout, digest, eq, file_plan, folder,
                         np, previous, read, readnp, roster, run_jobs, token)
from canopy_choice import A, B, BASKET, FREE, LEFT, LIVE, NAP, OTHER, RIGHT
import canopy_elders
from canopy_net import empty, G, H
from canopy_score import bootstrap
from canopy_sense import NAMES
from neighbor_eye import following, unpack, visible
from neighbor_life import LagTape, restore
from visit_stats import denominator
from yard_b import distance


PARTS = ("body","tool","raw","predict","window","social","view","net","light")
T = np.arange(SPAN)


def body(start,p,z,light):
    t,pos = z["trace"],z["pos"]
    assert t.shape==(len(p.ids),SPAN,16) and np.isfinite(t).all()
    eq(pos[:,0],start.y.pos)
    eq(pos[:,1:],t[:,:-1,0])
    eq(t[:,-1,0],p.y.pos)
    eq(t[:,-1,1:3],p.y.obj)
    eq(t[:,-1,3:5],p.y.bin)
    eq(z["holding"][:,0],(start.y.obj<0).any(1))
    eq(z["holding"][:,1:],(t[:,:-1,1:3]<0).any(2))
    assert (t[...,6]>0).all() and (t[...,15]==1).all()
    act = t[...,5]
    nap = act==13
    awake = np.column_stack((~start.asleep,~nap[:,:-1]))
    eq(light["awake"],awake)
    eq(p.asleep,nap[:,-1])
    eq(p.sleep_onset,start.sleep_onset+(awake&nap).sum(1))
    pressure = np.column_stack((start.s,t[:,:-1,7].astype(float)/100))
    after = np.where(nap,pressure*np.exp(-1/(6*p.sleep_tau)),
                     1-(1-pressure)*np.exp(-1/(6*16)))
    np.testing.assert_allclose(t[...,7],100*after,atol=8e-6,rtol=0)
    eq(t[:,-1,7],(100*p.s).astype("f4"))

    ate = (act==11)|(act==12)
    item = np.where(ate,act-11,-1).astype(int)
    eq(light["fertile"],p.first)
    doses = np.where(ate,np.where(item==p.first[:,None],28,4),0)
    due = np.concatenate((start.calories,doses),axis=1)
    eq(t[...,12],due[:,:SPAN])
    eq(p.calories,due[:,SPAN:])
    eq(p.pending,item[:,-2:])
    tasted = np.column_stack((start.pending,item[:,:-2]))
    eq(p.count,start.count+(tasted[...,None]==[0,1]).sum(1))
    eq(t[:,0,13:15],start.belief.astype("f4"))
    energy = np.column_stack((start.y.energy,t[:,:-1,6]))
    eq(t[...,6],np.minimum(96,energy+t[...,12]-p.burn))
    eq(t[:,-1,6],p.y.energy)
    eq(p.y.diet,start.y.diet+ate.sum(1))
    eq(p.totalgain,start.totalgain+t[...,12].sum(1))
    eq(p.spent,start.spent+SPAN*p.burn)
    eq(p.spill,start.spill+np.maximum(0,energy+t[...,12]-p.burn-96).sum(1))
    before = np.concatenate((start.stock[:,None,:],t[:,:-1,8:10]),axis=1)
    before = np.minimum(3,before+((start.tick+T)%CYCLE==0)[None,:,None])
    eq(before-t[...,8:10],item[...,None]==[0,1])
    eq(t[:,-1,8:10],p.stock)
    eq(t[...,10:12],SITES[light["truth"][...,None]^np.arange(2)])
    eq(t[:,-1,10:12],p.tree)
    eq(ate&~z["eat"],((pos[...,None]==t[...,10:12])&(item[...,None]==[0,1])).any(2))
    return before


def tool(old,new,z,before):
    for key in ("kind","rule","site","hide","observation_hash"):
        eq(old[key],new[key])
    full,op,phase,drop = (z[k] for k in ("full","op","phase","drop"))
    kind = old["kind"]
    eq(z["d"],distance(z["pos"],old["site"][:,None]))
    eq(z["eat"],full&(z["d"]<=1)&(z["trace"][...,5]==11+kind[:,None]))
    eq(full[:,0],old["loaded"])
    loaded = (full&~z["eat"])|drop
    eq(full[:,1:],loaded[:,:-1])
    eq(new["loaded"],loaded[:,-1])
    used = op>=0
    assert not (used&(full|z["holding"]|(z["d"]>1)|(z["trace"][...,5]!=10))).any()
    start = used&(phase==0)
    pending = np.column_stack((old["last"],np.where(start,op,-1)[:,:-1]))
    eq(phase==1,(pending>=0)&(phase>=0))
    rule = old["rule"][:,None]
    eq(drop,(pending==rule)&(op==1-rule))
    eq(new["last"],np.where(start[:,-1],op[:,-1],-1))
    available = before.copy()
    available[np.arange(len(kind)),:,kind] -= full
    assert (available>=0).all()
    assert (available[np.arange(len(kind)),:,kind][used]>0).all()
    return available


def choices(c,z,light,meta,available):
    pos,t = z["pos"],z["trace"]
    for k in ("dark","mirror"):
        eq(light[k],meta[k])
    eq(light["truth"],meta["separate" if c=="separate" else "alloc"].repeat(CYCLE,axis=1))
    who = meta["partner"].repeat(DAY,axis=1)
    eq(light["partner"],who)
    there = pos[who,T]
    see = light["awake"]&visible(pos)&visible(there)&(c!="screen")
    eq(light["actor"],np.where(see,there,-1))
    eq(light["mark"],np.where(see,meta["marks"][who],-1))
    reveal = (T%CYCLE>=SHADE)|np.isin(pos,SITES)|(available<=0).any(2)
    opened = np.maximum.accumulate(reveal.reshape(-1,CYCLE),axis=1).reshape(pos.shape)
    dim = meta["dark"][:,None]&~opened
    eq(light["dim"],dim)
    for k in ("prob","blind","now"):
        q = light[k]
        assert q.shape==pos.shape and ((q>=0)&(q<=1)).all()
        eq(q[~light["awake"]],.5)
    opts = light["opts"]
    assert opts.shape==(*pos.shape,6) and np.isin(opts[dim],[FREE,LEFT,RIGHT,NAP,BASKET]).all()
    eq(opts[~dim],OTHER)
    possible = np.isin(opts[...,[A,B]],[LEFT,RIGHT]).any(2)
    ordinal = possible.reshape(-1,CYCLE).cumsum(1).reshape(pos.shape)
    eq(light["first"],possible&(ordinal==1))
    assert (opts[~possible]==opts[~possible,:1]).all()
    choice = opts[...,LIVE]
    act = t[...,5]
    eq(dim&(act==13),choice==NAP)
    eq(dim&z["eat"],choice==BASKET)
    eq(dim&(act<=10),choice==FREE)
    walking = (choice==LEFT)|(choice==RIGHT)
    eq(dim&np.isin(act,[14,15]),walking)
    eq(t[...,0][walking],SITES[choice[walking]])
    eq(act[walking],14+(choice[walking]^light["truth"][walking]))
    return see


def social(old,new,view,meta,light,begin):
    assert old["tick"]==begin and new["tick"]==begin+SPAN
    for k in ("ids","marks","pairs","phase"):
        eq(old[k],meta[k])
        eq(new[k],old[k])
    actor = light["actor"]
    both = (actor>=0)&(following(actor,-1)>=0)&(T%DAY!=DAY-1)
    eq(view["both"],both)
    eq(view["actor"],actor)
    eq(view["mark"],light["mark"])
    eq(view["scene"],np.broadcast_to(T%DAY//36,actor.shape))
    move = np.where(both&(actor//5==2),actor!=following(actor),-1)
    eq(view["move"],move)
    eq(view["fruit"],-1)
    for k,v in unpack(old,"fruit").items():
        eq(new["fruit_"+k],v)
    a,b = unpack(old,"move"),unpack(new,"move")
    counts = a["counts"].copy()
    i,j = np.nonzero(move>=0)
    np.add.at(counts,(i,view["mark"][i,j],move[i,j]),1)
    eq(b["counts"],counts)
    eq(b["head"],(a["head"]+(move>=0).sum(1))%b["pages"].shape[1])
    for k in ("fruit","move"):
        assert (view[k+"_recall"]<begin+T).all()
        assert (new[k+"_pages"]["tick"]<begin+SPAN).all()
    return len(i)


def network(net,prior,light,see,b):
    awake = light["awake"]
    seen = np.broadcast_to(awake.sum(1)[:,None],(len(awake),G)).copy()
    seen[:,4:6] = see.sum(1)[:,None]
    seen[:,6] = (awake&~light["dim"]).sum(1)
    eq(net["nobs"],seen)
    eq(net["count"],prior["count"]+seen)
    for k in ("w","v","trace","count"):
        assert net[k].shape==prior[k].shape and np.isfinite(net[k]).all()
    for k,shape in (("loss",seen.shape),("penalty",(*seen.shape,H)),("lesion",(*seen.shape,G))):
        assert net[k].shape==shape and np.isfinite(net[k]).all()
        eq(net[k][seen==0],0)
    assert (net["loss"]>=0).all()
    if b<2:
        eq(net["rank"],np.argsort(-net["penalty"],axis=2,kind="stable")[:,:,:4])
        eq(net["lesion"],0)
    else:
        eq(net["rank"],prior["rank"])


def child(row):
    seed,arm = int(row["seed"]),row["arm"]
    c,b,name = row["condition"],int(row["block"]),row["file"]
    src = c if c in NATURAL else "linked"
    assert token(seed,arm)==name and row["source"]==src
    begin = BEGIN+b*SPAN
    end = begin+SPAN
    old,root = previous(c,b),folder(c,b)
    assert row["code"]==digest(CODE)
    for k in PARTS:
        assert row[k+"_hash"]==digest(root/k/name),(name,b,c,k)
    for k in ("body","tool","social","net"):
        assert row["previous_"+k]==(digest(old/k/name) if b or k!="net" else "")
    meta = readnp(file_plan(seed,b))
    assert meta["begin"]==begin
    start,p = (Days.load(path/"body"/name) for path in (old,root))
    before,after = (readnp(path/"tool"/name) for path in (old,root))
    for state,dev,tick,h in ((start,before,begin,row["previous_body"]),(p,after,end,row["body_hash"])):
        assert (state.seed,state.arm)==(seed,arm) and state.alive.all()
        assert state.shift==0 and state.burn==.5 and state.stride==8 and state.mode=="steady"
        assert state.tick+Y["days_start"]==tick==dev["tick"] and dev["local_tick"]==state.tick
        assert dev["body_hash"]==h
        eq(state.ids,meta["ids"])
        eq(dev["ids"],state.ids)
        eq(state.y.at,31027200+(tick-BEGIN)*600)
    eq(p.first,start.first)
    assert int(row["n"])==len(p.ids)==128 and int(row["tick"])==end and int(row["age"])==p.y.at[0]
    assert row["sight_hash"]==after["observation_hash"]==digest(COMMON/src/name)
    restore(p,after,readnp(COMMON/src/name),src)
    LagTape(p,after,end,end)
    with np.load(root/"raw"/name) as raw:
        assert "table_eat" not in raw.files
        z = {k:raw[k] for k in ("ids","begin","pos","trace","holding","full","eat","op","phase","d","drop")}
    light,view,net = (readnp(root/k/name) for k in ("light","view","net"))
    for data in (z,light,view):
        assert data["begin"]==begin
        eq(data["ids"],p.ids)
    with np.load(root/"predict"/name) as pred:
        eq(pred["ids"],p.ids)
        assert pred["begin"]==begin
        paths = pred["rows"]
        assert len(paths)==int(row["paths"])
        assert ((paths["tick"]>=begin)&(paths["tick"]<end)).all()
    with np.load(old/"window"/name) as prev,np.load(root/"window"/name) as win:
        eq(win["ids"],p.ids)
        assert win["begin"]==prev["begin"]+SPAN==begin
        eq(win["key"],9)
        eq(win["h0"],prev["h"])
        eq(win["h"],win["h0"])
    stock = body(start,p,z,light)
    available = tool(before,after,z,stock)
    see = choices(c,z,light,meta,available)
    moves = social(readnp(old/"social"/name),readnp(root/"social"/name),view,meta,light,begin)
    prior = readnp(old/"net"/name) if b else empty(seed,p.ids)
    if b:
        eq(prior["ids"],p.ids)
        assert prior["tick"]==begin
    eq(net["ids"],p.ids)
    assert net["tick"]==end
    network(net,prior,light,see,b)
    dark = meta["dark"]
    if c in ("separate","screen"):
        with np.load(folder("linked",b)/"light"/name) as linked:
            for k in ("dark","mirror","partner","truth","fertile"):
                eq(light[k][dark],linked[k][dark])
    if c=="screen":
        with np.load(folder("linked",b)/"raw"/name) as linked:
            for k in ("pos","trace","op","full","eat","drop"):
                eq(z[k][~dark],linked[k][~dark])
    minimum = float(z["trace"][...,6].min())
    assert minimum==float(row["minimum"])
    assert int(row["loaded"])==after["loaded"].sum() and int(row["unfinished"])==(after["last"]>=0).sum()
    note = dict(file=name,seed=seed,arm=arm,condition=c,block=b,n=len(p.ids),tick=end,
                minimum=minimum,awake=int(light["awake"].sum()),visible=int(see.sum()),moves=moves,
                first=int(light["first"].sum()),basket=int(z["eat"].sum()),observations=int(net["nobs"].sum()))
    held = None
    if b>=2 and c=="linked":
        held = (np.flatnonzero(dark),net["nobs"][dark],net["lesion"][dark])
    return note,held


def specialization(results):
    """Average the two held-out periods per observed signal, then weight people equally."""
    by_period = {(note["seed"],note["arm"],note["block"]):held
                 for note,held in results if held is not None}
    rates = {}
    for seed,arm in JOBS:
        ids,n,x = by_period[seed,arm,2]
        other,m,y = by_period[seed,arm,3]
        eq(ids,other)
        assert (n+m>0).all()
        for i,rate in zip(ids,(x+y)/(n+m)[...,None]):
            rates[seed,arm,i] = rate
    rows = [r for r in roster() if r["dark"]]
    assert len(rows)==len(rates)==576
    matrix,tests,gates = [],[],[]
    for group in ("initial","replication","pooled"):
        sample = [r for r in rows if group=="pooled" or r["group"]==group]
        common = dict(group=group,**denominator(sample))
        values = np.stack([rates[r["seed"],r["arm"],r["id"]] for r in sample])
        # Each difference uses the same histories, before any neighborhood is drawn.
        main = ((0,4),(4,0))
        gaps = [values[:,g,g]-values[:,g,h] for g,h in main]
        data = np.column_stack((values.reshape(len(values),G*G),*gaps))
        intervals = list(bootstrap(sample,data,seed=404514))
        for g,target in enumerate(NAMES):
            for h,removed in enumerate(NAMES):
                mean,lo,hi = intervals[g*G+h]
                matrix.append(dict(common,target=target,removed=removed,mean=mean,lo=lo,hi=hi))
        flags = {}
        for j,(g,h) in enumerate(main):
            target = NAMES[g]
            for contrast,index in (("own",g*G+g),("other",g*G+h),("difference",G*G+j)):
                mean,lo,hi = intervals[index]
                tests.append(dict(common,target=target,other=NAMES[h],contrast=contrast,
                                  mean=mean,lo=lo,hi=hi))
                if contrast!="other":
                    flags[target+"_"+contrast] = int(lo>0)
        gates.append(dict(common,**flags,passed=int(all(flags.values()))))
    support = int(all(r["passed"] for r in gates if r["group"]!="pooled"))
    for r in gates:
        r["support"] = support
    return tests,matrix,gates


def audit(workers):
    if not __debug__:
        raise RuntimeError("Run with assertions")
    canopy_elders.check_chain(read(OUT/"elder_periods.csv"))
    rows = read(OUT/"child_periods.csv")
    expected = {(*job,b,c) for job in JOBS for b in range(BLOCKS) for c in CONDS}
    assert len(rows)==len(expected)==180
    assert {(int(r["seed"]),r["arm"],int(r["block"]),r["condition"]) for r in rows}==expected
    results = run_jobs(child,rows,workers)
    tests,matrix,gates = specialization(results)
    files = []
    for key,data in (("audit",[r for r,_ in results]),("specialization",tests),
                     ("specialization_matrix",matrix),("specialization_gates",gates)):
        path = OUT/(key+".csv")
        csvout(path,data)
        files.append(path)
    return files
