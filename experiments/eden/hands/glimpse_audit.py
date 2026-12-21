"""004-H. Check the complete inherited lives, new schedule and every physical transition."""
from glimpse_base import *
from canopy_audit import body,tool,social,network,PARTS,T
from canopy_choice import A,B,BASKET,FREE,LEFT,LIVE,NAP,OTHER,RIGHT
from neighbor_life import LagTape,restore
from neighbor_eye import visible
from visit_health import measure
import glimpse_elders


def choices(c,z,light,meta,available):
    pos,t = z["pos"],z["trace"]
    for k in ("dark","mirror"):
        eq(light[k],meta[k])
    # Reconstruct the schedule and all five potential draws independently of layout().
    h = meta["rhythm"]
    four = ((meta["mixed"]==1) if c=="mixed" else ((h!=meta["flip"][:,None])^(c=="reverse")))
    real = light["truth"].reshape(len(pos),-1,CYCLE)
    calendar = np.zeros_like(real,dtype=bool)
    for r,openings in enumerate(((0,1,7,8),(0,3,5,8))):
        take = h==r
        v = meta["draws"][take]
        q = four[take]
        for k,(left,right) in enumerate(zip(openings,(*openings[1:],QUERY))):
            expected = np.where(q,v[:,k],v[:,0])
            eq(real[take,left:right],np.broadcast_to(expected[:,None],(len(v),right-left)))
            calendar[take,left] = True
        eq(real[take,QUERY:],np.broadcast_to(v[:,4,None],(len(v),CYCLE-QUERY)))
    assert light["peer_prediction"].shape==(*pos.shape,2)
    assert np.isfinite(light["peer_prediction"]).all()
    who = meta["partner"].repeat(DAY,axis=1)
    eq(light["partner"],who)
    there = pos[who,T]
    see = light["awake"]&visible(pos)&visible(there)
    eq(light["actor"],np.where(see,there,-1))
    eq(light["mark"],np.where(see,meta["marks"][who],-1))
    near = np.isin(pos,SITES)|(available<=0).any(2)
    eq(light["near"],near)
    opened = calendar|near.reshape(real.shape)
    opened[:,:,SHADE:] = True
    opened[:,:,QUERY:] = np.maximum.accumulate(opened[:,:,QUERY:],axis=2)
    dim = meta["dark"][:,None]&~opened.reshape(pos.shape)
    eq(light["dim"],dim)
    for k in ("prob","blind","now"):
        q = light[k]
        assert q.shape==pos.shape and ((q>=0)&(q<=1)).all()
        eq(q[~light["awake"]],.5)
    opts = light["opts"]
    assert opts.shape==(*pos.shape,6) and np.isin(opts[dim],[FREE,LEFT,RIGHT,NAP,BASKET]).all()
    eq(opts[~dim],OTHER)
    possible = np.isin(opts[...,[A,B]],[LEFT,RIGHT]).any(2)
    by_cycle = possible.reshape(real.shape)
    ordinal = np.concatenate((by_cycle[:,:,:QUERY].cumsum(2),
                              by_cycle[:,:,QUERY:].cumsum(2)),axis=2).reshape(pos.shape)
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
        assert row["previous_"+k]==digest(old/k/name)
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
        eq(state.y.at,96000+state.tick*600)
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
    prior = readnp(old/"net"/name)
    eq(prior["ids"],p.ids)
    assert prior["tick"]==begin
    eq(net["ids"],p.ids)
    assert net["tick"]==end
    network(net,prior,light,see,b+G.BLOCKS)
    minimum = float(z["trace"][...,6].min())
    assert minimum==float(row["minimum"])
    assert int(row["loaded"])==after["loaded"].sum() and int(row["unfinished"])==(after["last"]>=0).sum()
    note = dict(file=name,seed=seed,arm=arm,condition=c,block=b,n=len(p.ids),tick=end,
                minimum=minimum,awake=int(light["awake"].sum()),visible=int(see.sum()),moves=moves,
                first=int(light["first"].sum()),basket=int(z["eat"].sum()),observations=int(net["nobs"].sum()))
    rows = []
    if c in STUDY:
        ids = np.flatnonzero(meta["dark"])
        health = measure(z,ids)
        for i,h in zip(ids,health):
            rich = int((z["trace"][i,:,5]==11+p.first[i]).sum())
            rows.append(dict(seed=seed,arm=arm,id=i,condition=c,block=b,rich=rich,
                             **{k[4:]:v for k,v in h.items() if k.startswith("all_")}))
    return note,rows


def audit(workers):
    if not __debug__:
        raise RuntimeError("Run with assertions")
    glimpse_elders.check_chain(read(OUT/"elder_periods.csv"))
    rows = read(OUT/"child_periods.csv")
    expected = {(*job,b,c) for job in JOBS for b in range(BLOCKS) for c in CONDS}
    assert len(rows)==len(expected)==180
    assert {(int(r["seed"]),r["arm"],int(r["block"]),r["condition"]) for r in rows}==expected
    results = run_jobs(child,rows,workers)
    notes = [r for r,_ in results]
    health = [r for _,rows in results for r in rows]
    assert len(health)==3*576*BLOCKS
    files = [OUT/"audit.csv",OUT/"health_people.csv"]
    csvout(files[0],notes)
    csvout(files[1],health)
    return files
