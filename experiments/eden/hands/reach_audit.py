"""004-F. Reconstruct individual state, clock, stock and table opportunities from saved records."""
from functools import lru_cache
from reach_base import *
from reach_life import check_kid
from reach_house import previous, verify_files, read_world, records_for
from visit_world import view_key
from visit_kernel import WIDTH, KID_KEY
from neighbor_life import Days, restore, LagTape
from neighbor_eye import unpack, timetable, roster as peer_roster
from sensation import bodily_cost, H
from c_life import seq, CFG as RELAY
from room import CFG as ROOM, PORTAL, CHANCE


def check_turns(start,z,trial,w,counter,v,b):
    """Recreate every candidate including rejected and unused opportunities."""
    p = start[0]
    row = {int(i):r for r,i in enumerate(p.ids)}
    h = np.array([row[int(i)] for i in v["ids"]])
    name = token(p.seed,p.arm)
    records = records_for(p.seed,p.arm,b)
    eq(p.ids[h],[r["elder_id"] for r in records])
    eq(v["seed"],[r["seed"] for r in records])
    eq(v["child"],[r["id"] for r in records])
    eq(v["roll"],turns(p.seed,p.ids[h],b))
    eq(v["wheel0"],w[h])
    j = np.arange(0,OPEN,CYCLE)
    pos = z["pos"][h]
    raw = v["elder_trace"]
    eq(v["elder_pos"],pos)
    eq(raw[...,0][:,:-1],pos[:,1:])
    eq(raw[...,6],z["energy"][h])
    eq(v["elder_free"],z["free"][h])
    eq(v["elder_raw_dir"],z["raw_dir"][h])
    eq(v["elder_sky"][:,OPEN:],9)
    eq(v["elder_gaze"][:,OPEN:],9)
    empty = np.column_stack(((p.y.obj[h]>=0).all(1),(raw[:,j[1:]-1,1:3]>=0).all(-1)))
    eq(empty,v["empty"])
    flick = seq(RELAY["lever_seed"],p.seed,p.ids[h],p.tick,OPEN,RELAY["action_chance"])[:,j]
    door = seq(ROOM["seed"],p.seed,p.ids[h],p.tick,OPEN,CHANCE/.9)[:,j] & (PORTAL[pos[:,j]]>=0)
    # The loading tick precedes the adult's meal, if any.
    kind = trial["kind"][h]
    food = raw[:,j,5]==11+kind[:,None]
    stock = raw[np.arange(len(h)),:,8+kind][:,j]+food
    own = trial["close"][h][:,j] & ~trial["loaded"][h][:,j] & (stock>0)
    allowed = (v["dish_loaded"][:,j] & z["free"][h][:,j] & empty &
               (v["elder_sky"][:,j]<6) & ~flick & ~door & ~own)
    eq(allowed,v["allowed"],err_msg=name)
    a,k = np.nonzero(allowed)
    pick = v["chosen"]
    turn = np.zeros_like(z["free"])
    turn[h[:,None],j] = pick
    eq(z["table_turn"],turn)
    assert not (turn & ((trial["op"]>=0)|(z["intent"]>=0)|z["enter"])).any()
    assert not ((v["other"]<6)&allowed&~STAND[v["kid_pos"][:,j]]).any()
    eq((v["other"]<6)&allowed,STAND[v["kid_pos"][:,j]]&allowed)
    eq(v["elder_gaze"][a,j[k]],KID_KEY[v["kid_pos"][a,j[k]]])
    np.add.at(w,(h[a],v["seat"][a,k],v["other"][a,k],v["dish_picture"][a,k],
                 pick[a,k].astype(int)),1)
    eq(w,counter["wheel"])
    eq(w[h],v["wheel"])
    # The old room habit must advance only on old room actions. Read it back at
    # every table decision, including the hypothetical unseen-child context.
    habit = start[5]["habit"].copy()
    slot,cue,action = z["slot"],z["cue"],z["intent"]
    eq(habit,z["habit0"])
    for i in range(len(h)):
        u = h[i]
        t = np.flatnonzero(action[u]>=0)
        r = 0
        for m in np.flatnonzero(allowed[i]):
            while r<len(t) and t[r]<j[m]:
                step = t[r]
                habit[u,slot[u,step],cue[u,step],action[u,step]] += 1
                r += 1
            loc,other = v["seat"][i,m],v["other"][i,m]
            assert (habit[u,loc,other]==v["pre"][i,m]).all()
            assert (habit[u,loc,6]==v["alone"][i,m]).all()
    return h


def senior(row):
    verify_files(row)
    b,seed,arm,name = int(row["block"]),int(row["seed"]),row["arm"],row["file"]
    end = BEGIN+(b+1)*SPAN
    dest = seniors(b)
    start,old,w = previous(seed,arm,b)
    p,_,eyes,_,_,room,_,dev = read_world(seed,arm,dest)
    assert int(row["tick"])==p.tick==end and p.alive.all()
    assert row["previous_body"]==old["body"]
    eq(eyes["mate"],start[2]["mate"])
    eq(eyes["marks"],start[2]["marks"])
    eq(p.ids,start[0].ids)
    eq(p.y.at,start[0].y.at+SPAN*600)
    counter = readnp(dest/"counter"/name)
    assert counter["tick"]==end and counter["body_hash"]==row["body"]
    eq(counter["ids"],p.ids)
    trial = readnp(dest/"trial"/name)
    eq(trial["loaded"][:,0],start[-1]["basket"])
    eq(trial["rule"],dev["rule"])
    eq(trial["kind"],dev["kind"])
    assert (trial["energy"]>0).all()
    turns_n = opportunities = 0
    with np.load(dest/"raw"/"main"/name) as f:
        use = ("begin","pos","final_pos","h0","view","raw_dir","act","intent","slot","cue",
               "habit0","energy","enter","free","food")
        z = {k:f[k] for k in use}
        if int(row["visitors"]):
            z["table_turn"] = f["table_turn"]
    assert int(z["begin"])==end-SPAN
    eq(z["pos"][:,0],start[0].y.pos)
    eq(z["final_pos"],p.y.pos)
    eq(z["energy"],trial["energy"])
    eq(z["energy"][:,-1],p.y.energy)
    eq(z["food"][:,:2],start[0].calories)
    habit = start[5]["habit"].copy()
    i,j = np.nonzero(z["intent"]>=0)
    np.add.at(habit,(i,z["slot"][i,j],z["cue"][i,j],z["intent"][i,j]),1)
    eq(room["habit"],habit)
    h = z["h0"].copy()
    eq(h,start[2]["h"])
    key = view_key(z["view"])
    if int(row["visitors"]):
        v = readnp(window(seed,arm,b))
        host = check_turns(start,z,trial,w,counter,v,b)
        eq(v["elder_old"],key[host])
        eq(v["elder_h0"],h[host])
        eq(v["elder_h"],eyes["h"][host])
        assert not ((v["elder_old"]<9)&(v["elder_gaze"]<9)).any()
        key[host] = np.where(v["elder_gaze"]<9,v["elder_gaze"],key[host])
        turns_n = int(z["table_turn"].sum())
        opportunities = int(v["allowed"].sum())
    else:
        eq(w,counter["wheel"])
    i,j = np.nonzero((z["raw_dir"]>=0)&(key<9))
    np.add.at(h,(i,key[i,j],z["act"][i,j]),1)
    eq(eyes["h"],h)
    return dict(file=name,category="elders",block=b,n=len(p.ids),tick=end,visible=int((key<9).sum()),
                updated=len(i),minimum=float(row["lowest"]),eligible=opportunities,turned=turns_n,table=0)


@lru_cache(maxsize=1)
def people():
    rows = read(OUT/"people.csv")
    data = {(int(r["seed"]),r["arm"],int(r["id"])):r for r in rows}
    assert len(data)==len(rows)==1152
    return data


def scores(p,b,c,z,ids):
    """Use the 004-B cost function directly, independently of the scorer."""
    tag = ("live" if c=="linked" else c)+"_"
    rows = [people()[p.seed,p.arm,int(i)] for i in ids]
    assert all(int(x["block"])==b for x in rows)
    time = (p.tick-SPAN+np.arange(0,SPAN,H))[:,None]
    curve = z["trace"][ids,:,6:8].astype(float)
    curve[...,1] /= 100
    cost = bodily_cost(curve.reshape(len(ids),-1,H,2),time).sum(1)/SPAN
    np.testing.assert_allclose(cost,[float(x[tag+"all_cost"]) for x in rows],rtol=1.e-12)
    eq(z["table_eat"][ids].sum(1),[int(x[tag+"open_table"]) for x in rows])
    eq(np.isin(z["trace"][ids,:,5],[11,12]).sum(1),[int(x[tag+"all_meals"]) for x in rows])


def meals(z,dish,initial,p):
    t = z["trace"]
    eq(t[:,-1,0],p.y.pos)
    eq(t[:,-1,6],p.y.energy)
    eq(t[:,-1,8:10],p.stock)
    assert (t[...,6]>0).all() and (t[...,15]==1).all()
    act = t[...,5]
    item = np.where((act==11)|(act==12),act-11,-1).astype(int)
    ate = item>=0
    table,basket = z["table_eat"],z["eat"]
    tree = ate & ~table & ~basket
    eq(ate.astype(int),table.astype(int)+basket+tree)
    eq(np.where(table,item,-1),np.where(table,dish["kind"][:,None],-1))
    eq(tree,((z["pos"][...,None]==t[...,10:12]) & (item[...,None]==[0,1])).any(-1))
    supply = (initial.tick+np.arange(SPAN)-initial.shift)%24==0
    before = np.concatenate((initial.stock[:,None,:],t[:,:-1,8:10]),1)
    eq(np.minimum(3,before+supply[None,:,None])-t[...,8:10],item[...,None]==[0,1])
    eq(dish["fertile"],p.first)
    doses = np.where(ate,np.where(item==p.first[:,None],28,4),0)
    due = np.concatenate((initial.calories,doses),1)
    eq(t[...,12],due[:,:SPAN])
    eq(p.calories,due[:,SPAN:])
    eq(p.pending,item[:,-2:])
    energy = np.column_stack((initial.y.energy,t[:,:-1,6]))
    eq(t[...,6],np.minimum(96,energy+t[...,12]-p.burn))
    eq(p.y.diet,initial.y.diet+ate.sum(1))
    return np.where(tree,item,-1)


def young(row):
    check_kid(row)
    b,c,src,name = int(row["block"]),row["condition"],row["source"],row["file"]
    f,old = folder(c,b),prior_kid(c,b)
    end = BEGIN+(b+1)*SPAN
    assert row["previous_tool"]==digest(old/"tool"/name)
    assert row["previous_social"]==digest(old/"social"/name)
    p = Days.load(f/"body"/name)
    initial = Days.load(old/"body"/name)
    t,u = readnp(f/"tool"/name),readnp(old/"tool"/name)
    assert int(row["tick"])==t["tick"]==p.tick+94320==end and p.alive.all()
    assert t["local_tick"]==p.tick
    eq(p.y.at,initial.y.at+SPAN*600)
    eq(p.y.at,22732800+(end-BEGIN)*600)
    eq(p.ids,np.arange(128))
    eq(p.first,initial.first)
    eq(p.tree,initial.tree)
    assert t["body_hash"]==row["body_hash"] and u["body_hash"]==digest(old/"body"/name)
    assert t["observation_hash"]==digest(COMMON/src/name)==row["sight_hash"]
    restore(p,t,readnp(COMMON/src/name),src)
    LagTape(p,t,end,end)
    z = readnp(f/"raw"/name)
    assert int(z["begin"])==end-SPAN
    eq(z["pos"][:,0],initial.y.pos)
    eq(z["full"][:,0],u["loaded"])
    eq(t["loaded"],((z["full"] & ~z["eat"]) | z["drop"])[:,-1])
    for k in ("kind","rule","site"):
        eq(t[k],u[k])
    win,dish = readnp(f/"window"/name),readnp(f/"plate"/name)
    for data in (win,dish):
        eq(data["ids"],p.ids)
        assert int(data["begin"])==end-SPAN
    eq(win["h0"],readnp(old/"window"/name)["h"])
    eq(win["key"][:,OPEN:],9)
    eq(dish["picture"],layouts(p.seed,p.ids,b))
    eq(dish["kind"],1-t["kind"])
    tree_meal = meals(z,dish,initial,p)
    use = np.zeros(128,bool)
    if c in ("linked","loose","neutral"):
        for rec in roster():
            if (rec["seed"],rec["arm"],rec["block"])==(p.seed,p.arm,b):
                use[rec["id"]] = True
        assert use.sum()==32
        scores(p,b,c,z,np.flatnonzero(use))
    eq(dish["scheduled"],use)
    eq(dish["loaded"][~use],False)
    eq(dish["command"][~use],False)
    eq(z["table_eat"][~use],False)
    eq(win["key"][~use],9)
    h = win["h0"].copy()
    i,j = np.nonzero((win["key"]<9)&(WIDTH[win["mask"]]>=2))
    np.add.at(h,(i,win["key"][i,j],z["trace"][i,j,5].astype(int)),1)
    eq(win["h"],h)
    social = readnp(f/"social"/name)
    old_social = readnp(old/"social"/name)
    view = readnp(f/"view"/name)
    _,pairs,phase,marks = peer_roster(p.seed)
    assert int(social["tick"])==end and int(old_social["tick"])==end-SPAN
    eq(social["pairs"],pairs)
    eq(social["marks"],marks)
    eq(view["slot"],timetable(phase,SPAN,True))
    eq(view["own_fruit"],tree_meal)
    who = pairs[view["slot"],np.arange(128)[:,None]]
    eq(view["fruit"],np.where(view["mark"]>=0,tree_meal[who,np.arange(SPAN)],-1))
    for task in ("fruit","move"):
        state = unpack(social,task)
        before = unpack(old_social,task)["counts"].copy()
        r,jj = np.nonzero(view[task]>=0)
        np.add.at(before,(r,view["mark"][r,jj],view[task][r,jj]),1)
        eq(state["counts"],before)
        assert (state["pages"]["tick"]<end).all()
        assert (view[task+"_recall"]<np.arange(end-SPAN,end)).all()
    assert not view["both"][:,DAY-1::DAY].any()
    return dict(file=name,category=c,block=b,n=len(p.ids),tick=end,
                visible=int((win["key"]<9).sum()),updated=len(i),minimum=float(row["minimum"]),
                eligible=0,turned=0,table=int(z["table_eat"].sum()))


@lru_cache(maxsize=6)
def free_turns(name,b,c):
    with np.load(folder(c,b)/"raw"/name) as z:
        return z["trace"][...,5]<=10


def unused(name,b,c,ids,actual,other):
    """Verify any missing pending values are strictly past both action sequences."""
    x,y = actual["sensory"][ids],other["sensory"][ids]
    size = np.column_stack((actual["own"]["size"],actual["opened"]["size"]))
    missing = np.isnan(x)!=np.isnan(y)
    eq(x[~missing],y[~missing])
    different = set()
    for i,page,depth,k in zip(*np.nonzero(missing)):
        person = ids[i]
        assert k>=2 and depth>=size[person,page]
        seg,j = divmod(int(actual["sensory_start"][person,page])+int(depth)-BEGIN,SPAN)
        assert 0<=seg<b
        for side,condition in ((x,"linked"),(y,c)):
            play = free_turns(name,seg,condition)[:,j]
            assert not play[person] and np.isfinite(side[i,page,depth,k])==play.any()
        different.add(person)
    return len(different),int(missing.sum())


def check_starts(job):
    """Compare everything capable of changing choices before each visit."""
    name = token(*job)
    result = []
    for b in range(BLOCKS):
        ids = [r["id"] for r in roster() if (r["seed"],r["arm"],r["block"])==(*job,b)]
        assert len(ids)==32
        changes = {}
        for c in ("loose","neutral"):
            different = np.zeros(len(ids),bool)
            tail,fields = 0,0
            left,right = (prior_kid(x,b) for x in ("linked",c))
            if not b:
                assert left==right
            else:
                for part in ("body","tool","window","social"):
                    if part=="window":
                        with np.load(left/part/name) as a, np.load(right/part/name) as d:
                            eq(a["h"][ids],d["h"][ids])
                        continue
                    actual,other = readnp(left/part/name),readnp(right/part/name)
                    assert actual.keys()==other.keys()
                    for k,v in actual.items():
                        w = other[k]
                        assert v.shape==w.shape and v.dtype==w.dtype
                        if k=="body_hash":
                            continue  # covers earlier visitors in this batch too
                        if k=="sensory":
                            tail,fields = unused(name,b,c,ids,actual,other)
                            continue
                        if not v.ndim or k=="pairs":
                            eq(v,w)
                            continue
                        assert len(v)==128
                        if part=="social":
                            different |= [v[i].tobytes()!=w[i].tobytes() for i in ids]
                        else:
                            assert v[ids].tobytes()==w[ids].tobytes(),(name,b,c,part,k)
            changes["peer_diff_"+c] = int(different.sum())
            changes["tail_people_"+c] = tail
            changes["tail_fields_"+c] = fields
        result.append(dict(seed=job[0],arm=job[1],block=b,visits=len(ids),matched=len(ids),**changes))
    return result


def verify(workers=5):
    for lock in (PLAN,CODE,LIVED,SCORED):
        check_snapshot(lock)
    ar,kr = read(OUT/"elder_periods.csv"),read(OUT/"child_periods.csv")
    assert len(ar)==168 and len(kr)==180
    for b in range(BLOCKS):
        check_snapshot(period(b)/"complete.sha256")
        for name,index in (("elders",ar),("children",kr)):
            eq(read(period(b)/(name+".csv")),[r for r in index if int(r["block"])==b])
    notes = run_jobs(senior,ar,workers)+run_jobs(young,kr,workers)
    for b in range(BLOCKS):
        elders = [r for r in notes if r["block"]==b and r["category"]=="elders"]
        assert sum(r["n"] for r in elders)==5091
        for c in CONDITIONS:
            children = [r for r in notes if r["block"]==b and r["category"]==c]
            assert sum(r["n"] for r in children)==1152
    for key,rows in (("elders",ar),("archives",kr)):
        assert read(OUT/(key+".csv"))==[r for r in rows if int(r["block"])==BLOCKS-1]
    assert all(int(r["tick"])==END for r in read(OUT/"elders.csv")+read(OUT/"archives.csv"))
    matches = [r for subset in run_jobs(check_starts,JOBS,workers) for r in subset]
    assert sum(r["matched"] for r in matches)==1152
    data = list(people().values())
    for field in ("eligible","turned"):
        assert sum(r[field] for r in notes)==sum(int(x[field]) for x in data)
    assert sum(r["table"] for r in notes if r["category"]=="linked")==sum(int(x["live_all_table"]) for x in data)
    csvout(OUT/"starts.csv",matches)
    csvout(OUT/"audit.csv",notes)
    snapshot(OUT/"end.sha256",[PLAN,CODE,LIVED,SCORED,ROOT/"reach_audit.py",OUT/"audit.csv",
          OUT/"archives.csv",OUT/"elders.csv",OUT/"starts.csv",OUT/"elder_periods.csv",
          OUT/"child_periods.csv",OUT/"people.csv",OUT/"gates.csv"])
    check_snapshot(OUT/"end.sha256")
    print("Verified",len(ar),len(kr),"world",END)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify()
