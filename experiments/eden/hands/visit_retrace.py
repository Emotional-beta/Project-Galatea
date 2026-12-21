"""004-E. Replay a few recorded prefixes through both original physical simulators.

This is a cross-check of the single-input queries in visit_probe. It neither
continues nor checkpoints a person. The samples do not enter any estimate.
"""
from visit_world import (np, eq, readnp, read, END, BEGIN, SPAN, OUT, SCORED, JOBS,
                         check_snapshot, roster, token, period, visitor_file, csvout,
                         previous, for_house, Meeting, Children, run_jobs)
from visit_kernel import KEY, KID_KEY, G, D
from visit_probe import field


def samples():
    # Within each batch, use the shortest prefix, then the earliest world tick.
    # Include a non-switch under changed probabilities as a negative check.
    by_id = {(r["seed"],r["arm"],r["id"]):r for r in roster()}
    taken = {}
    for seed,arm in JOBS:
        for b in range(4):
            z = readnp(period(b)/"probes"/token(seed,arm))
            a = field(z,"front")
            strict = a["strict"]
            for category,mask in (
                ("strict",strict),
                ("unchanged",a["elder_dist"] & ~strict),
                ("returned",a["returned"] & ~strict),
                ("changed",a["changed"])):
                for k in np.flatnonzero(mask):
                    r = by_id[seed,arm,int(z["ids"][a["row"][k]])]
                    assert r["block"]==b
                    j = int(a["j"][k])
                    rank = (int(category=="strict" and not a["both_mass"][k]),
                            j,r["begin"]+j,seed,arm,r["id"])
                    key = r["group"],category
                    if key not in taken or rank<taken[key][0]:
                        taken[key] = (rank,dict(r,kind=category,j=j,probe=int(k)))
    for group in ("initial","replication"):
        found = []
        for category in ("strict","unchanged","returned","changed"):
            if (group,category) in taken:
                r = taken[group,category][1]
                if not any((r["seed"],r["id"],r["arm"],r["j"])==
                           (x["seed"],x["id"],x["arm"],x["j"]) for x in found):
                    found.append(r)
            if len(found)==2 or (category=="unchanged" and found):
                break
        yield from found


def load_probe(r):
    a = readnp(period(r["block"])/"probes"/token(r["seed"],r["arm"]))
    p = {k:v[r["probe"]] for k,v in field(a,"front").items()}
    assert (p["j"],a["ids"][p["row"]])==(r["j"],r["id"])
    return p


def check(r):
    seed,arm,ident = r["seed"],r["arm"],r["id"]
    es,ei,b,j = r["elder_seed"],r["elder_id"],r["block"],r["j"]
    p = load_probe(r)
    requests = for_house(es,arm,b)
    host, = [i for i,x in enumerate(requests) if x["elder_id"]==ei]
    v = readnp(visitor_file(es,arm,b))
    assert (v["seed"][host],v["child"][host],v["ids"][host])==(seed,ident,ei)
    assert p["changed"] and p["child0"]!=p["child1"]
    assert int(p["dest"])==G.D[v["live_pos"][host,j],p["alternative"]]
    assert v["live_trace"][host,j,5]==p["initial"]
    destination = []
    for variant in (0,1):
        c = Children(seed,arm,"blind",b,[ident])
        sky = v["live_sky"][host].copy()
        if variant:
            sky[j+1] = KEY[p["dest"]]
        for m in range(j+2):
            c.step(m,sky[m:m+1])
            state = c.day.trace[0,c.day.j]
            if m<=j:
                eq(state,v["child_trace"][host,m])
        original = v["child_trace"][host,j+1]
        eq(state[1:5],original[1:5])
        eq(state[6:],original[6:])
        eq(c.raw_dir[0,:j+2],v["child_raw_dir"][host,:j+2])
        eq(c.u[0,:j+2],v["child_u"][host,:j+2])
        eq(c.key[0,:j+1],v["child_key"][host,:j+1])
        eq(c.key[0,j+1],sky[j+1])
        if not variant:
            eq(state,original)
        move = int(p["child"+str(variant)])
        assert state[5]==move and state[0]==D[v["child_pos"][host,j+1],move]
        assert state[0]==(p["child_alt_pos"] if variant else v["live_kid"][host,j+2])
        destination.append(int(state[0]))
        eq(c.chance[0,j+1,move],np.float32(p["mass_child"][3*variant]))
        # The only substitution occurs immediately before the elder's decision.
        world,_ = previous(es,arm,b)
        elder,_,eyes,_,_,room,_,dev = world
        film = v["live_kid"].copy()
        film[host,j+2] = state[0]
        meeting = Meeting(elder,eyes,room,dev,requests,b,film)
        cls = type(elder)
        try:
            elder.__class__ = meeting.Actor
            meeting.capture(elder,j+3)
        finally:
            elder.__class__ = cls
        q = meeting.hosts[host]
        end = j+2
        eq(meeting.trace[meeting.hosts,:end],v["live_trace"][:,:end])
        eq(meeting.gaze[meeting.hosts,:end],v["live_gaze"][:,:end])
        eq(meeting.trace[meeting.partners,:end+1],v["live_partner_trace"][:,:end+1])
        eq(meeting.raw_dir[q,:end+1],v["live_raw_dir"][host,:end+1])
        eq(meeting.unif[q,:end+1],v["live_u"][host,:end+1])
        if not variant:
            eq(meeting.trace[meeting.hosts,end],v["live_trace"][:,end])
        if p["returned"]:
            assert meeting.gaze[q,end]==KID_KEY[destination[-1]]<9
        act = int(p["elder"+str(variant)])
        assert meeting.trace[q,end,5]==act
        if meeting.raw_dir[q,end]>=0:
            assert meeting.trace[q,end,0]==G.D[v["live_pos"][host,end],act]
            eq(meeting.probs[q,end,act],np.float32(p["mass_elder"][3*variant]))
        del meeting,elder,world,c
    assert destination[0]!=destination[1]
    return dict(r,tick=r["begin"]+j,child_pos0=destination[0],child_pos1=destination[1],
                **{k:int(p[k]) for k in ("initial","alternative","child0","child1",
                                           "elder0","elder1","strict","both_mass","returned")})


def run():
    check_snapshot(SCORED)
    rows = run_jobs(check,list(samples()),2)
    if rows:
        csvout(OUT/"retrace.csv",rows)
    print("Prefixes rebuilt through original bodies:",len(rows))
    for r in rows:
        print(r["group"],r["kind"],r["tick"],r["id"],r["child0"],r["child1"],r["elder0"],r["elder1"])


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    run()
