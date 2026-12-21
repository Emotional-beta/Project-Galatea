"""004-D. Two-way windows and observer-local memories. Grading never enters cues."""
from collections import defaultdict
from neighbor_life import (np, eq, BEGIN, CUT, END, B, DAY, OUT, read, readnp, save, digest,
                           target, Days)
from meeting import ASSIGN
from common import appearance
import cues

TASKS = ("fruit", "move")
AGES = (0, 4, 12, 24)
BLEND = cues.MODELS.index("blend")
KEYS = tuple(cues.empty(1))


def roster(seed):
    records = sorted((r for r in read(ASSIGN) if int(r["seed"]) == seed),
                     key=lambda r: int(r["id"]))
    ids = np.arange(len(records))
    eq([int(r["id"]) for r in records], ids)
    by_house = defaultdict(list)
    for i, r in enumerate(records):
        by_house[r["cluster"]].append(i)
    assert len(by_house) == 32 and len(ids) == 128
    partners = np.full((2,len(ids)), -1, "i2")
    phase = np.full(len(ids), -1, "i1")
    for peers in by_house.values():
        assert len(peers) == 4
        assert len({(records[i]["kind"],records[i]["rule"]) for i in peers}) == 1
        sides = [[i for i in peers if int(records[i]["site"]) == s] for s in (11,13)]
        assert list(map(len,sides)) == [2,2]
        for k in (0,1):
            for rank, i in enumerate(sides[0]):
                j = sides[1][rank ^ k]
                partners[k,i], partners[k,j] = j, i
        phase[peers] = np.random.default_rng([404201,seed,min(peers)]).integers(2)
    for peer in partners:
        eq(peer[peer], ids)
        eq(phase[peer], phase)
        assert (peer != ids).all() and (peer >= 0).all()
    assert (partners[0] != partners[1]).all()
    return records, partners, phase, appearance(seed, ids)


def people(seed):
    records, pairs, shift, marks = roster(seed)
    for i, r in enumerate(records):
        a, b = pairs[:,i]
        yield dict(r, texture=marks[i], phase=shift[i], peer0=a, peer1=b,
                   mark0=marks[a], mark1=marks[b], collision=int(marks[a] == marks[b]))


def timetable(phase, steps, testing):
    assert steps % (4*DAY) == 0
    turn = np.isin(np.arange(steps)//DAY % 4, (1,2))
    shift = phase[:,None] ^ turn[None,:] ^ int(testing)
    eq(shift.sum(1), steps//2)
    return shift.astype("i1")


def visible(pos):
    return (pos >= 5) & (pos < 20)


def following(a, fill=False):
    return np.concatenate((a[:,1:],np.full_like(a[:,:1],fill)),axis=1)


def world(z, kind, stock):
    """Infer a visible fruit removal from the change in inventory at the tree."""
    pos, trace = z["pos"], z["trace"]
    tree = trace[...,10:12].astype("i1")
    after = trace[...,8:10].astype("i1")
    before = np.concatenate((stock[:,None,:], after[:,:-1]),axis=1)
    supply = (int(z["begin"])+np.arange(pos.shape[1]))%24 == 0
    before = np.minimum(3, before + supply[None,:,None])
    removed = before-after
    # The basket is a reserved unit of the same inventory.
    reserved = z["full"][...,None] & (kind[:,None,None] == [0,1])
    available = before-reserved
    assert (available >= 0).all()
    at_tree = pos[...,None] == tree
    taken = (removed == 1) & at_tree
    # Physical checks only. Neither the action codes nor the meal log enter the learner.
    eq(removed, trace[...,5,None] == [11,12])
    eq(taken.any(2), (removed.sum(2) == 1) & ~z["eat"])
    assert (taken <= (available > 0)).all()
    eq(pos[:,1:], trace[:,:-1,0])
    food = np.where(taken.any(2),taken[...,1].astype("i1"),-1)
    delta = (abs(pos[...,None]//5-tree//5) + abs(pos[...,None]%5-tree%5))
    far = (delta >= 2).all(2) & (available > 0).all(2)
    return food, far


def observe(z, kind, stock, pairs, phase, marks):
    """Sample at the opening of t. Fruit is seen at its end, movement at t+1."""
    pos, trace = z["pos"], z["trace"]
    n, steps = pos.shape
    begin = int(z["begin"])
    assert (begin,begin+steps) in ((BEGIN,CUT),(CUT,END))
    idx = np.arange(n)[:,None]
    t = np.arange(steps)
    slot = timetable(phase,steps,begin == CUT)
    who = pairs[slot,idx]
    other = pairs[1-slot,idx]
    awake = trace[...,5] != 13
    actor = pos[who,t]
    see = awake & visible(pos) & visible(actor)
    mark = np.where(see,marks[who],-1).astype("i1")
    swap = np.where(see,marks[other],-1).astype("i1")
    same_day = t % DAY != DAY-1
    both = see & following(see) & same_day
    eq(who[both], following(who,-1)[both])
    meal, far = world(z,kind,stock)
    # The right hand side of a query is never a feature of its prediction.
    fruit = np.where(see,meal[who,t],-1).astype("i1")
    move = np.where(both & (actor//5 == 2),following(actor) != actor,-1).astype("i1")
    eligible = see & far[who,t]
    fruit_test = np.where(eligible & both,following(fruit,-1),-1).astype("i1")
    assert (actor[fruit_test >= 0] != following(actor)[fruit_test >= 0]).all()
    own_move = np.where((pos//5 == 2) & same_day & awake & following(awake)
                        & visible(following(pos)),pos != following(pos),-1).astype("i1")
    return dict(mark=mark, swap=swap, scene=np.broadcast_to(
                    ((t%DAY)//36).astype("i1"),pos.shape),
                fruit=fruit, move=move, actor=np.where(see,actor,-1).astype("i1"),
                slot=slot, both=both, eligible=eligible, fruit_test=fruit_test,
                own_fruit=meal, own_move=own_move)


def grid(state):
    n = len(state["pages"])
    a = np.broadcast_to(np.arange(64),(n,64))
    return cues.predict(state,a//4,a%4).reshape(n,16,4,len(cues.MODELS))


def unpack(saved,task):
    return {k:saved[task+"_"+k] for k in KEYS}


def learn(tick, mark, scene, outcome, state=None, checkpoints=False, log=True):
    """Same causal predictor and learning rule as 003-E, with optional read-only snapshots."""
    if state is None:
        state = cues.empty(len(mark))
    points = [d*DAY for d in AGES] if checkpoints else [0,mark.shape[1]]
    assert points[-1] == mark.shape[1]
    grids = [grid(state)] if checkpoints else []
    history = defaultdict(list)
    for a,b in zip(points,points[1:]):
        data,state = cues.run(tick[:,a:b],mark[:,a:b],scene[:,a:b],outcome[:,a:b],state)
        if log:
            history["live"].append(data["prob"][...,BLEND])
            history["recall"].append(data["recall"])
        if checkpoints:
            grids.append(grid(state))
    return (state, {k:np.concatenate(v,axis=1) for k,v in history.items()},
            np.stack(grids,axis=1) if checkpoints else None)


def fit(v, begin, previous=None):
    """Only tick, scene and visible texture enter before a read. Labels update afterward."""
    first = begin == BEGIN
    assert first == (previous is None)
    mark,scene = v["mark"],v["scene"]
    n,steps = mark.shape
    tick = np.broadcast_to(np.arange(begin,begin+steps,dtype="i4"),mark.shape)
    live, memory, forecast = {}, {}, {}
    for task in TASKS:
        y = v[task]
        assert not ((mark < 0) & (y >= 0)).any()
        prior = None if first else unpack(previous,task)
        state,log,grids = learn(tick,mark,scene,y,prior,first)
        count = state["counts"].sum((1,2))
        eq(count,(y >= 0).sum(1) + (0 if first else prior["counts"].sum((1,2))))
        assert (log["recall"] < tick).all()
        eq(log["live"] < 0,mark < 0)
        live.update({task+"_"+k:a for k,a in log.items()})
        memory.update({task+"_"+k:a for k,a in state.items()})
        if first:
            forecast[task] = grids
            # Refit controls from empty state with the same observations in the same order.
            for condition, labels in (("swap",v["swap"]),("merged",np.where(mark >= 0,0,-1))):
                _,_,out = learn(tick,labels,scene,y,checkpoints=True,log=False)
                if condition == "merged":
                    out = out[:,:,0]
                forecast[task+"_"+condition] = out[...,BLEND]
    return live,memory,forecast


def watch(row,part):
    name, c, src = row["file"], row["condition"], row["source"]
    folder = target(c,part)
    first = part == "learn"
    prior = B/"natural"/"children"/src if first else target(src,"learn")
    previous = None
    if not first:
        fore, = [r for r in read(OUT/"learning.csv")
                 if r["condition"] == src and r["file"] == name]
        assert digest(prior/"social"/name) == fore["social_hash"]
        previous = readnp(prior/"social"/name)
        assert int(previous["tick"]) == CUT
    original = Days.load(prior/"body"/name)
    z = readnp(folder/"raw"/name)
    tool = readnp(folder/"tool"/name)
    records,pairs,phase,marks = roster(int(row["seed"]))
    eq(tool["site"],[24-int(r["site"]) for r in records])
    eq(tool["kind"],[int(r["kind"]) for r in records])
    eq(z["ids"],np.arange(len(marks)))
    if not first:
        for key,expected in (("ids",z["ids"]),("marks",marks),("pairs",pairs),("phase",phase)):
            eq(previous[key],expected)
    v = observe(z,tool["kind"],original.stock,pairs,phase,marks)
    log,memory,forecast = fit(v,int(z["begin"]),previous)
    save(folder/"view"/name,ids=z["ids"],begin=z["begin"],**v,**log)
    save(folder/"social"/name,ids=z["ids"],tick=row["tick"],pairs=pairs,phase=phase,
         marks=marks,**memory)
    if first:
        for task in TASKS:
            t,inv,mix = (forecast[task+k] for k in ("","_swap","_merged"))
            j = np.arange(len(marks))
            eq(t[:,0],.5)
            for a in (0,1):
                eq(t[j,:,marks[pairs[a]],:,BLEND],inv[j,:,marks[pairs[1-a]]])
            collide = marks[pairs[0]] == marks[pairs[1]]
            eq(t[j,:,marks[pairs[0]],:,BLEND][collide],mix[collide])
        save(folder/"forecast"/name,ids=z["ids"],tick=CUT,ages=AGES,
             models=cues.MODELS,**forecast)
    files = ("view","social","forecast") if first else ("view","social")
    return dict(row,**{f+"_hash":digest(folder/f/name) for f in files},
                previous_social="" if first else fore["social_hash"])
