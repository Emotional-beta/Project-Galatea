"""004-E. Keep the 004-D peer windows running independently of elder visits."""
from neighbor_life import np, eq, Days, Y, digest, read, readnp, save, token
from neighbor_eye import TASKS, fit, following, roster, timetable, visible, world
from visit_base import BEGIN, OLD, SPAN, DAY, folder


# Same view fields as neighbor_eye.observe. The 004-D test rotation continues
# unchanged because its 16 days and each subsequent 24 days span whole cycles.
def observe(z, kind, stock, pairs, phase, marks):
    """Sample at the opening of t. Fruit is seen at its end, movement at t+1."""
    pos, trace = z["pos"], z["trace"]
    n, steps = pos.shape
    begin = int(z["begin"])
    assert steps == SPAN and begin >= BEGIN and (begin-BEGIN) % SPAN == 0
    idx = np.arange(n)[:,None]
    t = np.arange(steps)
    slot = timetable(phase,steps,testing=True)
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
    assert (move[~both] == -1).all() and not both[:,DAY-1::DAY].any()
    assert (fruit[~see] == -1).all() and (mark[~see] == -1).all()
    return dict(mark=mark, swap=swap, scene=np.broadcast_to(
                    ((t%DAY)//36).astype("i1"),pos.shape),
                fruit=fruit, move=move, actor=np.where(see,actor,-1).astype("i1"),
                slot=slot, both=both, eligible=eligible, fruit_test=fruit_test,
                own_fruit=meal, own_move=own_move)


def update_peers(row):
    """Update a complete batch in observer order from its saved physical history."""
    name, condition, block = row["file"], row["condition"], row["block"]
    assert name == token(row["seed"], row["arm"])
    begin = BEGIN + block*SPAN
    assert row["tick"] == begin+SPAN
    dest = folder(condition, block)
    if block == 0:
        src = "linked" if condition in ("blind", "replay") else condition
        prior = OLD/"natural"/"children"/src
        rec, = [r for r in read(OLD/"archives.csv")
                if r["condition"] == src and r["file"] == name]
        assert int(rec["tick"]) == begin
        assert digest(prior/"body"/name) == rec["body_hash"]
    else:
        prior = folder(condition, block-1)
    previous_social = digest(prior/"social"/name)
    if block == 0:
        assert previous_social == rec["social_hash"]
    previous = readnp(prior/"social"/name)
    body = Days.load(prior/"body"/name)
    assert previous["tick"] == body.tick+Y["days_start"] == begin
    assert body.seed == row["seed"] and body.arm == row["arm"]
    for task in TASKS:
        assert (previous[task+"_pages"]["tick"] < begin).all()

    for key in ("raw", "tool"):
        assert digest(dest/key/name) == row[key+"_hash"]
    z = readnp(dest/"raw"/name)
    tool = readnp(dest/"tool"/name)
    assert z["begin"] == begin and tool["tick"] == row["tick"]
    assert tool["local_tick"]+Y["days_start"] == row["tick"]
    records, pairs, phase, marks = roster(row["seed"])
    assert len(marks) == row["n"] and z["pos"].shape == (len(marks), SPAN)
    for ids in (body.ids, previous["ids"], z["ids"], tool["ids"]):
        eq(ids, np.arange(len(marks)))
    eq(tool["site"], [24-int(r["site"]) for r in records])
    eq(tool["kind"], [int(r["kind"]) for r in records])
    eq(previous["marks"], marks)
    eq(previous["pairs"], pairs)
    eq(previous["phase"], phase)

    view = observe(z, tool["kind"], body.stock, pairs, phase, marks)
    inputs = {k:view[k] for k in ("mark", "scene", *TASKS)}
    log, memory, forecast = fit(inputs, begin, previous)
    assert not forecast
    save(dest/"view"/name, ids=z["ids"], begin=begin, **view, **log)
    save(dest/"social"/name, ids=z["ids"], tick=row["tick"], pairs=pairs,
         phase=phase, marks=marks, **memory)
    return dict(row, view_hash=digest(dest/"view"/name),
                social_hash=digest(dest/"social"/name), previous_social=previous_social)
