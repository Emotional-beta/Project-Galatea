"""004-F. Continue the same peer observations, excluding off-tree meals."""
from neighbor_life import Days, Y
from neighbor_eye import TASKS, fit, roster
from reach_base import BEGIN, SPAN, NATURAL, folder, prior_kid, np, eq, digest, read, readnp, save, token
from visit_base import OUT as OLD
from visit_peers import observe


def update_peers(row):
    """Update a complete batch in observer order from its saved physical history."""
    name, condition, block = row["file"], row["condition"], row["block"]
    assert name == token(row["seed"], row["arm"])
    begin = BEGIN + block*SPAN
    assert row["tick"] == begin+SPAN
    dest = folder(condition, block)
    prior = prior_kid(condition, block)
    if block == 0:
        src = condition if condition in NATURAL else "linked"
        rec, = [r for r in read(OLD/"archives.csv")
                if r["condition"] == src and r["file"] == name]
        assert int(rec["tick"]) == begin
        assert digest(prior/"body"/name) == rec["body_hash"]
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

    # Both the table and basket draw from stock without a visible tree removal.
    scene = dict(z, eat=z["eat"] | z["table_eat"])
    view = observe(scene, tool["kind"], body.stock, pairs, phase, marks)
    inputs = {k:view[k] for k in ("mark", "scene", *TASKS)}
    log, memory, forecast = fit(inputs, begin, previous)
    assert not forecast
    save(dest/"view"/name, ids=z["ids"], begin=begin, **view, **log)
    save(dest/"social"/name, ids=z["ids"], tick=row["tick"], pairs=pairs,
         phase=phase, marks=marks, **memory)
    return dict(row, view_hash=digest(dest/"view"/name),
                social_hash=digest(dest/"social"/name), previous_social=previous_social)
