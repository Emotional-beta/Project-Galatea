"""004-G. Keep the original households together with the visitor window shut."""
import json

import reach_base as R
from canopy_base import BEGIN, END, BLOCKS, SPAN, CODE, seniors
from elder import Orchard, archive, read_world, validate
from elders_neighbors import FILES
from reach_house import ARM_SHAPE, verify_files as verify_reach
from reach_base import batches, digest, eq, np, read, readnp, save, token
from visit_world import trial

assert BEGIN == R.END == 145872 and BLOCKS == 4 and SPAN == 24*R.DAY
assert END == BEGIN + BLOCKS*SPAN


def done(b, name):
    return seniors(b)/"done"/(name+".json")


def verify_files(row):
    b, name = int(row["block"]), row["file"]
    assert 0 <= b < BLOCKS and name == token(int(row["seed"]), row["arm"])
    assert int(row["tick"]) == BEGIN + (b+1)*SPAN
    assert int(row["visitors"]) == 0 and row["window"] == ""
    assert row["code"] == digest(CODE)
    for key in [*FILES, "counter"]:
        assert row[key] == digest(seniors(b)/key/name), (name, b, key)


def origin():
    rows = read(R.OUT/"elders.csv")
    index = {r["file"]: r for r in rows}
    assert len(rows) == len(index) == 42 and sum(int(r["n"]) for r in rows) == 5091
    assert set(index) == {token(*job) for job in batches("all", True)}
    return index


def load(seed, arm, b, row):
    name = token(seed, arm)
    assert (int(row["seed"]), row["arm"], row["file"]) == (seed, arm, name)
    if b == -1:
        assert int(row["block"]) == R.BLOCKS-1
        verify_reach(row)
        folder = R.seniors(R.BLOCKS-1)
    else:
        assert int(row["block"]) == b
        verify_files(row)
        folder = seniors(b)
    world = read_world(seed, arm, folder)
    p, dev = world[0], world[-1]
    counter = readnp(folder/"counter"/name)
    assert int(row["tick"]) == p.tick == counter["tick"] == BEGIN + (b+1)*SPAN
    assert len(p.ids) == int(row["n"]) and (p.alive & (p.y.energy > 0)).all()
    assert int(row["unfinished"]) == (dev["last"] >= 0).sum()
    assert int(row["loaded"]) == dev["basket"].sum()
    assert counter["body_hash"] == row["body"]
    eq(counter["ids"], p.ids)
    assert counter["wheel"].shape == (len(p.ids), *ARM_SHAPE)
    return world, counter["wheel"]


def advance(job):
    seed, arm, b = job
    name = token(seed, arm)
    dest, flag = seniors(b), done(b, name)
    prev = (json.loads(done(b-1, name).read_text(encoding="utf8")) if b
            else origin()[name])
    world, wheel = load(seed, arm, b-1, prev)
    if flag.exists():
        row = json.loads(flag.read_text(encoding="utf8"))
        assert row["file"] == name and row["block"] == b and row["previous_body"] == prev["body"]
        verify_files(row)
        return row

    code = digest(CODE)
    p, _, eyes, _, _, room, _, dev = world
    clock, calories = p.y.at.copy(), p.calories.copy()
    t = Orchard(p, SPAN, eyes, room, dev).advance(p)
    assert p.tick == BEGIN + (b+1)*SPAN
    validate(p, t, room, dev)
    eq(t.trace[:, :2, 12], calories)
    assert (t.trace[..., 6] > 0).all()
    archive(world, t, dest, name)
    trial(p, t, dest, name)
    new = read_world(seed, arm, dest)
    assert new[0].tick == p.tick
    eq(new[0].ids, p.ids)
    eq(new[0].y.at, clock + SPAN*600)
    eq(new[0].calories, p.calories)
    eq(new[2]["h"], t.h)
    for key in ("mate", "marks"):
        eq(new[2][key], eyes[key])
    for key, value in t.state_tool().items():
        eq(new[-1][key], value)
    parts = {k: digest(dest/k/name) for k in FILES}
    save(dest/"counter"/name, ids=p.ids, tick=p.tick, body_hash=parts["body"], wheel=wheel)
    row = dict(seed=seed, arm=arm, block=b, file=name, tick=p.tick, n=len(p.ids), visitors=0,
               lowest=float(t.trace[..., 6].min()), unfinished=int((t.last >= 0).sum()),
               loaded=int(t.basket.sum()), code=code, previous_body=prev["body"],
               counter=digest(dest/"counter"/name), window="", **parts)
    assert code == digest(CODE)
    flag.parent.mkdir(exist_ok=True, parents=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(row), encoding="utf8")
    tmp.replace(flag)
    print("elder", name, b+1, p.tick, flush=True)
    return row


def check_chain(rows):
    initial = origin()
    n = len(initial)
    assert len(rows) == BLOCKS*n
    periods = []
    for b in range(BLOCKS):
        group = {r["file"]: r for r in rows[b*n:(b+1)*n]}
        assert group.keys() == initial.keys()
        periods.append(group)
    for name, prev in initial.items():
        seed, arm = int(prev["seed"]), prev["arm"]
        old, wheel = load(seed, arm, -1, prev)
        for b, group in enumerate(periods):
            row = group[name]
            flag = json.loads(done(b, name).read_text(encoding="utf8"))
            assert {k: str(v) for k, v in row.items()} == {k: str(v) for k, v in flag.items()}
            assert row["previous_body"] == prev["body"]
            new, held = load(seed, arm, b, row)
            eq(held, wheel)
            p = new[0]
            eq(p.ids, old[0].ids)
            eq(p.y.at, old[0].y.at + SPAN*600)
            for key in ("mate", "marks"):
                eq(new[2][key], old[2][key])
            for key in ("side", "site", "rule", "kind"):
                eq(new[-1][key], old[-1][key])
            with np.load(seniors(b)/"trial"/name) as log:
                assert log["begin"] == old[0].tick
                eq(log["ids"], p.ids)
                eq(log["loaded"][:, 0], old[-1]["basket"])
                phase, op = log["phase"], log["op"]
                eq(phase[:, 0] == 1, (old[-1]["last"] >= 0) & (phase[:, 0] >= 0))
                eq(new[-1]["last"], np.where(phase[:, -1] == 0, op[:, -1], -1))
                energy = log["energy"]
                assert energy.shape == (len(p.ids), SPAN)
                assert float(energy.min()) == float(row["lowest"]) > 0
                eq(energy[:, -1], p.y.energy)
            with np.load(seniors(b)/"raw"/"main"/name) as raw:
                assert "table_turn" not in raw.files
                eq(raw["pos"][:, 0], old[0].y.pos)
                eq(raw["final_pos"], p.y.pos)
                eq(raw["food"][:, :2], old[0].calories)
                eq(raw["energy"], energy)
                eq(raw["h0"], old[2]["h"])
            old, prev = new, row
