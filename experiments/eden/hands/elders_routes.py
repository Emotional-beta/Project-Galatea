"""Continue the natural elder households from the end of day 746."""
import argparse
import json

from meeting import (DAY, PARTS, ROOT, Orchard, archive, batches,
                     check_snapshot, csvout, digest, np, read, read_world,
                     run_jobs, save, token, validate)

DAYS = 21
B = ROOT/"results"/"timing"
MAIN = B/"natural"/"elders"
OUT = ROOT/"results"/"routes"
LOCK = OUT/"design.sha256"
FOLDER = OUT/"natural"/"elders"
BEGIN = 746*DAY
END = BEGIN + DAYS*DAY
SOURCE = PARTS + ["tool", "trial", "raw/main"]
FILES = SOURCE + ["events/main", "raw/old", "raw/relay", "forks", "bites"]


def advance(job):
    seed, arm = job
    name = token(seed, arm)
    src, = [r for r in read(B/"elders.csv") if r["file"] == name]
    assert int(src["tick"]) == BEGIN
    for key in SOURCE:
        assert digest(MAIN/key/name) == src[key]
    flag = FOLDER/"done"/(name+".json")
    design = digest(LOCK)
    if flag.exists():
        row = json.loads(flag.read_text(encoding="utf8"))
        assert row["file"] == name and row["tick"] == END and row["design"] == design
        for key in FILES:
            assert digest(FOLDER/key/name) == row[key]
        return row
    world = read_world(seed, arm, MAIN)
    p, _, eyes, _, _, room, _, dev = world
    assert p.tick == BEGIN and len(p.ids) == int(src["n"])
    assert int((dev["last"] >= 0).sum()) == int(src["unfinished"])
    assert int(dev["basket"].sum()) == int(src["loaded"])
    clock = p.y.at.copy()
    t = Orchard(p, END-BEGIN, eyes, room, dev).advance(p)
    validate(p, t, room, dev)
    archive(world, t, FOLDER, name)
    save(FOLDER/"trial"/name, ids=p.ids, begin=BEGIN, rule=t.rule, kind=t.kind,
         site=t.site, op=t.op, loaded=t.loaded, drop=t.drop, eat=t.eat,
         close=t.in_reach, phase=t.phase, pos=t.before_position,
         energy=t.trace[..., 6], p0=t.p0, p1=t.p1, draw=t.random_tool)
    new = read_world(seed, arm, FOLDER)
    assert new[0].tick == END
    eq = np.testing.assert_array_equal
    eq(new[0].ids, p.ids)
    eq(new[0].y.at, clock + 600*(END-BEGIN))
    eq(new[2]["mate"], eyes["mate"])
    for k, v in t.state_tool().items():
        eq(new[-1][k], v)
    row = dict(seed=seed, arm=arm, file=name, n=len(p.ids), tick=p.tick,
               lowest=float(t.trace[..., 6].min()), unfinished=int((t.last>=0).sum()),
               loaded=int(t.basket.sum()), design=design)
    row.update({k: digest(FOLDER/k/name) for k in FILES})
    flag.parent.mkdir(parents=True, exist_ok=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(row), encoding="utf8")
    tmp.replace(flag)
    print(name, p.tick, flush=True)
    return row


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    check_snapshot(LOCK)
    assert BEGIN == 107424 and END == 110448
    assert all(r["design"] == digest(B/"design.sha256") for r in read(B/"elders.csv"))
    csvout(OUT/"elders.csv", run_jobs(advance, batches("all", True), args.workers))
