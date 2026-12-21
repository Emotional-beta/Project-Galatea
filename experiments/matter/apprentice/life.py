"""Continue the eight day-226 lives. Each dayN.csv contains only that segment."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

# Windows workers inherit Eden's search paths, including another visits.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import visits
from garden_adapter import DAY, PEOPLE, load_person, restore_person
from mind import Feel
import numpy as np

ROOT = visits.OUT / "lives"
START = 226
COUNTS = ("meals", "sleep", "visits", "garden", "wheel", "bell", "opportunities")


def identity(branch):
    _, seed, who, arm = PEOPLE[branch].stem.split("-")
    key = 300000 + int(seed) * 1000 + int(who)
    return dict(branch=branch, key=key, seed=int(seed), id=int(who), arm=arm)


class Workshop:
    def __init__(self, key, history):
        self.key = key
        self.book = []
        self.last = [Feel(0, 0)] * 4
        self.audit = []
        for row in history:
            assert int(row["key"]) == key and int(row["i"]) == len(self.book)
            memory = visits.event(row)
            self.book.append(memory)
            self.last[int(row["site"])] = memory.feel

    def __call__(self, tick, site):
        memory, row = visits.new_trial(self.key, len(self.book), self.book,
                                       policy="play", tick=tick, site=site)
        changed = memory.feel != self.last[site]
        self.last[site] = memory.feel
        self.book.append(memory)
        self.audit.append(row)
        return bool(changed)


def day_record(p, shop, person):
    tick = p.tick
    meals = sleep = opportunities = 0
    counts = [0] * 4
    before = len(shop.book)
    diet = int(p.y.diet[0])
    for _ in range(DAY):
        action = p.step()[0, 5]
        meals += int(action in (11, 12))
        sleep += int(action == 13)
        site, left, right, kind, _ = p.latest[0]
        opportunities += int(3 in (left, right))
        if kind >= 0:
            counts[kind] += 1
            if kind == 3:
                row = shop.audit[-1]
                assert (row["tick"], row["site"]) == (p.tick - 1, site)
    assert counts[3] == len(shop.book) - before <= opportunities
    assert meals == int(p.y.diet[0]) - diet
    assert p.tick == tick + DAY
    elapsed = p.tick if p.death[0] < 0 else p.death[0]
    np.testing.assert_array_equal(p.y.at, p.startAt + elapsed * 600)
    np.testing.assert_allclose(p.y.energy, p.startE + p.totalgain - p.spill - p.spent,
                               atol=1e-7, rtol=0)
    return dict(**person, day=p.tick // DAY, alive=int(p.alive[0]), meals=meals,
                sleep=sleep, energy=float(p.y.energy[0]), visits=counts[3],
                garden=counts[0], wheel=counts[1], bell=counts[2], opportunities=opportunities)


def totals(rows):
    return {k: sum(int(row[k]) for row in rows) for k in COUNTS}


def save_rows(path, rows):
    temp = path.with_suffix(".tmp")
    if rows:
        visits.write(temp, rows)
    else:  # A whole segment may pass without a visit.
        temp.write_bytes(b"")
    temp.replace(path)


def run_branch(branch, root=ROOT, days=112, segment=28, resume=False):
    person = identity(branch)
    folder = root / str(branch)
    folder.mkdir(parents=True, exist_ok=True)
    daily = folder / "daily.csv"
    log = visits.read(daily) if resume and daily.exists() else []
    history = []
    previous = None
    for start in range(START, START + days, segment):
        end = min(start + segment, START + days)
        state = folder / f"day{end}.npz"
        audit = state.with_suffix(".csv")
        if state.exists() and not resume:
            raise FileExistsError(f"{state} already exists. Use --resume.")
        if not state.exists():
            log = log[:start - START]
            shop = Workshop(person["key"], history)
            p = (load_person(PEOPLE[branch], shop) if previous is None
                 else restore_person(previous, shop))
            assert p.tick == start * DAY
            assert (p.seed, p.ids[0], p.arm) == (person["seed"], person["id"], person["arm"])
            for _ in range(end - start):
                log.append(day_record(p, shop, person))
            save_rows(audit, shop.audit)
            save_rows(daily, log)
            # A complete checkpoint becomes visible only after both tables.
            temp = state.with_suffix(".tmp.npz")
            p.save(temp)
            temp.replace(state)
        history.extend(visits.read(audit))
        assert int(log[end - START - 1]["day"]) == end
        assert len(history) == totals(log[:end - START])["visits"]
        previous = state
    last = log[days - 1]
    result = dict(**person, days=days, alive=int(last["alive"]), energy=float(last["energy"]),
                  **totals(log[:days]))
    save_rows(folder / "summary.csv", [result])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(run_branch, resume=args.resume), range(len(PEOPLE))))
    save_rows(ROOT / "summary.csv", rows)
    total = dict(branches=len(rows), days=sum(r["days"] for r in rows),
                 alive=sum(r["alive"] for r in rows), **totals(rows))
    save_rows(ROOT / "total.csv", [total])
    print(total)


if __name__ == "__main__":
    main()
