"""Practise the first successful procedure per visible pair during ordinary visits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json

from panel_life import life
from self_life import COUPLED_ROOT, SOURCES
from freeplay import PanelWorkshop
from visits import observe, read, stream
from refinement import Practice

START, END = 450, 618
ROOT = life.visits.OUT / "refine" / "lives"
LIMIT = 32


class RefiningWorkshop(PanelWorkshop):
    def __init__(self, key, history, recent):
        super().__init__(key, history + recent)
        self.practice = {}
        self.origins = {}
        for row in recent:
            pair = int(row["first"]), int(row["second"])
            if row["hit"] == "1" and pair not in self.practice:
                self.practice[pair] = Practice(key, row)
                self.origins[pair] = int(row["i"])

    def __call__(self, tick, site):
        stock = stream(42, self.key, tick, site + 1)
        n = 12
        cut = int(stock.choice((3, 5, 7, 9)))
        a, b = map(int, stock.integers(2, size=2))
        seed = int(stock.integers(1, 2**31))
        view = observe(n, cut, a, b, "rows", self.key)
        pair = view.first, view.second
        training = self.practice.get(pair)
        if training is None or training.count >= LIMIT:
            changed = super().__call__(tick, site)
            row = self.audit[-1]
            row.update(attempt=0, arm="", hit="", target="", source_i="")
        else:
            path, info = training.trial(n, cut, a, b, seed, grain="rows")
            row = dict(key=self.key, i=len(self.book), tick=tick, site=site, n=n,
                       cut=cut, a=a, b=b, seed=seed, count=len(path),
                       steps=json.dumps(path, separators=(",", ":")), **info,
                       attempt=training.count, target=json.dumps(training.target),
                       source_i=self.origins[pair])
            for edge in path:
                self.explorer.see(edge)
            self.book.append(path)
            self.audit.append(row)
            effect = path[-1].after[3:]
            changed = effect != self.last[site]
            self.last[site] = effect
        row.update(first=view.first, second=view.second)
        return bool(changed)

    def winners(self, branch):
        return [dict(branch=branch, key=self.key, first=x, second=y,
                     source_i=self.origins[x, y], count=p.count, winner=p.winner)
                for (x, y), p in sorted(self.practice.items())]


def run_branch(branch, root=ROOT, resume=False):
    person = life.identity(branch)
    folder = root / str(branch)
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / f"day{END}.npz"
    audit = state.with_suffix(".csv")
    daily = folder / "daily.csv"
    winners = folder / "winners.csv"
    if state.exists():
        if not resume:
            raise FileExistsError(f"{state} already exists. Use --resume.")
    else:
        source = COUPLED_ROOT / str(branch) / f"day{START}.npz"
        shop = RefiningWorkshop(person["key"], read(SOURCES[branch].with_suffix(".csv")),
                                read(source.with_suffix(".csv")))
        p = life.restore_person(source, shop)
        assert p.tick == START * life.DAY and shop.practice
        assert (p.seed, p.ids[0], p.arm) == (person["seed"], person["id"], person["arm"])
        log = [life.day_record(p, shop, person) for _ in range(END - START)]
        life.save_rows(audit, shop.audit)
        life.save_rows(daily, log)
        life.save_rows(winners, shop.winners(branch))
        temp = state.with_suffix(".tmp.npz")
        p.save(temp)
        temp.replace(state)
    log, visits = read(daily), read(audit)
    assert len(log) == END - START and int(log[-1]["day"]) == END
    assert len(visits) == life.totals(log)["visits"]
    trials = [r for r in visits if int(r["attempt"])]
    assert len(trials) == sum(int(r["count"]) for r in read(winners))
    summary = dict(**person, days=len(log), alive=int(log[-1]["alive"]),
                   energy=float(log[-1]["energy"]), **life.totals(log),
                   attempts=len(trials), hit=sum(int(r["hit"]) for r in trials))
    life.save_rows(folder / "summary.csv", [summary])
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    branches = sorted({int(r["branch"]) for r in read(COUPLED_ROOT / "repeat.csv") if int(r["hit"])})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(run_branch, resume=args.resume), branches))
    life.save_rows(ROOT / "summary.csv", rows)
    for table in ("daily.csv", "winners.csv"):
        life.save_rows(ROOT / table, [r for b in branches for r in read(ROOT / str(b) / table)])
    total = dict(branches=len(rows), **life.totals(rows),
                 **{k: sum(r[k] for r in rows) for k in ("days", "alive", "attempts", "hit")})
    life.save_rows(ROOT / "total.csv", [total])
    print(total)
