"""Continue the day-394 panel residents with their own frozen sensory plans."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json

import panel_life
from panel_life import bind, life
from freeplay import PanelWorkshop
from effects import readings
from visits import observe, read, stream
import aims

START = 394
DAYS = 56
ROOT = life.visits.OUT / "aim" / "lives"
COUPLED_ROOT = ROOT.with_name("coupled_lives")
SOURCES = [panel_life.ROOT / str(i) / f"day{START}.npz" for i in range(len(life.PEOPLE))]
SCORES = ("hit", "shuffled", "chance", "literal")


class SelfWorkshop(PanelWorkshop):
    def __init__(self, key, history, coupled=False):
        super().__init__(key, history)
        self.seen = readings(self.book)
        self.intended = set()
        self.tries = Counter()
        self.hits = Counter()
        planner = partial(aims.make_plan, coupled=True) if coupled else aims.make_plan
        self.plans = {pair: planner(key, self.book, pair)
                      for pair in product(range(2), repeat=2)}

    def __call__(self, tick, site):
        stock = stream(42, self.key, tick, site + 1)
        n = 12
        cut = int(stock.choice((3, 5, 7, 9)))
        a, b = map(int, stock.integers(2, size=2))
        seed = int(stock.integers(1, 2**31))
        view = observe(n, cut, a, b, "rows", self.key)
        pair = view.first, view.second
        plan = self.plans[pair]
        target = plan["target"]
        active = target is not None and self.tries[pair] < 8 and self.hits[pair] < 3
        if active:
            target = tuple(target)
            novel = int(target not in self.seen)
            first_intent = int(target not in self.intended)
            self.intended.add(target)
            self.tries[pair] += 1
            path, result = aims.attempt(self.key, plan, n, cut, a, b, seed, grain="rows")
            assert result["hit"] == any(edge.after[3:] == target for edge in path)
            self.hits[pair] += result["hit"]
            row = dict(key=self.key, i=len(self.book), tick=tick, site=site, n=n,
                       cut=cut, a=a, b=b, seed=seed, count=len(path),
                       steps=json.dumps(path, separators=(",", ":")), **result)
            for edge in path:
                self.explorer.see(edge)
            self.book.append(path)
            self.audit.append(row)
            effect = path[-1].after[3:]
            changed = effect != self.last[site]
            self.last[site] = effect
        else:
            changed = super().__call__(tick, site)
            path, row = self.book[-1], self.audit[-1]
            assert (row["cut"], row["a"], row["b"], row["seed"]) == (cut, a, b, seed)
            row.update(dict.fromkeys((*SCORES, "fallback"), ""))
        row.update(first=view.first, second=view.second, attempt=self.tries[pair] if active else 0,
                   target=json.dumps(target) if active else "", forecast=plan["forecast"] if active else "",
                   novel=novel if active else "", first_intent=first_intent if active else "")
        self.seen.update(readings([path]))
        return bool(changed)


def run_branch(branch, root=None, resume=False, coupled=False):
    if root is None:
        root = COUPLED_ROOT if coupled else ROOT
    folder = root / str(branch)
    source = SOURCES[branch]

    def workshop(key, history):
        assert not history
        shop = SelfWorkshop(key, read(source.with_suffix(".csv")), coupled=coupled)
        plans = [dict(branch=branch, key=key, first=x, second=y, history=len(shop.book),
                      target=json.dumps(p["target"]) if p["target"] is not None else "",
                      forecast=p["forecast"], **({"bond": p.get("bond", "")} if coupled else {}))
                 for (x, y), p in shop.plans.items()]
        life.save_rows(folder / "plans.csv", plans)
        return shop

    run = bind(life.run_branch, START=START, PEOPLE=SOURCES,
               load_person=life.restore_person, Workshop=workshop)
    return run(branch, root, DAYS, DAYS, resume)


def summarize(rows, root=ROOT):
    plans, first, repeat, daily = [], [], [], []
    discoveries = []
    for person in rows:
        branch = person["branch"]
        folder = root / str(branch)
        daily.extend(read(folder / "daily.csv"))
        audit = read(folder / f"day{START+DAYS}.csv")
        frozen = read(folder / "plans.csv")
        # Count a sensation once per resident, including discoveries during play
        # or on the way to another target.
        found = {}
        for r in audit:
            for step, (_, _, after) in enumerate(json.loads(r["steps"]), 1):
                target = json.dumps(after[3:])
                found.setdefault(target, (r["tick"], step, int(r["target"] == target)))
        for target in sorted({p["target"] for p in frozen if p["target"]}):
            tick, step, intended = found.get(target, ("", "", ""))
            trials = [r for r in audit if r["target"] == target]
            discoveries.append(dict(branch=branch, key=person["key"], target=target,
                                    tick=tick, step=step, intended=intended, attempts=len(trials),
                                    hits=sum(int(r["hit"]) for r in trials)))
        for plan in frozen:
            plans.append(plan)
            trials = [r for r in audit if int(r["attempt"]) and
                      (r["first"], r["second"]) == (plan["first"], plan["second"])]
            initial = trials[0] if trials else {}
            first.append(dict(plan, **{k: initial.get(k, "") for k in
                                       ("i", "tick", "site", "novel", "first_intent", *SCORES)}))
            totals = {k: sum(int(r[k]) for r in trials) for k in SCORES}
            repeat.append(dict(plan, attempts=len(trials), repeated=int(totals["hit"] >= 2),
                               **totals))
    for name, table in (("daily", daily), ("summary", rows), ("plans", plans),
                        ("first", first), ("repeat", repeat), ("discoveries", discoveries)):
        life.save_rows(root / f"{name}.csv", table)
    total = dict(branches=len(rows), days=sum(r["days"] for r in rows),
                 alive=sum(r["alive"] for r in rows), **life.totals(rows),
                 attempts=sum(r["attempts"] for r in repeat),
                 **{k: sum(r[k] for r in repeat) for k in SCORES})
    life.save_rows(root / "total.csv", [total])
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--coupled", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        job = partial(run_branch, resume=args.resume, coupled=args.coupled)
        rows = list(pool.map(job, range(len(SOURCES))))
    print(summarize(rows, COUPLED_ROOT if args.coupled else ROOT))
