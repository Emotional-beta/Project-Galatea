"""Retest frozen procedures and the pre-practice feedback plan on shared fresh stock."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from visits import OUT, read, stream, write
import aims
from evidence03 import uncertainty
from freeplay import decode
from refinement import Practice, replay
import numpy as np

LINKED = OUT / "aim" / "linked"
ROOT = OUT / "refine"
SCORES = ("original", "retained", "random", "feedback")


def marks(row):
    return int(row["first"]), int(row["second"])


def controlled():
    history = defaultdict(list)
    for row in read(LINKED / "practice.csv"):
        history[int(row["key"])].append(row)
    successes = defaultdict(dict)
    for row in read(LINKED / "exam.csv"):
        if (row["label"], row["task"], row["hit"]) != ("coupled", "own", "1"):
            continue
        pairs = successes[int(row["key"])]
        pair = marks(row)
        if pair not in pairs or int(row["card"]) < int(pairs[pair]["card"]):
            pairs[pair] = row
    for key, pairs in sorted(successes.items()):
        assert len(history[key]) == 36
        pair = sorted(pairs)[int(stream(101, key).integers(len(pairs)))]
        yield pairs[pair], history[key], None


def lives():
    for winner in read(ROOT / "lives" / "winners.csv"):
        branch = winner["branch"]
        audit = read(OUT / "aim" / "coupled_lives" / branch / "day450.csv")
        source = next(r for r in audit if r["hit"] == "1" and marks(r) == marks(winner))
        assert source["i"] == winner["source_i"] and source["key"] == winner["key"]
        yield source, read(OUT / "panel" / "lives" / branch / "day394.csv"), winner


def evaluate(job):
    source, history, saved = job
    key = int(source["key"])
    first, second = pair = marks(source)
    a, b = int(source["a"]), int(source["b"])
    if saved is None:
        n, cuts, grain = 16, [4, 6, 10, 12], "shift"
    else:
        n, cuts, grain = 12, [3, 5, 7, 9], "rows"

    training = Practice(key, source)
    original = tuple(edge.move for edge in decode(source))
    plan = aims.make_plan(key, list(map(decode, history)), pair, coupled=True)
    assert plan["target"] == training.target
    plan = dict(plan, policies={"hit": plan["policies"]["hit"]})
    path, _ = aims.attempt(key, plan, n, int(source["cut"]), a, b, int(source["seed"]), grain)
    assert path[0].move == original[0], (key, pair)

    assert len(training.arms) == 8
    random_arm = int(stream(104, key, first, second).integers(8))
    meta = dict(branch=saved["branch"] if saved else "", key=key, first=first, second=second,
                source_i=source.get("i", ""), card=source.get("card", ""), n=n, a=a, b=b,
                grain=grain, target=json.dumps(training.target), random_arm=random_arm)
    trials = []
    if saved is None:
        rng = stream(102, key)
        schedule = cuts * 8
        rng.shuffle(schedule)
        for cut in schedule:
            seed = int(rng.integers(1, 2**31))
            path, info = training.trial(n, cut, a, b, seed, grain)
            assert not info["residual"]
            trials.append(dict(meta, attempt=training.count, cut=cut, seed=seed,
                               steps=json.dumps(path, separators=(",", ":")), **info))
        count, winner = training.count, training.winner
        assert count == 32
    else:
        count, winner = int(saved["count"]), int(saved["winner"])
    meta.update(count=count, winner=winner)
    procedures = dict(original=original, retained=training.arms[winner],
                      random=training.arms[random_arm])
    cards = []
    for rep, cut in enumerate(cuts * 16):
        seed = int(stream(103, key, first, second, rep).integers(1, 2**31))
        stock = n, cut, a, b, seed, grain
        hits = {name: int(replay(key, commands, training.target, *stock)[1])
                for name, commands in procedures.items()}
        hits["feedback"] = aims.attempt(key, plan, *stock)[1]["hit"]
        cards.append(dict(meta, rep=rep, cut=cut, seed=seed, **hits))
    rates = {name: sum(r[name] for r in cards) / len(cards) for name in SCORES}
    return dict(meta, tests=len(cards), **rates), cards, trials


def run(mode, workers):
    control = mode == "controlled"
    destination = ROOT / ("controlled" if control else "life_checks")
    jobs = list(controlled() if control else lives())
    rates, cards, trials = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row, tests, practice in pool.map(evaluate, jobs):
            rates.append(row)
            cards.extend(tests)
            trials.extend(practice)
            print(len(rates), "of", len(jobs), row, flush=True)
    write(destination / "retained.csv", rates)
    write(destination / "cards.csv", cards)
    if control:
        write(destination / "training.csv", trials)
        contrasts = []
        for baseline in ("original", "random", "feedback"):
            delta = np.array([r["retained"] - r[baseline] for r in rates])
            contrasts.append(dict(comparison=baseline, **uncertainty(delta)))
        write(destination / "contrasts.csv", contrasts)
        print(contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["controlled", "lives"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.mode, args.workers)
