"""Rotate feedback command sequences one card forward within a fixed cut."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

import aims
from evidence03 import uncertainty
from freeplay import decode
from refinement import replay
from steady import ROOT, controlled, lives, marks
from visits import read, stream, write

DEST = ROOT / "response"
SCORES = ("feedback", "borrowed", "ever")


def identity(row):
    return int(row["key"]), *marks(row)


def jobs(group):
    by_pair = defaultdict(list)
    for row in read(ROOT / group / "cards.csv"):
        by_pair[row["branch"], identity(row)].append(row)
    for source, history, winner in (controlled() if group == "controlled" else lives()):
        branch = winner["branch"] if winner else ""
        yield group, source, history, winner, by_pair.pop((branch, identity(source)))
    assert not by_pair


def evaluate(job):
    group, source, history, winner, rows = job
    key, first, second = identity(source)
    a, b = int(source["a"]), int(source["b"])
    if winner is None:
        n, cuts, grain = 16, [4, 6, 10, 12], "shift"
    else:
        n, cuts, grain = 12, [3, 5, 7, 9], "rows"
    plan = aims.make_plan(key, list(map(decode, history)), (first, second), coupled=True)
    plan["policies"] = {"hit": plan["policies"]["hit"]}
    target = plan["target"]
    assert target == decode(source)[-1].after[3:] and int(source["hit"]) == 1
    meta = dict(branch=winner["branch"] if winner else "", key=key, first=first,
                second=second, source_i=source.get("i", ""), card=source.get("card", ""),
                n=n, a=a, b=b, grain=grain, target=json.dumps(target))
    rows.sort(key=lambda r: int(r["rep"]))
    assert len(rows) == 64
    sequences = []
    cards = []
    for rep, row in enumerate(rows):
        cut = cuts[rep % len(cuts)]
        seed = int(stream(103, key, first, second, rep).integers(1, 2**31))
        fixed = dict(meta, rep=rep, cut=cut, seed=seed)
        assert all(row[k] == str(v) for k, v in fixed.items()), fixed
        path, result = aims.attempt(key, plan, n, cut, a, b, seed, grain)
        assert result["hit"] == int(row["feedback"]) == int(path[-1].after[3:] == target), fixed
        commands = [edge.move for edge in path]
        sequences.append(commands)
        cards.append(dict(group=group, **fixed, steady_feedback=int(row["feedback"]),
                          feedback=result["hit"], commands=json.dumps(commands)))

    # Advancing four reps picks the next card of this cut, including wraparound.
    for card in cards:
        donor = (card["rep"] + len(cuts)) % len(cards)
        assert cards[donor]["cut"] == card["cut"] and cards[donor]["seed"] != card["seed"]
        path, hit = replay(key, sequences[donor], target, n, card["cut"], a, b, card["seed"], grain)
        assert [edge.move for edge in path] == sequences[donor]
        first_hit = next((i for i, edge in enumerate(path, 1) if edge.after[3:] == target), 0)
        card.update(donor_rep=donor, donor_seed=cards[donor]["seed"], borrowed=hit,
                    first_hit=first_hit, ever=int(bool(first_hit)))
    rates = {s: sum(card[s] for card in cards) / len(cards) for s in SCORES}
    return dict(group=group, **meta, tests=len(cards), **rates,
                feedback_minus_borrowed=rates["feedback"] - rates["borrowed"],
                feedback_minus_ever=rates["feedback"] - rates["ever"],
                ever_minus_borrowed=rates["ever"] - rates["borrowed"]), cards


def run(workers):
    rates, cards = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for group, count in (("life_checks", 10), ("controlled", 44)):
            batch = list(jobs(group))
            assert len(batch) == count
            for row, tests in pool.map(evaluate, batch):
                rates.append(row)
                cards.extend(tests)
                print(row, flush=True)
            write(DEST / "rates.csv", rates)
            write(DEST / "cards.csv", cards)
    controls = [r for r in rates if r["group"] == "controlled"]
    assert len({r["key"] for r in controls}) == 44
    contrasts = []
    for baseline in ("borrowed", "ever"):
        delta = np.array([r["feedback"] - r[baseline] for r in controls])
        contrasts.append(dict(comparison=baseline, **uncertainty(delta)))
    write(DEST / "contrasts.csv", contrasts)
    print(contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args().workers)

