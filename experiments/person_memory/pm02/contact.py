"""PM02 continuation after one serialization, free day and paired forced moves."""
from argparse import ArgumentParser
from copy import deepcopy
from time import perf_counter

from common import (ARMS, DAY, TEST, TRAIN, WASH, Results, apply, assert_matched,
                    cohort, histories, np, scores, tv, write)
from codec import sizes, pack_record, restore_records

METHODS = (*sizes, "swap")


def decode(p, method):
    q = deepcopy(p)
    fmt = "full" if method == "swap" else method
    records = [pack_record(p, i, fmt) for i in range(len(p.ids))]
    restore_records(q, records, fmt)
    if method == "swap":
        groups = len(ARMS) if p.arm == "stack" else 1
        donor = np.roll(np.arange(len(p.ids)).reshape(groups, -1), 1, axis=1).ravel()
        for k in "muv":
            arr = getattr(q.y, k)
            arr[:] = arr[donor]
    return q


def contrasts(pair, st):
    a, b = pair
    out = []
    for t in range(9):
        if t:
            for p in pair:
                apply(p, "M", *st)
        out.append(scores(a, *st)[0] - scores(b, *st)[0])
    return np.stack(out)


def evaluate(p, stats):
    stats.start(p)
    original = deepcopy(p)
    trace = original.run(DAY)
    pair, st = histories(p, "wood")
    for q in pair:
        apply(q, WASH[:4], *st)
    assert_matched(*pair)
    baseline = contrasts(deepcopy(pair), st)
    for method in METHODS:
        q = decode(p, method)
        trial = q.run(DAY)
        if method == "full":
            np.testing.assert_array_equal(trial, trace)
            for i in range(len(p.ids)):
                assert pack_record(q, i, "full") == pack_record(original, i, "full")
        diff = trial[:, :, 5] != trace[:, :, 5]
        stats.add(method, "day", DAY, dict(any_diff=diff.any(1), act_diff=diff.mean(1),
                                          survived=q.alive))

        restored = tuple(decode(branch, method) for branch in pair)
        err = tv(contrasts(restored, st), baseline)  # step × row, averaged over sites
        if method == "full":
            assert not err.any()
        for step, value in ((0, err[0]), (8, err[8]), ("avg", err.mean(0))):
            stats.add(method, "wood_M", step, dict(vector_error=value))


def main(pilot):
    start = perf_counter()
    stats = Results()
    for seed in ([TRAIN] if pilot else TEST):
        evaluate(cohort(seed, n=8 if pilot else 256), stats)
        print(seed, round(perf_counter() - start, 2), "s elapsed", flush=True)
    if not pilot:
        write("contact", stats.stats)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    main(parser.parse_args().pilot)
