"""Exploratory D0 reversal, identical random streams to the preregistered test."""
from study import TEST, ARMS, DAY, load, live, recover, readout, np, bootstrap, write
from followup import fit30, code


def decoder(p, name, book):
    if name != "two30":
        return recover(p, name, {})
    q = recover(p, "ref", {})
    q.brain[:] = book[code(p.belief)]
    q.belief[:] = readout(q.brain)
    return q


if __name__ == "__main__":
    book = fit30()
    rows = []
    for seed in TEST:
        boot = np.random.default_rng([321, seed]).integers(256, size=(2000, 256))
        data = [live(load(seed, a), book, DAY, ("ref", "two30", "swap", "fp16"), decoder)
                for a in ARMS]
        for name in data[0]:
            for metric in data[0][name]:
                x = np.mean([arm[name][metric] for arm in data], 0)
                avg, lo, hi, _, _ = bootstrap(x, boot)
                rows.append(dict(seed=seed, method=name, metric=metric, mean=avg, lo=lo, hi=hi))
    write("extra_day", rows)
