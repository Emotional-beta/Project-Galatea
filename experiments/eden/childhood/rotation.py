"""Rotate the reliable hint key or keep it in place with equal demonstrations."""
import csv
from concurrent.futures import ProcessPoolExecutor

if __package__:
    from . import effort as e
else:
    import effort as e

np = e.np
PERIOD, DEMOS = 60, 24


def lamps(key, answer, noise):
    return np.where(key[..., None] == np.arange(2), answer[..., None], noise[..., None])


def demonstrate(key, rng):
    # Only the environment knows which key is wired to the target.
    answer, noise = rng.integers(2, size=(2, DEMOS, len(key)), dtype=np.int8)
    return (lamps(key, answer, noise) == answer[..., None]).sum(0)


def agreement(hits, count):
    return (2 * hits - count) / (count + 2)


def childhood(seed, n, changing, rotate, replay=None, steps=e.STEPS):
    rate, temp, key = e.people(seed, n)
    rng, tables, wiring, demo = (e.stream(seed, j) for j in (1, 4, 6, 7))
    actions = e.stream(seed, 2 if replay is None else 3)
    i = np.arange(n)
    w = np.zeros((n, 2, 4))
    memory = np.full((n, e.SYMBOLS), -1, dtype=np.int8)
    times = np.empty((steps, n), dtype=np.int8)
    for t in range(steps):
        if t == 0 or (changing and t % 120 == 0):
            rule = tables.integers(2, size=memory.shape, dtype=np.int8)
            memory.fill(-1)
        if t % PERIOD == 0:
            if rotate and t:
                key = wiring.integers(2, size=n)
            hits = demonstrate(key, demo)
        cue = rng.integers(e.SYMBOLS, size=n)
        answer = rule[i, cue]
        remembered = memory[i, cue]
        known = (remembered >= 0).astype(int)
        noise, guess = rng.integers(2, size=(2, n))
        x = agreement(hits, DEMOS + t % PERIOD)
        a, value = e.choose(w, temp, known, x, actions.random(n))
        lights = lamps(key, answer, noise)
        hint = lights[i, a % 2]
        prediction = np.where(known, remembered, np.where(a == 2, guess, hint))
        times[t] = (np.where(prediction == answer, 6 + 6 * (a != 2), 54)
                    if replay is None else replay[t])
        e.learn(w, rate, known, x, a, value, (54 - times[t]) / 48)
        memory[i, cue] = answer
        hits += lights == answer[:, None]
    return w, times, key


def adult(seed, w, last, reveal=True):
    n = len(w)
    rate, temp, _ = e.people(seed, n)
    rng, demo, stimuli = (e.stream(seed, j) for j in (5, 8, 9))
    known = np.repeat([0, 1, 0, 1], n)
    keys = np.concatenate([last, last, 1 - last, 1 - last])
    state = np.tile(w, (4, 1, 1))
    rate, temp = np.tile(rate, 4), np.tile(temp, 4)
    first = demonstrate(last, demo)
    hits = np.concatenate([first, first, first[:, ::-1], first[:, ::-1]])
    rows = []
    for start, stop in (e.WINDOWS if reveal else e.WINDOWS[:1]):
        counts = np.zeros((4, 3))
        for t in range(start, stop):
            x = agreement(hits, DEMOS + t if reveal else DEMOS)
            a, value = e.choose(state, temp, known, x, np.tile(rng.random(n), 4))
            e.learn(state, rate, known, x, a, value, 0.)
            if reveal:
                answer, noise = stimuli.integers(2, size=(2, n))
                hits += lamps(keys, np.tile(answer, 4), np.tile(noise, 4)) == np.tile(answer, 4)[:, None]
            outcomes = np.stack([a == keys, a == (1 - keys), a == 2], axis=1)
            counts += outcomes.reshape(4, n, 3).sum(1)
        rows.append(counts.reshape(2, 2, 3) / (n * (stop - start)))
    return np.array(rows)


def batch(seed):
    rows = []
    for rotate in (False, True):
        groups = []
        for changing in (False, True):
            times = None
            for replay in (False, True):
                w, meals, last = childhood(seed, e.N, changing, rotate, times)
                if replay:
                    np.testing.assert_array_equal(times, meals)
                times = meals
                groups.append(np.concatenate([adult(seed, w, last), adult(seed, w, last, False)]))
        rows.append(groups)
    return rows


def report(data):
    e.OUT.mkdir(exist_ok=True)
    with (e.OUT / "rotation_batches.csv").open("w", newline="", encoding="utf8") as f, (
            e.OUT / "rotation_summary.csv").open("w", newline="", encoding="utf8") as g:
        raw, summary = csv.writer(f), csv.writer(g)
        cols = ["start", "end", "reveal", "flip"]
        raw.writerow([*cols, "seed", "rotate", "group", "known", "hint", "noise", "skip"])
        summary.writerow([*cols, "wiring", "group", "measure_pp", "mean", "low", "high", "first8", "last8"])
        for t, (start, stop) in enumerate((*e.WINDOWS, e.WINDOWS[0])):
            for flip in range(2):
                row = [start + 1, stop, int(t < len(e.WINDOWS)), flip]
                y = data[:, :, :, t, flip]
                for b, seed in enumerate(e.SEEDS):
                    for r, group, k in np.ndindex(2, 4, 2):
                        raw.writerow([*row, seed, r, e.GROUPS[group], k, *y[b, r, group, k]])
                gap = y[..., 0, :] - y[..., 1, :]
                for name, v in (("hint_unknown", y[..., 0, 0]), ("noise_unknown", y[..., 0, 1]),
                                ("hint_known", y[..., 1, 0]), ("noise_known", y[..., 1, 1]),
                                ("query_gap", -gap[..., 2]), ("selective", gap[..., 0] - gap[..., 1])):
                    for mode, z in (("stationary", v[:, 0]), ("rotate", v[:, 1]), ("delta", v[:, 1] - v[:, 0])):
                        for group, vals in [*zip(e.GROUPS, z.T), ("fixed_net", z[:, 0] - z[:, 1]),
                                            ("changing_net", z[:, 2] - z[:, 3])]:
                            summary.writerow([*row, mode, group, name, *e.interval(vals * 100)])


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        report(np.array(list(pool.map(batch, e.SEEDS))))
