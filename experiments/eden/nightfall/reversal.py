"""002-I offline reversal. Run python -B reversal.py after study.py.

Each round omits two successive stages on a six-stage ring, advancing by
two per round. Each stage is taught twice or three times. Adjacent ranks
in sorted identity order share a shuffled schedule with opposite wheel/bell
order, rotating the omitted pair across ranks. Arms share schedules and
replay quantiles by identity. The probe has its own random streams.

Only lab feedback enters the copied history. -1 denotes absent date/site.
The onset index continues from each saved book for replay ageing. Grid 0
is the saved endpoint and grids 1..4 follow each round's single onset.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from study import ANSWERS, MODELS, CFG, COURSE, OUT, course, jobs, np, w
from journal import OLD, EVENT, NEW, NIGHT, SLEEP, unpack
from bench import key

PROBE = OUT / 'probe'
ROUNDS = CFG['reversal_nights']
LESSONS = CFG['reversal_per_night']
assert (ROUNDS, LESSONS) == (4, 8)


def schedule(seed, rank, swapped):
    pair, side = divmod(rank, 2)
    rng = np.random.default_rng([CFG['seed'], seed, pair, 2])
    lessons = np.empty((ROUNDS, LESSONS, 3), 'u1')
    trained = np.zeros((ROUNDS, 12, 7), bool)
    for r in range(ROUNDS):
        stages = (pair + 2*r + np.arange(4)) % 6
        x = stages.repeat(2)
        e = np.tile([1, 3] if not side else [3, 1], 4)
        lessons[r] = np.column_stack((x, e, swapped[x, e]))[rng.permutation(LESSONS)]
        trained[r, x, e] = True
    assert trained.sum(axis=0)[:6, [1, 3]].min() == 2
    return lessons, trained


def probe(seed, identity, weights, book, night, lessons):
    rng = np.random.default_rng([CFG['seed'], seed, int(identity), 3])
    q = rng.random((ROUNDS, CFG['replays']))
    events = np.zeros((LESSONS + 1, 8), 'i4')
    events[:, :OLD] = -1
    events[-1, EVENT] = SLEEP
    records = []
    for r, feedback in enumerate(lessons):
        events[:-1, OLD:NEW+1] = feedback
        events[:, NIGHT] = night + r
        book, pred, _, _, _, draws, grid, _ = course(weights, book, events, q[r:r+1], night+r)
        assert np.array_equal(book[-LESSONS:, OLD:NEW+1], feedback)
        assert (draws >= 0).all() and (draws < len(book)).all()
        records.append((grid, pred, draws[0]))
    return [np.stack(part) for part in zip(*records)]


def run(job):
    seed, arm = job
    token = w.key(seed, arm)
    with np.load(COURSE/f'run-{token}') as data:
        assert np.array_equal(data['answers'], ANSWERS)
        ids, pages, offsets = data['ids'], data['pages'], data['offsets']
        weights, nights = data['weights'][:, -1].copy(), data['nights'][:, -1]
        baseline = data['grid'][:, -1]
    truth = key()
    swapped = truth.copy()
    swapped[:6, [1, 3]] = truth[:6, [3, 1]]
    assert (swapped != truth).sum() == 12
    ranks = ids.argsort().argsort()
    records = []
    for i, identity in enumerate(ids):
        book = unpack(pages[offsets[i]:offsets[i+1]])
        lessons, trained = schedule(seed, int(ranks[i]), swapped)
        grids, pred, draws = probe(seed, identity, weights[i], book, int(nights[i]), lessons)
        records.append((grids, pred, draws, lessons, trained))
    grids, pred, draws, lessons, trained = [np.stack(part) for part in zip(*records)]
    grid = np.concatenate((baseline[:, None], grids), axis=1)
    assert grid.shape == (len(ids), 5, 12, 7, len(ANSWERS)) and grid.max() < 12
    np.savez_compressed(PROBE/f'flip-{token}', ids=ids, grid=grid, answers=ANSWERS,
                        models=MODELS, truth=truth, swapped=swapped, lessons=lessons,
                        trained=trained, pred=pred, draws=draws)
    print(token, len(ids), flush=True)


if __name__ == '__main__':
    PROBE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run, jobs()))
