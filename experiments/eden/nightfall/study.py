"""Train on personal streams in time order. No access to physical answer keys."""
from concurrent.futures import ProcessPoolExecutor
import sys
from time import perf_counter
from pathlib import Path
# Windows workers inherit the search paths of earlier experiments, including
# a different module named life. Bind the current entry point first.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from life import OUT, RAW, SEEDS, NEW, DAY, w, np, WIDTHS
from journal import CFG, START, observe, empty_eyes, pack, EVENT, SLEEP
from learner import newborn, quantiles, course, ANSWERS, MODELS

COURSE = OUT/'course'
COHORTS = SEEDS+[NEW]
ARMS = w.CFG['arms']
EXAMPLE = CFG['exclude_example']
BLOCK = CFG['period']*DAY
assert CFG['new'] == NEW and CFG['days'] == 3*CFG['period']
assert list(WIDTHS.values()) == CFG['widths']
assert list(WIDTHS) == [CFG['from']+i*CFG['period'] for i in range(3)]


def jobs(seeds=COHORTS):
    return [(s,a) for s in seeds for a in ARMS]


def rain_at(begin, steps):
    return np.fromiter((w.habitat.weather_at(t-w.f.BASE)==1
                        for t in range(begin,begin+steps)),bool,count=steps)


def train(s, i, asleep, obs, hands, sleeping, rain):
    eyes = empty_eyes()
    weights = newborn(s, i)
    nights = 0
    book = np.empty((0,7),'i4')
    pieces = []
    stops = []
    for b in range(3):
        j = slice(BLOCK*b, BLOCK*(b+1))
        events, asleep, end = observe(START+BLOCK*b, obs[j], hands[j], sleeping[j],
                                      rain[j], eyes, bool(asleep), nights)
        assert (events[:,EVENT]==SLEEP).sum() == end-nights
        q = quantiles(s,i,nights,end-nights)
        book, pred, refs, flags, onset, draws, grid, counts = course(weights,book,events,q,nights)
        pieces.append((pred,refs,flags,onset,draws))
        nights = end
        stops.append((weights.copy(),eyes.copy(),asleep,len(book),nights,grid,counts))
    pred, refs, flags, onset, draws = [np.concatenate(part) for part in zip(*pieces)]
    assert len(pred) == len(book) and len(draws) == nights and pred.max()<12
    assert np.all(refs<np.arange(len(book))) and np.isfinite(weights).all()
    assert np.all(draws<onset[:,1,None,None])
    return ((pack(book),pred,refs,flags,onset,draws),
            [np.stack(x) for x in zip(*stops)])


def run(job):
    s,arm = job
    token = w.key(s,arm)
    stamp = perf_counter()
    with np.load(RAW/f'run-{token}') as tape:
        ids,asleep = tape['ids'],tape['asleep']
        obs = tape['obs']
        hands = tape['note'][:,:,3].copy()
        sleeping = tape['trace'][:,:,5] == 13
    assert obs.shape == (len(ids),3*BLOCK,4)
    rain = rain_at(START,3*BLOCK)
    bundles, stops = zip(*(train(s,person,asleep[r],obs[r],hands[r],sleeping[r],rain)
                            for r,person in enumerate(ids)))
    data = {key:np.concatenate(vals) for key,vals in zip(
        ('pages','pred','refs','flags','onset','draws'),zip(*bundles))}
    data.update({key:np.stack(vals) for key,vals in zip(
        ('weights','eyes','asleep','size','nights','grid','seen'),zip(*stops))})
    np.savez_compressed(COURSE/f'run-{token}',ids=ids,answers=ANSWERS,models=MODELS,
            offsets=np.r_[0,data['size'][:,-1].cumsum()],
            sleeps=np.r_[0,data['nights'][:,-1].cumsum()], **data)
    print(token, len(ids),len(data['pages']), len(data['draws']),
          round(perf_counter()-stamp,2),flush=True)


if __name__ == '__main__':
    COURSE.mkdir(parents=True,exist_ok=True)
    seeds = list(map(int,sys.argv[1:])) or COHORTS
    work = jobs(seeds)
    run(work[0])  # Populate Numba caches before spawning.
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        list(pool.map(run,work[1:]))
