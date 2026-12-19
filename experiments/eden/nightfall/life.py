"""002-I physical continuation. Run python -B life.py [seed ...] from nightfall/."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
# daylife imports Life from continuity/life.py by its short module name.
if __name__ == 'life':
    from runpy import run_path
    Life = run_path(str(HERE.parent / 'continuity' / 'life.py'))['Life']
sys.path.insert(0, str(HERE.parent / 'echoes'))
from echo import Echo, DAY, w, np, SEEDS
from compact import tiny_load, tiny_save, COMPACT, CLASSES
from reserve import upgrade

OUT = HERE / 'results'
BODY = OUT / 'body'
RAW = OUT / 'life'
NEW = 27019
WIDTHS = {282: 101, 310: 109, 338: 117}
LOOK = np.pad(w.LOOK, (0, 117**2-len(w.LOOK)), constant_values=-1)


def initial(seed, arm):
    """Restore the end of day 282 and widen H's personal memory once."""
    name = f'end282-{w.key(seed, arm)}'
    p = upgrade(Echo.load(OUT/'birth'/name) if seed == NEW else tiny_load(COMPACT/name))
    assert (p.seed, p.arm, p.tick, p.width, p.mode, p.burn) == (seed, arm, 282*DAY, 93, 'steady', .5)
    assert p.coupled.all() and p.alive.all()
    p.__class__ = Night
    return p


class Night(Echo):
    # Private map bindings keep H and other continuations independent.
    _decide = w.bind(Echo.decide, LOOK=LOOK)
    play = w.bind(Echo.play, LOOK=LOOK)

    def dawn(self):
        width = WIDTHS.get(self.tick//DAY)
        if width is not None:
            self.expand(width)
        super().dawn()

    def decide(self, draw):
        act, direction = self._decide(draw)
        if hasattr(self, 'observer'):
            self.observer.before(self, act)
        return act, direction


CLASSES['Night'] = Night


class Tape:
    """t = Tape(p, steps).capture(p) advances Night p and returns its local records.

    start and asleep refer to the instant before the first step. obs columns are
    site, bed before and after the hand, and initial wheel supply at that step.
    Sleeping and out-of-range rows have -1 throughout. trace and note follow H.
    """
    def __init__(self, p, steps):
        self.begin = p.tick
        self.ids = p.ids.copy()
        self.layout = p.layout.copy()
        self.start = p.y.pos.copy()
        self.asleep = p.asleep.copy()
        n = len(p.ids)
        self.trace = np.empty((n, steps, 16), 'f4')
        self.note = np.empty((n, steps, 5), 'i1')
        self.obs = np.full((n, steps, 4), -1, 'i1')

    def receive(self, *args):
        pass

    def used(self, *args):
        pass

    def before(self, p, act):
        j = LOOK[p.y.pos]
        r = np.flatnonzero((j >= 0) & (act != 13) & p.alive)
        site = j[r]
        t = p.tick-self.begin
        self.obs[r,t,0] = site
        self.obs[r,t,1] = p.estate[r,site,0]
        self.obs[r,t,3] = p.estate[r,site,1] % 10

    def record(self, p, z, note):
        t = p.tick-1-self.begin
        self.trace[:,t] = z
        self.note[:,t] = note
        j = self.obs[:,t,0]
        r = np.flatnonzero(j >= 0)
        self.obs[r,t,2] = p.estate[r,j[r],0]

    def capture(self, p, steps=None):
        """Append steps to this tape, defaulting to all remaining slots."""
        offset = p.tick-self.begin
        remaining = self.trace.shape[1]-offset
        if steps is None:
            steps = remaining
        assert offset >= 0 and 0 <= steps <= remaining and not hasattr(p, 'observer')
        p.observer = self
        try:
            for _ in range(steps):
                p.step()
        finally:
            del p.observer
        assert p.tick == self.begin+offset+steps
        assert p.alive.all() and (self.trace[:,offset:offset+steps,6] > 0).all()
        np.testing.assert_allclose(p.y.energy, p.startE+p.totalgain-p.spill-p.spent, rtol=0, atol=1e-7)
        np.testing.assert_array_equal(p.y.at, p.startAt+p.tick*600)
        return self


def run(job):
    seed, arm = job
    token = w.key(seed, arm)
    stamp = perf_counter()
    p = initial(seed, arm)
    tape = Tape(p, 84*DAY)
    for day, width in WIDTHS.items():
        tape.capture(p, 28*DAY)
        assert (p.tick, p.width) == ((day+28)*DAY, width)
        tiny_save(p, BODY/f'end{day+28}-{token}')
        print(token, day+28, len(p.ids), round(perf_counter()-stamp, 1), flush=True)
    np.savez_compressed(RAW/f'run-{token}', **{k:v for k,v in vars(tape).items()
                                              if isinstance(v, np.ndarray)})
    print('saved', token, round(perf_counter()-stamp, 1), flush=True)


if __name__ == '__main__':
    for folder in (RAW, BODY):
        folder.mkdir(parents=True, exist_ok=True)
    seeds = list(map(int, sys.argv[1:])) or SEEDS + [NEW]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(run, [(s,a) for s in seeds for a in w.CFG['arms']]))
