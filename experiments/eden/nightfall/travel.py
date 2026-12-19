"""A single person, model and journal. Run python -B travel.py to reproduce the checks.

    from travel import Person, DAILY, DAY
    p = Person.load(DAILY/'cap-366-stable-12301-609.npz')
    answers = p.run(DAY)   # rows in journal order, columns closed and open
    p.save('tomorrow.npz')

The NPZ stores compact Night bytes (including sleep status, clock, seed and ID),
one model name, its 296 weights, visual state, sleep onset count and typed pages.
Loading and continuing require no prior recordings or other people's checkpoints.
"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from life import Night, Tape, OUT, BODY, DAY, np, w, tiny_load, tiny_save
from journal import PAGE, OLD, EVENT, NEW, NIGHT, SLEEP, observe, pack
from learner import MODELS, ANSWERS, P, CUTOFF, HALF_LIFE, LIMIT, guess, learn, quantiles

DAILY = OUT/'daily'
OPEN = {'fade':'open', 'cap':'capopen'}


def body_bytes(body):
    stream = BytesIO()
    tiny_save(body, stream)
    return stream.getvalue()


@dataclass
class Person:
    body: Night
    model: str
    weights: np.ndarray
    eyes: np.ndarray
    nights: int
    memo: np.ndarray

    def __post_init__(self):
        assert isinstance(self.body, Night) and len(self.body.ids) == 1
        assert self.model in OPEN and self.weights.shape == (P,) and self.weights.dtype == 'f4'
        assert self.eyes.shape == (4,5) and self.memo.dtype == PAGE
        assert self.model != 'cap' or len(self.memo) <= LIMIT

    def save(self, path):
        np.savez_compressed(path, body=np.frombuffer(body_bytes(self.body), 'u1'),
                            model=self.model, weights=self.weights, eyes=self.eyes,
                            nights=self.nights, memo=self.memo)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            body = tiny_load(BytesIO(f['body'].tobytes()))
            return cls(body, f['model'].item(), f['weights'], f['eyes'],
                       int(f['nights']), f['memo'])

    def predict(self, old, event):
        """Return the model prediction and its open-book counterpart."""
        if not (0 <= old < 12 and 0 <= event < 7):
            raise ValueError('Expected a bed code 0..11 and an event 0..6')
        closed = guess(self.weights, old, event)
        match = np.flatnonzero((self.memo['old'] == old) & (self.memo['event'] == event))
        if len(match):
            page = self.memo[match[-1]]
            if self.nights-int(page['night']) <= CUTOFF:
                return closed, int(page['new'])
        return closed, closed

    def _sleep(self):
        if len(self.memo):
            # Accumulate newest first, matching the floating-point order in rehearse.
            newest = self.memo[::-1]
            ages = self.nights-newest['night'].astype('i8')
            cdf = np.cumsum([2.**(-int(age)/HALF_LIFE) for age in ages])
            q = quantiles(self.body.seed, self.body.ids[0], self.nights, 1)[0]
            for j in np.searchsorted(cdf, q*cdf[-1], side='right'):
                page = newest[j]
                learn(self.weights, int(page['old']), int(page['event']), int(page['new']))
        self.nights += 1

    def _consume(self, events, answers):
        for row in events:
            assert row[NIGHT] == self.nights
            if row[EVENT] == SLEEP:
                self._sleep()
                continue
            x, event = int(row[OLD]), int(row[EVENT])
            answers.append(self.predict(x, event))
            learn(self.weights, x, event, int(row[NEW]))
            retained = self.memo[1:] if self.model == 'cap' and len(self.memo) == LIMIT else self.memo
            self.memo = np.concatenate((retained, pack(row[None,:7])))

    def run(self, steps):
        """Advance by ten-minute steps and update the journal after each step."""
        tape = LiveTape(self, steps)
        tape.capture(self.body)
        return np.asarray(tape.answers, 'u1').reshape(-1,2)


class LiveTape(Tape):
    """Process each slot before the next physical step, including sleep onset."""
    def __init__(self, person, steps):
        super().__init__(person.body, steps)
        self.person = person
        self.answers = []
        self.sleeping = bool(self.asleep[0])

    def record(self, p, z, note):
        super().record(p, z, note)
        tick = p.tick-1
        t = tick-self.begin
        rain = np.array([w.habitat.weather_at(tick-w.f.BASE) == 1])
        events, self.sleeping, end = observe(
            tick, self.obs[0,t:t+1], note[:,3], z[:,5] == 13, rain,
            self.person.eyes, self.sleeping, self.person.nights)
        self.person._consume(events, self.answers)
        assert self.sleeping == p.asleep[0] and end == self.person.nights


def reload_person(p):
    stream = BytesIO()
    p.save(stream)
    stream.seek(0)
    return Person.load(stream)


def check(seed, arm, identity, model):
    """Start with just one day-338 person. Read the held-out answers after running."""
    token = w.key(seed, arm)
    cohort = tiny_load(BODY/f'end338-{token}')
    r, = np.flatnonzero(cohort.ids == identity)
    m = MODELS.index(model)
    cols = [ANSWERS.index(model), ANSWERS.index(OPEN[model])]
    with np.load(OUT/'course'/f'run-{token}') as data:
        assert data['ids'][r] == identity
        start = int(data['offsets'][r])
        mid = start+int(data['size'][r,1])
        lo = max(start, mid-LIMIT) if model == 'cap' else start
        p = Person(cohort.select([r]), model, data['weights'][r,1,m].copy(),
                   data['eyes'][r,1].copy(), int(data['nights'][r,1]),
                   data['pages'][lo:mid].copy())
        assert p.body.asleep[0] == data['asleep'][r,1]
        before = p.nights
        # Stop and resume inside the first sleep, without replaying its onset twice.
        parts = []
        while p.nights == before and len(parts) < DAY:
            parts.append(p.run(1))
        assert p.nights == before+1 and p.body.asleep[0]
        p = reload_person(p)
        parts.append(p.run(366*DAY-p.body.tick))
        pred = np.concatenate(parts)
        end = int(data['offsets'][r+1])
        np.testing.assert_array_equal(pred, data['pred'][mid:end][:,cols])
        np.testing.assert_array_equal(p.weights, data['weights'][r,2,m])
        np.testing.assert_array_equal(p.eyes, data['eyes'][r,2])
        assert p.nights == data['nights'][r,2] and p.body.asleep[0] == data['asleep'][r,2]
        lo = max(start, end-LIMIT) if model == 'cap' else start
        np.testing.assert_array_equal(p.memo, data['pages'][lo:end])
        grid = [[p.predict(x,e) for e in range(7)] for x in range(12)]
        np.testing.assert_array_equal(grid, data['grid'][r,2][:,:,cols])
    expected = tiny_load(BODY/f'end366-{token}').select([r])
    assert body_bytes(p.body) == body_bytes(expected)
    path = DAILY/f'{model}-366-{arm}-{seed}-{identity}.npz'
    p.save(path)
    pages, sleeps = len(p.memo), p.nights-before
    q = Person.load(path)
    tomorrow = p.run(DAY)
    np.testing.assert_array_equal(tomorrow, q.run(DAY))
    assert body_bytes(p.body) == body_bytes(q.body) and p.nights == q.nights
    for name in ('weights','eyes','memo'):
        np.testing.assert_array_equal(getattr(p,name), getattr(q,name))
    return dict(seed=seed, arm=arm, id=identity, model=model, file=path.name,
                bytes=path.stat().st_size, pages=pages, matched=len(pred),
                sleeps=sleeps, next_day_matched=len(tomorrow))


if __name__ == '__main__':
    DAILY.mkdir(parents=True, exist_ok=True)
    cases = [(12301, arm, 609) for arm in w.CFG['arms']]
    cases.extend([(12908, 'stable', 470), (27019, 'stable', 0)])
    rows = []
    for case in cases:
        for model in OPEN:
            rows.append(check(*case, model))
            print(rows[-1], flush=True)
    w.write_csv(OUT/'travel.csv', rows)
