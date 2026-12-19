"""Online latest matching experience plus the 96-page learner.

    from indexed import Indexed, DEST, DAY
    p = Indexed.load(DEST/'609.npz')
    answers = p.run(DAY)  # cap, indexed; the body and both memories advance

Each key (old * 7 + event) holds the absolute end tick and site * 16 + outcome.
255 denotes no experience. The site and date document the retrieved answer.
"""
from dataclasses import dataclass
from io import BytesIO
from numba import njit
from travel import Person, DAY, OUT, np, w, tiny_load, body_bytes, guess, ANSWERS
from life import SEEDS, NEW, initial, BODY
from learner import newborn, CAP, LIMIT
from journal import PAGE, empty_eyes, SLEEP, EVENT

DEST = OUT/'indexed'
ENTRY = np.dtype([('end','<u4'), ('packed','u1')])
EMPTY = 255
assert 84*ENTRY.itemsize == 420


def blank(n):
    table = np.zeros((n,84), ENTRY)
    table['packed'] = EMPTY
    return table


@njit
def lookup(table, old, event, fallback):
    code = table[7*old+event]['packed']
    return fallback if code == EMPTY else code % 16


@njit
def store(table, page):
    k = 7*page['old']+page['event']
    table[k]['end'] = page['end']
    table[k]['packed'] = 16*page['site']+page['new']


@njit
def replay(pages, offsets, cap, grid, tables):
    """Replay each person's pages. The trace of reads is for validation only."""
    pred = np.empty_like(cap)
    reads = np.empty(len(pages), ENTRY)
    for r in range(len(tables)):
        table = tables[r]
        for i in range(offsets[r], offsets[r+1]):
            x, e = pages[i]['old'], pages[i]['event']
            pred[i] = lookup(table, x, e, cap[i])
            reads[i] = table[7*x+e]
            store(table, pages[i])
        for x in range(12):
            for e in range(7):
                grid[r,x,e] = lookup(table, x, e, grid[r,x,e])
    return pred, reads


def run(seed, arm):
    token = w.key(seed,arm)
    with np.load(OUT/'course'/f'run-{token}') as f:
        ids, pages, offsets = f['ids'], f['pages'], f['offsets']
        col = ANSWERS.index('cap')
        cap = f['pred'][:,col].copy()
        grid = f['grid'][:,-1,:,:,col].copy()
        final_index = blank(len(ids))
        pred, reads = replay(pages, offsets, cap, grid, final_index)
        refs = f['refs']
    # References are person-relative and never enter replay.
    starts = np.repeat(offsets[:-1], np.diff(offsets))
    hit = refs >= 0
    np.testing.assert_array_equal(hit, reads['packed'] != EMPTY)
    earlier = (starts+refs)[hit]
    assert np.all(earlier < np.flatnonzero(hit))
    prior = pages[earlier]
    for key in ('old','event'):
        np.testing.assert_array_equal(prior[key], pages[key][hit])
    np.testing.assert_array_equal(reads['end'][hit], prior['end'])
    np.testing.assert_array_equal(reads['packed'][hit]//16, prior['site'])
    np.testing.assert_array_equal(reads['packed'][hit]%16, prior['new'])
    np.testing.assert_array_equal(pred[hit], prior['new'])
    np.testing.assert_array_equal(pred[~hit], cap[~hit])
    np.savez_compressed(DEST/f'cue-{token}', ids=ids, predictions=pred,
                        final_index=final_index, grid=grid)
    return dict(seed=seed, arm=arm, people=len(ids), events=len(pred),
                matched=int(hit.sum()), fallback=int((~hit).sum()), index_bytes=420)


@dataclass
class Indexed(Person):
    latest: np.ndarray

    def __post_init__(self):
        super().__post_init__()
        assert self.model == 'cap' and self.latest.dtype == ENTRY and self.latest.shape == (84,)

    def save(self, path):
        np.savez_compressed(path, body=np.frombuffer(body_bytes(self.body),'u1'),
                            weights=self.weights, eyes=self.eyes, nights=self.nights,
                            memo=self.memo, latest=self.latest)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(tiny_load(BytesIO(f['body'].tobytes())), 'cap', f['weights'],
                       f['eyes'], int(f['nights']), f['memo'], f['latest'])

    def predict(self, old, event):
        if not (0 <= old < 12 and 0 <= event < 7):
            raise ValueError('Expected a bed code 0..11 and an event 0..6')
        closed = guess(self.weights, old, event)
        return closed, lookup(self.latest, old, event, closed)

    def _consume(self, events, answers):
        for row in events:
            super()._consume((row,), answers)
            if row[EVENT] != SLEEP:
                store(self.latest, self.memo[-1])


def portable():
    """Start from day 282 with an empty journal and index. Check after all 84 days."""
    token = w.key(12301,'stable')
    p = Indexed(initial(12301,'stable'), 'cap', newborn(12301,609)[CAP].copy(),
                empty_eyes(), 0, np.empty(0, PAGE), blank(1)[0])
    assert p.body.ids.tolist() == [609]
    answers = p.run(84*DAY)
    with np.load(DEST/f'cue-{token}') as f, np.load(OUT/'course'/f'run-{token}') as course:
        np.testing.assert_array_equal(answers[:,0], course['pred'][:,ANSWERS.index('cap')])
        np.testing.assert_array_equal(answers[:,1], f['predictions'])
        np.testing.assert_array_equal(p.latest, f['final_index'][0])
        np.testing.assert_array_equal(p.weights, course['weights'][0,-1,CAP])
        np.testing.assert_array_equal(p.memo, course['pages'][-LIMIT:])
        np.testing.assert_array_equal(p.eyes, course['eyes'][0,-1])
        assert p.nights == course['nights'][0,-1]
        grid = [[p.predict(x,e)[1] for e in range(7)] for x in range(12)]
        np.testing.assert_array_equal(grid, f['grid'][0])
    assert body_bytes(p.body) == body_bytes(tiny_load(BODY/f'end366-{token}'))
    path = DEST/'609.npz'
    p.save(path)
    q = Indexed.load(path)
    tomorrow = p.run(DAY)
    np.testing.assert_array_equal(tomorrow, q.run(DAY))
    for name in ('latest','weights','memo','eyes'):
        np.testing.assert_array_equal(getattr(p,name), getattr(q,name))
    assert p.nights == q.nights and body_bytes(p.body) == body_bytes(q.body)
    print(path.name, path.stat().st_size, 'bytes', len(answers), len(tomorrow), flush=True)


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    rows = [run(s,a) for s in SEEDS+[NEW] for a in w.CFG['arms']]
    assert sum(r['people'] for r in rows if r['seed'] != 12301) == 5088
    w.write_csv(OUT/'indexed.csv', rows)
    print('Checked', len(rows), 'batches', flush=True)
    portable()
