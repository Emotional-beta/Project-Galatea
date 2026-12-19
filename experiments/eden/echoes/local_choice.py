"""002-H. Replay each main trajectory and fork one gesture per routed cue.

Run local_choice.py to regenerate the audit, or add --report-only to reuse it.
In local_events.csv, t, source and other count slots since day 227 began.
cue, prior and hand encode the recalled, physical and alternative histories
with pocket.encode. Missing alternatives have -1 in other, hand and alt.
on, off and alt give movement directions 0..3 or 10 for staying put. Read
the paired *_touch column to distinguish operations 0..3 from idle (-1).

In local.csv, hand compares cue with the respective control's input.
action, direction_only and category are event rates. The remaining metrics
are signed differences in proportions (main minus control), with same and
other defined relative to the recalled object.
"""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import sys
from echo import Echo, CFG, OUT, RAW, START, DAY, T, SEEDS, initial, mem, w, np
from witness import evidence

AUDIT = OUT/'audit'
ARMS = w.CFG['arms']


class Local(Echo):
    def play(self, mask, draw):
        self.observer.branch(self, mask, draw)
        return super().play(mask, draw)


class Audit:
    def __init__(self, p, saved):
        self.route = saved['route']
        self.changed = saved['changed']
        self.used_route = np.full_like(self.route, -1)
        self.used_changed = np.zeros_like(self.changed)
        self.trace = np.empty_like(saved['trace'])
        self.note = np.empty_like(saved['note'])
        self.source = np.full((len(p.ids), 5), -1, int)
        self.events = []

    def receive(self, tick, r, site, seen, past, film, wire, win, peak):
        # Other available experiences come from the same retrieval snapshot.
        for i in np.flatnonzero(win >= 0):
            tape = film[i].astype(int)
            entry = tape[win[i]]
            tag = entry[0] % 16
            at = (tick-START)//DAY*DAY - (tape[:,0]//16)*DAY + tape[:,1]
            ok = (tape[:,0]%16 == tag) & (tape[:,2] != mem.EMPTY)
            ok[win[i]] = False
            other, hand = -1, -1
            if ok.any():
                # Nearest to the recalled event in time. Newest wins a tie.
                j = np.argmin(np.where(ok, abs(at-at[win[i]]), T+DAY))
                other, hand = at[j], tape[j,2]
                assert other != at[win[i]] and 0 <= other < tick-START
            self.source[r[i]] = tag, at[win[i]], entry[2], other, hand

    def branch(self, p, mask, draw):
        t = p.tick-START
        r = np.flatnonzero(self.route[:,t] >= 0)
        if not len(r):
            return
        tag, at, cue, other, hand = self.source[r].T
        assert mask[r].all() and np.array_equal(tag, self.route[r,t])
        assert (p.flash[r,0]>0).all() and np.array_equal(cue, p.flash[r,3])
        assert np.array_equal(tag, p.flash[r,1]%16) and ((at>=0)&(at<t)).all()
        site, kind = divmod(tag, 4)
        prior = mem.encode(p.finger[r,site,kind])
        assert np.array_equal(prior!=cue, self.changed[r,t])
        q = p.select(r)
        del q.observer
        play = w.gestures(q.width)
        off = play(q, mask[r], draw[r])
        off_touch = q.log[:,0,3]
        alt = np.full(len(r), -1)
        alt_touch = np.full(len(r), -1)
        m = np.flatnonzero(other>=0)
        if len(m):
            b = p.select(r[m])
            del b.observer
            b.finger[b.y.r,site[m],kind[m]] = mem.DECODE[hand[m]]
            alt[m] = play(b, mask[r[m]], draw[r[m]])
            alt_touch[m] = b.log[:,0,3]
        self.events.append(np.column_stack((r, p.ids[r], np.full(len(r),t), site, kind,
                                            at, cue, prior, other, hand, off, off_touch, alt, alt_touch)))

    def used(self, tick, r, tag, changed):
        self.used_route[r,tick-START] = tag
        self.used_changed[r,tick-START] = changed

    def record(self, p, z, note):
        t = p.tick-START-1
        self.trace[:,t], self.note[:,t] = z, note

    def finish(self, saved, token):
        for k in ('trace', 'note', 'route', 'changed'):
            a = getattr(self, k if k in ('trace','note') else 'used_'+k)
            np.testing.assert_array_equal(a, saved[k])
        keys = 'row id t site kind source cue prior other hand off off_touch alt alt_touch'.split()
        data = dict(zip(keys, np.concatenate(self.events).T, strict=True))
        r, t = data['row'], data['t']
        np.testing.assert_array_equal(np.column_stack((t,r)), np.argwhere(self.route.T>=0))
        data['on'] = self.trace[r,t,5].astype(int)
        data['on_touch'] = self.note[r,t,3].astype(int)
        for key, hand in [('off','prior'), ('alt','hand')]:
            same = data[hand] == data['cue']
            for suffix in ('','_touch'):
                np.testing.assert_array_equal(data[key+suffix][same], data['on'+suffix][same])
        np.savez_compressed(AUDIT/f'local-{token}', **data)


def replay(job):
    stamp = perf_counter()
    s, a = job
    token = w.key(s,a)
    p = initial(s,a)
    p.__class__ = Local
    with np.load(RAW/f'run-{token}') as saved:
        np.testing.assert_array_equal(p.ids, saved['ids'])
        p.observer = Audit(p,saved)
        for _ in range(T):
            p.step()
        p.observer.finish(saved, token)
    print(token, len(p.ids), round(perf_counter()-stamp,1), flush=True)


def read_events(jobs):
    parts, births = [], set()
    for s,a in jobs:
        token = w.key(s,a)
        with np.load(AUDIT/f'local-{token}') as archive:
            d = dict(archive)
        with np.load(RAW/f'run-{token}') as saved:
            births.update((s,int(i)) for i in saved['ids'])
            first, _, tactile = evidence(saved['note'], saved['hand'])
        for moment, code in [('source','cue'), ('other','hand')]:
            valid = d[moment]>=0
            r, t, j, k = (d[key][valid] for key in ('row',moment,'site','kind'))
            np.testing.assert_array_equal(first[r,t//DAY,j,k], t%DAY)
            np.testing.assert_array_equal(tactile[r,t], d[code][valid])
        parts.append(dict(seed=np.full(len(d['id']),s), arm=np.full(len(d['id']),a), **d))
    return {key:np.concatenate([p[key] for p in parts]) for key in parts[0]}, sorted(births)


def actions(d, key):
    act, touch = d[key], d[key+'_touch']
    return dict(idle=(act==10)&(touch<0), move=(act>=0)&(act<4),
                same=touch==d['kind'], other=(touch>=0)&(touch!=d['kind']))


def summarize(group, seeds, data, births):
    # Sample births including those with no eligible events. Every ratio
    # reweights the corresponding numerator and denominator together.
    ids = {(s,i) for s,i in births if s in seeds}
    lookup = {key:j for j,key in enumerate(sorted(ids))}
    n = len(ids)
    select = np.isin(data['seed'], seeds)
    d = {key:v[select] for key,v in data.items()}
    ix = np.array([lookup[pair] for pair in zip(d['seed'],d['id'])])
    on = actions(d,'on')
    assert (sum(on.values())==1).all()
    cols, stats = [], []
    for control, code in [('off','prior'), ('alt','hand')]:
        base = actions(d,control)
        valid = d[code]>=0
        assert np.array_equal(sum(base.values()), valid.astype(int))
        diff = (d['on']!=d[control]) | (d['on_touch']!=d[control+'_touch'])
        direction = diff & on['move'] & base['move']
        metrics = dict(action=diff, direction_only=direction, category=diff&~direction,
                       **{k:on[k].astype(int)-base[k] for k in on})
        changed = d['cue'] != d[code]
        for kind in ('all',0,1,2,3):
            match = np.ones(len(ix),bool) if kind=='all' else d['kind']==kind
            for label, mask in [('all',valid), ('same',valid&~changed), ('different',valid&changed)]:
                take = match & mask
                count = np.bincount(ix[take], minlength=n)
                denom = len(cols)
                cols.append(count)
                for metric, v in metrics.items():
                    values = v[take].astype(int)
                    row = dict(group=group, control=control, kind=kind, hand=label, metric=metric,
                               eligible=len(values), unavailable=int((match&~valid).sum()) if label=='all' else None,
                               clusters=np.count_nonzero(count), on=on[metric][take].sum() if metric in on else None,
                               baseline=base[metric][take].sum() if metric in base else None,
                               positive=(values>0).sum(), negative=(values<0).sum(),
                               estimate=values.mean() if len(values) else None)
                    stats.append((row, denom, len(cols)))
                    cols.append(np.bincount(ix[take], weights=values, minlength=n))
    matrix = np.stack(cols,axis=1)
    boot = np.empty((CFG['resamples'],len(cols)))
    rng = np.random.default_rng(CFG['random'])
    for i in range(0, len(boot), 256):
        chunk = boot[i:i+256]
        chunk[:] = rng.multinomial(n, np.full(n,1/n), len(chunk)) @ matrix
    for row, j, k in stats:
        valid = boot[:,j]>0
        bounds = (np.percentile(boot[valid,k]/boot[valid,j],[2.5,97.5])
                  if row['clusters']>1 else (None,None))
        yield dict(row,low=bounds[0],high=bounds[1])


def report(jobs):
    data, births = read_events(jobs)
    groups = {'main':w.CFG['main'], str(CFG['new']):[CFG['new']],
              'all':[s for s in SEEDS if s!=w.CFG['example']]}
    rows = [r for g,seeds in groups.items() for r in summarize(g,seeds,data,births)]
    w.write_csv(OUT/'local.csv', rows)
    w.write_csv(OUT/'local_events.csv', [dict(zip(data,row)) for row in zip(*data.values())])


if __name__ == '__main__':
    stamp = perf_counter()
    AUDIT.mkdir(exist_ok=True)
    jobs = [(s,a) for s in SEEDS for a in ARMS]
    if sys.argv[1:] != ['--report-only']:
        with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
            list(pool.map(replay,jobs))
        print('replay seconds', perf_counter()-stamp)
    report(jobs)
