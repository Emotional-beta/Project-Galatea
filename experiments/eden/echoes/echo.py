"""002-H. Continue G's actual worlds with a small personal memory, without a morning query."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'origins'))
import world as w
from world import DAY, np
import pocket as mem

CFG = json.loads((HERE/'config.json').read_text(encoding='utf-8'))
OUT = HERE / 'results'
RAW = OUT / 'life'
START = CFG['start']*DAY
T = CFG['duration']*DAY
SEEDS = w.SEEDS + [CFG['other'], CFG['new']]
WIDTH = max(CFG['widths'])
LOOK = np.pad(w.LOOK, (0, WIDTH**2-len(w.LOOK)), constant_values=-1)
assert mem.SPECS == w.recall.SPECS and mem.H == CFG['ages']
assert len(SEEDS) == len(set(SEEDS))


def source(s, a):
    base = (OUT/'birth' if s == CFG['new'] else
            w.OUT/'holdout'/'life' if s == CFG['other'] else w.RAW)
    return base / f'end226-{w.key(s,a)}'


def initial(s, a, paired=False):
    p = Echo.load(source(s,a))
    assert (p.seed, p.arm, p.tick, p.width, p.mode, p.burn) == (s,a,START,77,'steady',.5)
    p.book, p.film, p.wire, p.flash = mem.compress(
        p.link_score, p.link_count, p.recent, p.when, CFG['capacity'])
    for name in ('link_score','link_count','exposures','recent','when','sight','record',
                 'first_touch','forecast','drop','pick','latest'):
        delattr(p, name)
    assert np.isin(p.finger, [-1,0,1]).all()
    p.finger = p.finger.astype('i1')
    n = len(p.ids)
    assert sum(getattr(p, f).nbytes for f in mem.FIELDS) == 118*n
    p.coupled = np.ones(n, bool)
    if paired:
        for obj in (p, p.y):
            for name, x in vars(obj).items():
                if isinstance(x, np.ndarray):
                    assert len(x) == n
                    setattr(obj, name, np.concatenate([x,x]))
        p.y.r = np.arange(2*n)
        p.coupled[n:] = False
    return p


class Echo(w.Meadow):
    def dawn(self):
        day = self.tick//DAY
        if day >= CFG['start']:
            half = int(day >= CFG['start']+CFG['duration']//2)
            if self.width < CFG['widths'][half]:
                self.expand(CFG['widths'][half])
        # Exact continuation of G's independent weather streams and seed queue.
        self.gust = np.stack([w.rng(self.seed,i,day-w.D0+2).random(4)<w.CFG['flurry']
                              for i in self.ids])
        self.wild = self.queue[:,:,0].copy()
        self.shaken = np.zeros_like(self.wild)
        mem.rollover(self.book, self.film)

    def decide(self, draw):
        act, direction = super().decide(draw)
        self.flash[act == 13] = 0
        j = LOOK[self.y.pos]
        r = np.flatnonzero((j>=0) & (act!=13) & self.alive &
                           (self.book[self.y.r,j,0] < 128))
        if len(r):
            site = j[r]
            # The two local observations arrive before any action in this slot.
            view = np.column_stack((self.estate[r,site,0]%10==4, self.wild[r,site])).astype('u1')
            sky = self.gust[r,site].astype('u1')
            past = self.book[r,site]
            wire = self.wire[r]
            film = self.film[r]
            seen = 128 + sky*16 + view[:,0]*32 + view[:,1]*64
            channels = mem.associates(wire, past, view, update=True)
            win, peak = mem.compete(film, site, channels.max(1), CFG['threshold'])
            if hasattr(self, 'observer'):
                self.observer.receive(self.tick, r, site, seen, past, film, self.wire[r], win, peak)
            hit = np.flatnonzero(win>=0)
            if len(hit):
                trace = film[hit,win[hit]]
                self.flash[r[hit],1:] = trace
                self.flash[r[hit],0] = np.where(trace[:,2]!=mem.EMPTY, CFG['span'], 0)
            self.wire[r] = wire
            self.book[r,site,0] = seen
        return act, direction

    def play(self, mask, draw):
        # The temporary input can reach K1 once. Restore the physical touch
        # history afterwards, including any real new feedback on this step.
        use = mask & self.coupled & (self.flash[:,0]>0)
        r = np.flatnonzero(use)
        if len(r):
            tag = self.flash[r,1] & 15
            j, k = tag//4, tag%4
            near = w.f.REACH[np.minimum(self.y.pos[r],len(w.f.REACH)-1)]
            legal = (self.y.pos[r]<len(w.f.REACH)) & (LOOK[self.y.pos[r]]==j)
            legal &= ((near>=0) & (self.layout[r[:,None],near.clip(min=0)]==k[:,None])).any(1)
            r, j, k = r[legal], j[legal], k[legal]
        if not len(r):
            return w.gestures(self.width)(self, mask, draw)
        prior = self.finger[r,j,k]
        cue = mem.DECODE[self.flash[r,3]]
        self.finger[r,j,k] = cue
        action = w.gestures(self.width)(self, mask, draw)
        note = self.log[r,0]
        valid = (note[:,0]==j) & ((note[:,1]==k) | (note[:,2]==k))
        if hasattr(self, 'observer'):
            self.observer.used(self.tick,r[valid],j[valid]*4+k[valid],
                               (prior!=cue).any(1)[valid])
        self.flash[r[valid]] = 0
        touch = valid & (note[:,3]==k)
        prior[touch,:3] = prior[touch,1:]
        prior[touch,3] = 2*note[touch,4]-1
        self.finger[r,j,k] = prior
        return action

    def step(self):
        slot = self.tick % DAY
        if slot == 0:
            self.dawn()
        self.record_start = self.tick
        self.log = np.full((len(self.ids),1,5),-1,'i1')
        z = super().step()
        note = self.log[:,0]
        del self.record_start, self.log
        r = np.flatnonzero(note[:,3]>=0)
        if len(r):
            j, k = note[r,0], note[r,3]
            # The world causes and motor memory meet only at the action.
            self.shaken[r,j] |= self.release[r] == k
            assert (self.book[r,j,0]>=128).all()
            mem.store(self.book,self.film,r,j,k,slot,self.finger[r,j,k])
        self.flash[:,0] -= (self.flash[:,0]>0)
        self.flash[self.flash[:,0]==0] = 0
        if slot == DAY-1:
            self.queue[:,:,:-1] = self.queue[:,:,1:].copy()
            self.queue[:,:,-1] = 0
            self.queue[self.y.r,:,self.delay-1] = self.gust | self.shaken
        if hasattr(self, 'observer'):
            self.observer.record(self, z, note)
        return z


class Tape:
    """External recorder, never an input to perception or choice."""
    def __init__(self, p):
        n = int(p.coupled.sum())
        self.n = n
        self.trace = np.empty((n,T,16),'f4')
        self.mute = np.empty_like(self.trace)
        self.note = np.empty((n,T,5),'i1')
        self.quiet = np.empty_like(self.note)
        self.state = np.empty((n,T,4,4),'u1')
        self.route = np.full((n,T),-1,'i1')
        self.changed = np.zeros((n,T),bool)
        self.gust = np.empty((n,T//DAY,4),bool)
        self.wild = np.empty_like(self.gust)
        self.start = p.y.pos[:n].copy()
        self.estate = p.estate[:n].copy()
        self.hand = p.finger[:n].copy()
        self.events = []

    def receive(self, tick, r, site, seen, past, film, wire, win, peak):
        keep = r < self.n
        if keep.any():
            self.events.append((np.full(keep.sum(),tick-START,'i2'),
                r[keep].astype('i2'), site[keep], seen[keep], past[keep], film[keep],
                wire[keep], win[keep].astype('i1'),peak[keep]))

    def used(self, tick, r, tag, changed):
        self.route[r,tick-START] = tag
        self.changed[r,tick-START] = changed

    def record(self, p, z, note):
        n = self.n
        t = p.tick-1-START
        self.trace[:,t], self.mute[:,t] = z[:n],z[n:]
        self.note[:,t], self.quiet[:,t] = note[:n],note[n:]
        self.state[:,t] = p.estate[:n]
        if t%DAY == 0:
            self.gust[:,t//DAY] = p.gust[:n]
            self.wild[:,t//DAY] = p.wild[:n]

    def write(self, p, token):
        n = self.n
        values = {k:v for k,v in vars(self).items() if isinstance(v,np.ndarray)}
        labels = ('t','r','site','seen','past','film','wire','win','peak')
        obs = {k:np.concatenate(v) for k,v in zip(labels,zip(*self.events))}
        np.savez_compressed(RAW/f'views-{token}', **obs)
        np.savez_compressed(RAW/f'run-{token}', ids=p.ids[:n],layout=p.layout[:n],
                            delay=p.delay[:n],release=p.release[:n],**values)


def run(job):
    s,a = job
    token = w.key(s,a)
    stamp = perf_counter()
    p = initial(s,a,paired=True)
    tape = Tape(p)
    n = tape.n
    for _ in range(2):
        p.observer = tape
        for _ in range(T//2):
            p.step()
        del p.observer
        assert p.alive.all()
        np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent,rtol=0,atol=1e-7)
        np.testing.assert_array_equal(p.y.at,p.startAt+600*p.tick)
        day = p.tick//DAY
        p.select(np.arange(n)).save(RAW/f'end{day}-{token}')
        p.select(n+np.arange(n)).save(RAW/f'mute{day}-{token}')
        print(token,day,n,int((tape.route>=0).sum()),round(perf_counter()-stamp,1),flush=True)
    assert (tape.trace[:,:,6]>0).all() and (tape.mute[:,:,6]>0).all()
    tape.write(p,token)
    print('saved',token,round(perf_counter()-stamp,1),flush=True)


if __name__ == '__main__':
    RAW.mkdir(parents=True,exist_ok=True)
    seeds = list(map(int,sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        list(pool.map(run,[(s,a) for s in seeds for a in w.CFG['arms']]))
