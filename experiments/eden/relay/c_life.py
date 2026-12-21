"""003-C. Two privately reachable handles, two shared signals and local observation."""
import argparse
from pathlib import Path
from time import perf_counter
import sys
import json

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'response'))
from motion import (np, f, DAY, G, ARMS, GROUPS, ALL, EXAMPLE, SITE, KEY, OUT as B, readnp,
                    token, save, digest, indices, csvout, run_jobs, snapshot, check_snapshot,
                    TwoWindows, Walker, action, update)
sys.path.insert(0, str(ROOT))
import continue_motion
import learning

OUT = ROOT/'results'
CFG = json.loads((ROOT/'config.json').read_text(encoding='utf8'))
SPLIT = CFG['fit_days']*DAY
STEPS = CFG['days']*DAY
LOCK = OUT/'C-plan.sha256'


def start(seed, arm, folder=B):
    name = token(seed, arm)
    p, m = f.restore(folder,name)
    state = readnp(folder/'eyes'/name)
    network = readnp(folder/'network'/name)
    for prior in (state, network):
        indices(seed,p.ids,prior['ids'])
        assert p.tick == prior['tick']
    assert state['body_hash'].item() == digest(folder/'body'/name)
    return p, m, state, network


def seq(code, seed, ids, begin, steps, chance):
    # New environmental variables use independent keys. No prior stream is consumed.
    first, offset = divmod(begin, DAY)
    days = (offset+steps+DAY-1)//DAY
    return np.array([np.concatenate([np.random.default_rng(
        [code, int(seed), int(i), first+j]).random(DAY) < chance for j in range(days)])
        [offset:offset+steps] for i in ids])


def swap(bits):
    return (bits & 4) | ((bits & 1) << 1) | ((bits & 2) >> 1)


def circuits(p, mate, side, left, steps):
    """Each glass has its own wiring and breeze. Both faces see the same lantern."""
    n = len(p.ids)
    wire = np.zeros((n, 2), 'i1')
    wind = np.zeros((n, 2, steps), bool)
    a = np.flatnonzero(left | (mate < 0))
    b = mate[a]
    for j in range(2):
        rng_ids = p.ids[a]*2+j
        # A lantern can be triggered by exactly two physical inputs.
        wire[a,j] = [7 ^ (1 << int(np.random.default_rng([CFG['wiring_seed'], p.seed, int(i)])
                                    .integers(3))) for i in rng_ids]
        wind[a,j] = seq(CFG['wind_seed'],p.seed,rng_ids,p.tick,steps,CFG['wind_chance'])
        at = (b >= 0)
        other = side[a[at]] ^ side[b[at]] ^ j
        wire[b[at],other] = swap(wire[a[at],j])
        wind[b[at],other] = wind[a[at],j]
    assert np.isin(wire,[3,5,6]).all()
    return wire, wind


class Hands(Walker):
    def play(self, mask, draw):
        recorder = self.observer
        t = self.tick - recorder.begin
        use = recorder.use(self,mask,t)
        if not use.any():
            return super().play(mask,draw)
        remain = mask & ~use
        chosen = np.full(len(mask),10,int)
        if remain.any():
            chosen[remain] = super().play(remain,draw)
        # The new action costs the same interval as another gesture. It counts
        # toward the old empty-hand routine but never touches a flower.
        self.routine[use,0] += .012*(.5-self.routine[use,0])
        return chosen[mask]


class Relay(TwoWindows):
    Actor = Hands

    def __init__(self,p,steps,state):
        super().__init__(p,steps,state,'live',counts=state['h'])
        np.testing.assert_array_equal(state['mate'], self.mate)
        np.testing.assert_array_equal(state['side'], self.side)
        np.testing.assert_array_equal(state['marks'], self.marks)
        self.flick = seq(CFG['lever_seed'],p.seed,p.ids,p.tick,steps,CFG['action_chance'])
        self.reach = np.zeros(self.free.shape,bool)
        self.hit = np.zeros_like(self.reach)
        self.wiring, self.wind = circuits(p,self.mate,self.side,self.a,steps)

    def use(self,p,mask,t):
        cell = KEY[p.y.pos]
        # A cross centered on the middle of the nine cells.
        can = mask & (p.y.obj >= 0).all(1) & ((cell % 3 == 1) | (cell//3 == 1))
        self.reach[:, t] = can
        self.hit[:, t] = can & self.flick[:, t]
        return self.hit[:, t]

    def advance(self,p):
        assert type(p) is f.Night
        p.__class__ = self.Actor
        try:
            self.capture(p)
        finally:
            p.__class__ = f.Night
        self.audit()
        assert not (self.hit & ~self.free).any()
        assert (self.trace[...,5][self.hit] == 10).all() and (self.note[...,3][self.hit] < 0).all()
        return self

    def signals(self):
        """Compute the paired physical outcome only after both intents are set."""
        n, steps = self.free.shape
        site = np.where(self.view[...,1]>=0,SITE[self.before_position],-1).astype('i1')
        assert (site[self.hit]>=0).all()
        cues = np.full_like(site,-1)
        beam = np.zeros_like(self.wind)
        for j in range(2):
            matching = j ^ self.side ^ self.side[self.mate]
            own = self.hit & (site == j)
            far = self.hit[self.mate] & (site[self.mate] == matching[:,None]) & (self.mate[:,None] >= 0)
            bits = own.astype('i1')+2*far+4*self.wind[:,j]
            beam[:,j] = (self.wiring[:,j,None] & bits) != 0
            read = site == j
            cues[read] = bits[read]
            assert not (far & read & (self.view[...,2] < 0)).any()
        r = np.flatnonzero(self.a)
        q = self.mate[r]
        for j in range(2):
            np.testing.assert_array_equal(beam[r,j],beam[q, j^self.side[r]^self.side[q]])
        outcome = np.full_like(site,-1)
        r,t = np.nonzero((site[:,:-1]>=0) & (site[:,:-1] == site[:,1:]))
        outcome[r,t] = beam[r,site[r,t],t]
        return dict(site=site, cues=cues, outcome=outcome, wiring=self.wiring,
                    hit=self.hit, reach=self.reach, wind=self.wind, beam=beam)


def save_daily(p,m,state,network,tape,folder,name,specific):
    """Preserve every pre-existing memory independently, including last-slot queries."""
    minds, study = f.advance(p,m,tape)
    z = tape.compressed()
    # The B motion net retains its original coarse motor vocabulary.
    motion = continue_motion.advance(network,tape.view,z['act'],tape.begin)
    personal, records = update(tape.begin,tape.view,specific,state)
    f.save(p,minds,folder,name)
    body_hash = digest(folder/'body'/name)
    save(folder/'eyes'/name,ids=p.ids,mate=tape.mate,side=tape.side,marks=tape.marks,
         h=tape.h,body_hash=body_hash,**personal)
    save(folder/'network'/name,**motion)
    save(folder/'raw'/'old'/name,obs=tape.obs,note=tape.note,trace=tape.trace,asleep=tape.asleep,
         start=tape.start,**study,**records)
    return z


def run(job):
    seed,arm = job
    stamp = perf_counter()
    check_snapshot(LOCK)
    name = token(seed,arm)
    p,m,state,network = start(seed,arm)
    assert p.tick == CFG['start']*DAY
    t = Relay(p,STEPS,state).advance(p)
    events = t.signals()
    premium = np.where(t.hit,20,action(t.trace,t.note)).astype('i1')
    z = save_daily(p,m,state,network,t,OUT,name,premium)
    log, learned = learning.run(events['site'],events['cues'],events['outcome'],STEPS,begin=t.begin)
    assert (log['learned'] == (events['outcome'] >= 0).sum(1)).all()
    save(OUT/'lamps'/name,ids=p.ids,tick=p.tick,tail_site=events['site'][:,-1],
         tail_cues=events['cues'][:,-1],tail_beam=events['beam'][:,:,-1],wiring=t.wiring,**learned)
    # Keep only the actual questions, with their original row and time.
    row,col = np.nonzero(events['site'] >= 0)
    save(OUT/'raw'/name, **z, **events, high=p.first, specific=premium,
         row=row.astype('i2'), col=col.astype('i2'), predicted=log['prob'][row,col],models=log['models'])
    duration = round(perf_counter()-stamp,2)
    print(name,len(p.ids),duration,flush=True)
    return dict(seed=seed,arm=arm,n=len(p.ids),survived=p.alive.sum(),lowest=z['energy'].min(),
                steps=STEPS,reach=t.reach.sum(),hit=t.hit.sum(),asked=len(row),learned=log['learned'].sum(),
                duration=duration, **{k:digest(OUT/k/name) for k in ('body','minds','eyes','network','lamps')})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['plan','initial','confirm','all'])
    parser.add_argument('--workers',type=int,default=CFG['workers'])
    args = parser.parse_args()
    if args.stage=='plan' and not LOCK.exists():
        snapshot(LOCK, [ROOT/n for n in ('c_life.py','learning.py','continue_motion.py',
                        'config.json','PROTOCOL.md','PREPARATION.md','LEARN.md')])
    check_snapshot(LOCK)
    if args.stage == 'plan':
        return
    seeds = []
    if args.stage in ('initial','all'):
        seeds.extend(GROUPS['initial']+[EXAMPLE])
    if args.stage in ('confirm','all'):
        seeds.extend(GROUPS['check']+GROUPS['replication'])
    rows = run_jobs(run, [(s,a) for s in seeds for a in ARMS],args.workers)
    csvout(OUT/f'life-{args.stage}.csv',rows)


if __name__=='__main__':
    main()
