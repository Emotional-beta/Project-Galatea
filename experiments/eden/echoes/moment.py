"""A branch after H. Perceptual transitions replace the daily retrieval window."""
import sys
from concurrent.futures import ProcessPoolExecutor

from echo import Echo, RAW, OUT, SEEDS, CFG, LOOK, w, mem, np, DAY

DEST = OUT/'paired'
D0, LENGTH, SALT = 282, 14, 29511
STEPS = LENGTH*DAY
EMPTY = mem.EMPTY


def respond(previous, image, film, wire, past):
    """A blank, a new location, and a changed local feature are all handled here."""
    decision = np.full(len(image),-1,'i1')
    m = np.flatnonzero((image != EMPTY)&(image != previous))
    if len(m):
        view = mem.BITS[image[m],1:3]
        support = mem.associates(wire[m],past[m],view)
        decision[m],_ = mem.compete(film[m],image[m]>>3,support.max(1),CFG['threshold'])
    return decision


class Moment(Echo):
    def dawn(self):
        super().dawn()
        self.onset = np.stack([np.random.default_rng([SALT,self.seed,int(i),self.tick//DAY])
                               .integers(1,84,size=4,dtype='u1') for i in self.ids])

    def decide(self,draw):
        act,direction = w.Meadow.decide(self,draw)
        self.flash[act==13] = 0
        site = LOOK[self.y.pos]
        r = np.flatnonzero((site>=0)&(act!=13)&self.alive)
        j = site[r]
        slot = self.tick%DAY
        # Only the renderer sees the opening schedule. No day or trial ID is
        # passed to the change detector. Bits are gust, local bed, wild flowers.
        sky = self.gust[r,j].astype('u1')
        bed = (self.estate[r,j,0]%10==4).astype('u1')
        petals = self.wild[r,j] & (slot>=self.onset[r,j])
        image = np.full(len(act),EMPTY,'u1')
        image[r] = j*8 + sky + bed*2 + petals*4
        changed = r[image[r]!=self.last_image[r]]
        win = np.full(len(act),-1,'i1')
        if len(changed):
            loc = site[changed]
            win[changed] = respond(self.last_image[changed],image[changed],
                self.film[changed],self.wire[changed],self.book[changed,loc])
        hit = np.flatnonzero(win>=0)
        if len(hit):
            trace = self.film[hit,win[hit]]
            self.flash[hit,1:] = trace
            self.flash[hit,0] = CFG['span']
        if hasattr(self,'observer'):
            self.observer.exposure(self,r,j,image,win)
        # Record the first view as in H, even if a day boundary had no visual edge.
        fresh = self.book[r,j,0]<128
        self.book[r[fresh],j[fresh],0] = 128+16*(image[r[fresh]]&7)
        self.last_image[:] = image
        return act,direction


class Witness:
    def __init__(self,p):
        n = len(p.ids)
        self.start_tick = p.tick
        self.trace = np.empty((n,STEPS,16),'f4')
        self.note = np.empty((n,STEPS,5),'i1')
        self.route = np.full((n,STEPS),-1,'i1')
        self.changed = np.zeros((n,STEPS),bool)
        self.images = np.empty((n,STEPS),'u1')
        self.picks = np.full((n,STEPS,3),EMPTY,'u1')
        self.onset = np.empty((n,LENGTH,4),'u1')
        self.gust = np.empty((n,LENGTH,4),bool)
        self.wild = np.empty_like(self.gust)
        self.start = p.y.pos.copy()
        self.hand = p.finger.copy()
        self.events = []

    def used(self,tick,r,tag,changed):
        self.route[r,tick-self.start_tick] = tag
        self.changed[r,tick-self.start_tick] = changed

    def exposure(self,p,r,j,image,win):
        t = p.tick-self.start_tick
        self.images[:,t] = image
        active = np.flatnonzero(win>=0)
        self.picks[active,t] = p.film[active,win[active]]
        keep = (t%DAY==p.onset[r,j]) & (p.last_image[r]>>3==j)
        if keep.any():
            a,b = r[keep],j[keep]
            self.events.append((a,np.full(len(a),t),b,p.last_image[a],image[a],
                                p.film[a],p.book[a,b],win[a]))

    def record(self,p,z,note):
        t = p.tick-1-self.start_tick
        self.trace[:,t],self.note[:,t] = z,note
        if t%DAY==0:
            d = t//DAY
            self.onset[:,d],self.gust[:,d],self.wild[:,d] = p.onset,p.gust,p.wild

    def save(self,p,token,folder=DEST):
        obs = {k:v for k,v in vars(self).items() if isinstance(v,np.ndarray)}
        assert self.events
        obs.update({k:np.concatenate(v) for k,v in
                    zip(('r','t','j','before','now','film','past','win'),zip(*self.events))})
        np.savez_compressed(folder/f'run-{token}',ids=p.ids,wire=p.wire,delay=p.delay,
                            release=p.release,**obs)


def run(job):
    token = w.key(*job)
    p = Moment.load(RAW/f'end282-{token}')
    assert p.tick==D0*DAY and p.coupled.all()
    p.last_image = np.full(len(p.ids),EMPTY,'u1')
    wire = p.wire.copy()
    tape = p.observer = Witness(p)
    for _ in range(STEPS):
        p.step()
    del p.observer
    np.testing.assert_array_equal(wire,p.wire)
    assert p.alive.all() and p.tick==(D0+LENGTH)*DAY
    np.testing.assert_allclose(p.y.energy,p.startE+p.totalgain-p.spill-p.spent,rtol=0,atol=1e-7)
    np.testing.assert_array_equal(p.y.at,p.startAt+600*p.tick)
    p.save(DEST/f'end296-{token}')
    tape.save(p,token)
    print(token,len(p.ids),int(tape.wild.sum()),flush=True)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    seeds = list(map(int,sys.argv[1:])) or SEEDS
    with ProcessPoolExecutor(max_workers=CFG['workers']) as pool:
        list(pool.map(run,[(s,a) for s in seeds for a in w.CFG['arms']]))
