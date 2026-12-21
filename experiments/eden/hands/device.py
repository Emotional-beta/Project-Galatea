"""004-A, personal histories of touch and visible food. No social inputs."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "unmet"))
from g_life import Household, DAY, np
from public_floor import _x, _y, G, BASE
from room import House

CFG = json.loads((ROOT / "elder.json").read_text(encoding="utf8"))
START = CFG["start_day_end"]*DAY
STEPS = (CFG["train_days"]+CFG["test_days"])*DAY
PAGE = np.dtype([("tick","<i4"),("first","i1"),("second","i1"),("fruit","i1")])


def empty(n):
    return np.full((n,CFG["sequence_capacity"]), -1, PAGE)


def predicted(pages):
    """Empirical visible fruit frequencies per tried pair, including empty baskets."""
    out = np.zeros((len(pages),4,2))
    for code in range(4):
        hit = (pages["first"] == code//2) & (pages["second"] == code%2)
        n = hit.sum(1).clip(min=1)
        for k in range(2):
            out[:,code,k] = (hit & (pages["fruit"] == k)).sum(1)/n
    return out.reshape(-1,2,2,2)


def policy(freq, last, energy, incoming, belief):
    """Only personal evidence, the action just made and expected bodily effects."""
    need = np.maximum(0., CFG["reserve"]-energy-incoming)
    gain = np.minimum(need[:,None], belief)
    q = np.einsum("nijk,nk->nij", freq, gain)
    option = q.max(axis=2)
    r = np.flatnonzero(last >= 0)
    option[r] = q[r,last[r]]
    weights = np.column_stack((np.exp(option/CFG["temperature"]),np.full(len(q),4.)))
    eps = CFG["explore"]
    return (1-eps)*weights/weights.sum(1,keepdims=True)+eps*np.array([1.,1.,4.])/6


def mechanism(rule, first, second):
    # Physical coupling belongs only to the device.
    return (first == rule) & (second == 1-rule)


def installation(p, reverse):
    assert p.tick == START
    rank = np.argsort(p.ids)
    design = np.empty(len(rank), "i1")
    rng = np.random.default_rng([CFG["layout_seed"],p.seed])
    design[rank] = rng.permutation(len(rank)) % 4
    kind = p.belief.argmax(1).astype("i1")
    side = 2*(design//2)-1
    tree = p.tree[p.y.r,kind]
    site = np.array([G.index[_x[t]+s,_y[t]] for t,s in zip(tree,side)])
    return dict(side=side, site=site, kind=kind, rule=(design%2)^int(reverse),
                basket=np.zeros(len(rank),bool), last=np.full(len(rank),-1,"i1"),
                pages=empty(len(rank)), head=np.zeros(len(rank),"i1"))


def independent_draws(p, steps):
    first, offset = divmod(p.tick, DAY)
    days = (steps+offset+DAY-1)//DAY
    return np.stack([np.concatenate([np.random.default_rng(
        [CFG["draw_seed"],p.seed,int(i),first+d]).random(DAY) for d in range(days)])
        [offset:offset+steps] for i in p.ids])


class Resident(House):
    def orient(self):
        d, knows, available = super().orient()
        t = self.observer
        # Indoor routing projects room cells to their outdoor exit for distance only.
        t.close = (self.y.pos < BASE) & (
            abs(_x[self.y.pos]-_x[t.site])+abs(_y[self.y.pos]-_y[t.site]) <= 1)
        r = np.flatnonzero(t.close & t.basket)
        # Even at the original tree the tray is reachable. Total stock includes it.
        d[r,t.kind[r]] = 0
        knows[r,t.kind[r]] = True
        return d, knows, available

    def play(self, mask, draw):
        used = self.observer.choose_tool(self, mask)
        if not used.any():
            return super().play(mask,draw)
        rest = mask & ~used
        coarse = np.full(len(mask),10,int)
        if rest.any():
            coarse[rest] = super().play(rest,draw)
        self.routine[used,0] += .012*(.5-self.routine[used,0])
        return coarse[mask]


class Orchard(Household):
    Actor = Resident

    def __init__(self,p,steps,eyes,room,device):
        super().__init__(p,steps,eyes,prior=room)
        for key in ("side","kind","rule","site","basket","last","pages","head"):
            # The inherited side is the window orientation.
            setattr(self, "mount" if key=="side" else key, device[key].copy())
        self.freq = predicted(self.pages)
        self.random_tool = independent_draws(p,steps)
        self.ref = (p.y.energy.copy(),p.expected.sum(1),p.belief.copy())
        self.op = np.full(self.free.shape,-1,"i1")
        self.phase = self.op.copy()
        self.drop = np.zeros_like(self.free)
        self.eat = np.zeros_like(self.free)
        self.loaded = np.zeros_like(self.free)
        self.in_reach = np.zeros_like(self.free)
        self.p0 = np.zeros(self.free.shape,"f4")
        self.p1 = self.p0.copy()
        self.need = self.p0.copy()
        self.stock_at = self.op.copy()

    def before(self,p,act):
        super().before(p,act)
        j = p.tick-self.begin
        self.loaded[:,j] = self.basket
        self.in_reach[:,j] = self.close
        self.stock_at[:,j] = p.stock[p.y.r,self.kind]
        self.eat[:,j] = self.close & self.basket & (act == 11+self.kind)

    def choose_tool(self,p,mask):
        j = p.tick-self.begin
        rows = np.flatnonzero(mask & self.close & ~self.basket & (self.stock_at[:,j]>0)
                              & (p.y.obj>=0).all(1))
        used = np.zeros_like(mask)
        if len(rows):
            self.phase[rows,j] = self.last[rows]>=0
            energy, incoming = p.y.energy[rows], p.expected[rows].sum(1)
            self.need[rows,j] = np.maximum(0.,CFG["reserve"]-energy-incoming)
            prob = policy(self.freq[rows],self.last[rows],energy,incoming,p.belief[rows])
            self.p0[rows,j], self.p1[rows,j] = prob[:,:2].T
            pick = (self.random_tool[rows,j,None] >= prob[:,:2].cumsum(1)).sum(1)
            doing = rows[pick<2]
            self.op[doing,j] = pick[pick<2]
            used[doing] = True
        return used

    def record(self,p,z,note):
        super().record(p,z,note)
        j = p.tick-1-self.begin
        self.basket[self.eat[:,j]] = False
        touch = self.op[:,j]
        r = np.flatnonzero((touch>=0) & (self.last>=0))
        if len(r):
            moved = mechanism(self.rule[r],self.last[r],touch[r])
            self.basket[r] = moved
            self.drop[r,j] = moved
            # The observer sees fruit identity or an empty tray, never the rule.
            fruit = np.where(self.basket[r],self.kind[r],-1)
            self.pages[r,self.head[r]] = np.rec.fromarrays(
                [np.full(len(r),p.tick-1),self.last[r],touch[r],fruit],dtype=PAGE)
            self.head[r] = (self.head[r]+1)%self.pages.shape[1]
            self.freq[r] = predicted(self.pages[r])
        self.last[:] = np.where(self.last<0,touch,-1)

    def state_tool(self):
        return dict(side=self.mount, site=self.site, rule=self.rule, kind=self.kind,
                    basket=self.basket, last=self.last, pages=self.pages, head=self.head)

    def trials(self):
        reset = np.full(len(self.ids),-1,"i1")
        probe = policy(self.freq,reset,*self.ref)
        flip = policy(self.freq.swapaxes(1,2),reset,*self.ref)
        blank = policy(np.zeros_like(self.freq),reset,*self.ref)
        full = policy(self.freq,reset,np.full(len(reset),CFG["reserve"]),*self.ref[1:])
        np.testing.assert_allclose(blank,full)
        np.testing.assert_allclose(probe[:,[1,0,2]],flip)
        return dict(ids=self.ids, mate=self.mate, begin=self.begin, rule=self.rule,
                    kind=self.kind, side=self.mount, op=self.op, phase=self.phase, drop=self.drop,
                    eat=self.eat, sleep=self.trace[...,5]==13, energy=self.trace[...,6],
                    p0=self.p0, p1=self.p1, need=self.need, stock=self.stock_at, loaded=self.loaded,
                    close=self.in_reach, draw=self.random_tool, probe=probe, flip=flip,
                    blank=blank, full=full, ref_energy=self.ref[0], ref_incoming=self.ref[1],
                    ref_belief=self.ref[2])
