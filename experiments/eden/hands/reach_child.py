"""004-F. Continue a visitor's own history and expose the fruit within reach."""
from reach_base import (BEGIN, BLOCKS, CONDITIONS, NATURAL, SPAN, OPEN, DAY, STAND,
                        prior_kid, np, eq, token, digest, readnp)
from neighbor_life import COMMON, Days, Y, restore, LagTape
from motion import scalar_draws
from visit_child import Children as Visitors, Visitor
from visit_base import BEGIN as VISIT_BEGIN, SPAN as VISIT_SPAN, OPEN as VISIT_OPEN


# The inherited daily loop and checkpoint still use 004-E's absolute age clock.
assert (SPAN,OPEN)==(VISIT_SPAN,VISIT_OPEN)
assert 14438400+600*(BEGIN-VISIT_BEGIN)==22732800


class Children(Visitors):
    def __init__(self,seed,arm,condition,block,ids=None):
        assert condition in CONDITIONS and 0 <= block < BLOCKS
        self.condition,self.block = condition,block
        self.begin = BEGIN+block*SPAN
        self.end = self.begin+SPAN
        self.reduced = ids is not None
        name = self.name = token(seed,arm)
        src = self.source = condition if condition in NATURAL else "linked"
        prior = prior_kid(condition,block)
        p = Days.load(prior/"body"/name)
        t = readnp(prior/"tool"/name)
        self.previous_tool = digest(prior/"tool"/name)
        self.sight_hash = digest(COMMON/src/name)
        eyes = readnp(COMMON/src/name)
        assert t["body_hash"]==digest(prior/"body"/name)
        assert t["observation_hash"]==self.sight_hash and (t["hide"]<0).all()
        assert p.seed==seed and p.arm==arm and p.tick+Y["days_start"]==self.begin
        assert p.mode=="steady" and p.alive.all() and p.shift==0 and p.burn==.5
        eq(p.ids,np.arange(len(p.ids)))
        eq(t["ids"],p.ids)
        eq(p.y.at,22732800+600*(self.begin-BEGIN))
        with np.load(prior/"window"/name) as past:
            eq(past["ids"],p.ids)
            assert past["begin"]+SPAN==self.begin
            h = past["h"]
            assert h.shape==(len(p.ids),9,4)
        if self.reduced:
            ids = np.asarray(ids,dtype=int)
            p = p.select(ids)
            h = h[ids]
            t,eyes = ({k:v[ids] if v.ndim else v for k,v in data.items()}
                      for data in (t,eyes))
        self.p,self.t,self.eyes = p,t,eyes
        self.m = restore(p,t,eyes,src)
        self.tape = LagTape(p,t,self.begin,self.end)
        self.logs = []
        n = len(p.ids)
        self.h0,self.h = h,h.copy()
        self.key = np.full((n,SPAN),9,"i1")
        self.raw_dir = np.full((n,SPAN),-1,"i1")
        self.mask = np.zeros((n,SPAN),"u1")
        self.chance = np.zeros((n,SPAN,4),"f4")
        self.u = scalar_draws(seed,p.ids,p.tick,SPAN)
        self.kind = 1-t["kind"]
        self.table_eat = np.zeros((n,SPAN),bool)
        self.bite = np.zeros(n,bool)

    def step(self,j,sky,access):
        p = self.p
        access = np.asarray(access,dtype=bool)
        assert access.shape==self.kind.shape
        reach = access & STAND[p.y.pos]

        def orient():
            # Days.step has applied this tick's supply before the decision.
            d,knows,available = Visitor.orient(p)
            assert (p.stock[p.y.r,self.kind][access]>=2).all()
            rows = np.flatnonzero(reach)
            d[rows,self.kind[rows]] = 0
            knows[rows,self.kind[rows]] = True
            return d,knows,available

        p.orient = orient
        try:
            super().step(j,sky)
        finally:
            del p.orient
        self.bite = reach & (self.day.trace[:,j%DAY,5]==11+self.kind)
        self.table_eat[:,j] = self.bite

    def results(self):
        return dict(super().results(),table_eat=self.table_eat)
