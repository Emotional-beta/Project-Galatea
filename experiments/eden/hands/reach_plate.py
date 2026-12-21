"""A two-place dish, one opening and an ordinary voluntary turn of a wheel."""
from types import SimpleNamespace
from reach_base import np,eq,DAY,SPAN,OPEN,TRIES,CYCLE,STAND,layouts
from room import probabilities,TURN,IDLE
from workshop import mix
from apprentice import Child,distance
from neighbor_life import Days

# 00 and 11 have the fruit behind the opening. The card is just two visible coordinates.
PICTURES = np.arange(4)
SLOT = np.array([2,1,0,5,4,3])
AWAY = 6
assert (TURN,IDLE)==(4,5)


def aligned(pic):
    return (pic%2)==(pic//2)


def choose_shape(prior,routine,hist):
    """Return turn probabilities for all four pictures, not their meanings."""
    n = len(routine)
    assert hist.shape==(n,4,2) and prior.shape==(n,6)
    legal = np.ones((n,5),bool)
    base = probabilities(legal,routine,prior)
    # Workshop.mix depends only on total and turn count for the turn marginal.
    # Other actions are a single residual category. They run their old policy.
    counts = np.zeros((n,4,6),"i4")
    counts[...,IDLE] = hist[...,0]
    counts[...,TURN] = hist[...,1]
    p = mix(np.repeat(base,4,axis=0),np.repeat(legal,4,axis=0),counts.reshape(-1,6))
    return base[:,TURN],p[:,TURN].reshape(n,4)


def differences(q):
    return (q[...,1]+q[...,2]-q[...,0]-q[...,3])/2.


def would_eat(group,j):
    """Read both sides of the first opening, without advancing any body."""
    p = group.p
    assert type(p) is Days and j%CYCLE==1 and p.tick%24!=0
    # In this phase Days.step neither restocks nor changes a tree. Previous step
    # has loaded the day's random tape. The two calls do not advance any RNG.
    assert p._date==p.tick//DAY
    draw = p.draws()
    p.__class__ = Child
    p.instrument = SimpleNamespace(loaded=group.day.loaded,kind=group.day.kind,
                                   close=distance(p.y.pos,group.day.site)<=1)
    try:
        shut = p.decide(draw)[0]
        def orient():
            d,knows,allowed = Child.orient(p)
            d[p.y.r,group.kind] = 0
            knows[p.y.r,group.kind] = True
            return d,knows,allowed
        p.orient = orient
        opened = p.decide(draw)[0]
    finally:
        del p.orient,p.instrument
        p.__class__ = Days
    # Use only eating, route and sleep choices. Free activity is still -1.
    return opened,shut


class Plate:
    """One physical tray per visit. The reserved fruit remains in the inventory."""
    def __init__(self,group,scheduled):
        p = group.p
        self.scheduled = np.array(scheduled,bool)
        n = len(p.ids)
        assert self.scheduled.shape==(n,)
        self.picture = layouts(p.seed,p.ids,group.block)
        self.hold = np.zeros(n,bool)
        self.loaded = np.zeros((n,SPAN),bool)
        self.access = np.zeros_like(self.loaded)
        self.open_read = np.full((n,TRIES),-2,"i1")
        self.closed_read = self.open_read.copy()
        self.kind = group.kind.copy()
        self.fertile = p.fertile().copy()

    def step(self,group,j,sky,command):
        """Only commands committed at the previous loading step can move the dish."""
        p = group.p
        k = j//CYCLE
        at = j%CYCLE
        access = self.access[:,j]
        if j<OPEN:
            if at==0:
                supply = p.provision()
                stock = np.minimum(3,p.stock[p.y.r,self.kind]+int(supply))
                self.hold = self.scheduled & (stock>=2)
            else:
                access[:] = self.hold & aligned(self.picture[:,k]^command.astype("i1"))
                if at==1:
                    valid = self.hold & STAND[p.y.pos]
                    if valid.any():
                        opened,shut = would_eat(group,j)
                        self.open_read[valid,k] = opened[valid]
                        self.closed_read[valid,k] = shut[valid]
            self.loaded[:,j] = self.hold
        else:
            assert not self.hold.any()
        group.step(j,sky,access)
        if j<OPEN:
            if at==1:
                relevant = self.open_read[:,k]!=-2
                decision = np.where(access,self.open_read[:,k],self.closed_read[:,k])
                actual = group.day.trace[:,j%DAY,5]
                assert np.all((~relevant)|(np.where(actual<=10,-1,actual)==decision))
                assert (group.bite==(access & (self.open_read[:,k]==11+self.kind))).all()
            # If a tree bite leaves one unit, it goes back to the tree. Never
            # re-use a claimed fruit, and do not wait for the next replenishment.
            self.hold &= ~group.bite & (p.stock[p.y.r,self.kind]>=2)
            if at==CYCLE-1:
                self.hold.fill(False)

    def data(self):
        return dict(scheduled=self.scheduled,picture=self.picture,loaded=self.loaded,
                    access=self.access,open_read=self.open_read,closed_read=self.closed_read,
                    kind=self.kind,fertile=self.fertile)
