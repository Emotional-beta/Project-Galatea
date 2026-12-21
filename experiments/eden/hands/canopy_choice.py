"""004-G. A dark landing is a known place with an uncertain fruit, not a hidden action code."""
from canopy_base import np, eq, SITES
from daylife import compare_future, dist, X, Y
from apprentice import Child
from visit_child import Visitor

# Values in the diagnostic log. A negative number below -1 means no dark decision.
OTHER = -2
FREE, NAP, BASKET = -1, 2, 3
LEFT,RIGHT = 0,1
# Column order: network, no observed positions, no past positions, flat estimate, endpoints.
LIVE, OCCLUDED, NOW, FLAT, A, B = range(6)


def choose(scores, noise, snooze, cost, nearby, fruit, ps):
    """Pure choice. No location truth, partner identity, hidden hunger or future outcome."""
    # scores is the old body's subjective value of its two kinds of food after digestion.
    # ps[n,alternatives,side] is the estimated chance of type B at each visible landing.
    assert ps.ndim==3 and ps.shape[2]==2 and len(ps)==len(scores)
    gain = scores[:,0,None,None]+ps*(scores[:,1]-scores[:,0])[:,None,None]
    value = gain*.93-.010+noise[:,None,:]
    side = value.argmax(2).astype("i1")
    best = value.max(2)
    row = np.arange(len(scores))
    basket = np.where(nearby,scores[row,fruit]+noise[row,fruit],-100.)
    take = basket[:,None]>best
    best = np.maximum(best,basket[:,None])-cost[:,None]
    nap = (snooze[:,None]>0)&(snooze[:,None]>best)
    return np.where(nap,NAP,np.where(best>0,np.where(take,BASKET,side),FREE)).astype("i1")


def walk(pos,seen,draw,side):
    # Physical motor program for a known place, identical for either possible fruit there.
    start = pos[:,None]
    end = SITES[None,:]
    needed = np.stack((X[end]<X[start],X[end]>X[start],Y[end]<Y[start],Y[end]>Y[start]),axis=2)
    assert ((seen[:,None,:]>0)|~needed).all()
    avail = needed[np.arange(len(pos)),side]
    assert avail.any(1).all()
    return (avail*draw[:,[2,3,5,6]]).argmax(1)


def alternatives(prob,dropped,now):
    n = len(prob)
    flat = np.full((n,2),.5)
    ends = np.broadcast_to([0.,1.],(n,2))
    return np.stack((prob,dropped,now,flat,ends,1.-ends),axis=1)


def ordinary(p,draw,tree,snooze,meal):
    """Reproduce the old steady policy on lit rows, with no access to any covered tree."""
    pos = p.y.pos[:,None]
    req = np.stack((X[tree]<X[pos],X[tree]>X[pos],Y[tree]<Y[pos],Y[tree]>Y[pos]),axis=2)
    available = (p.seen[:,None,:]>0)&req
    knows = (~req|available).all(2)
    d = dist(pos,tree)
    item = p.instrument
    r = p.y.r
    knows[r,item.kind] &= p.stock[r,item.kind]>item.loaded.astype(int)
    i = np.flatnonzero(item.loaded&item.close)
    d[i,item.kind[i]] = 0
    knows[i,item.kind[i]] = True
    steps = (d+p.stride-1)//p.stride
    value = meal*.93**steps-.010*steps+(draw[:,:2]-.5)*.004
    value = np.where(knows&(p.stock>0),value,-100.)
    j = value.argmax(1)
    score = value[r,j]-p.stop_cost*(p.y.obj<0).any(1)
    nap = (snooze>0)&(snooze>score)
    seek = (score>0)&~nap
    eat = seek&(d[r,j]==0)
    direction = (available[r,j]*draw[:,[2,3,5,6]]).argmax(1)
    return np.where(nap,13,np.where(eat,11+j,np.where(seek,14+j,-1))),direction


class Resident(Visitor):
    def decide(self,draw):
        view = self.visit
        j = view.j
        dim = view.dim[:,j]
        # Keep hidden arrangements entirely out of the comparison.
        tree = np.broadcast_to(SITES,self.tree.shape).copy()
        tree[~dim] = self.tree[~dim]
        snooze,meal = compare_future(self.tick-12,self.asleep,self.s,
                                    self.y.energy+self.expected.sum(1),self.belief,False,self.retuned)
        act,direction = ordinary(self,draw,tree,snooze,meal)
        # On the first tick of each day check the lit policy against the inherited one.
        if j%144==0:
            physical = self.tree
            self.tree = tree
            try:
                x,y = Child.decide(self,draw)
            finally:
                self.tree = physical
            eq(act[~dim],x[~dim])
            eq(direction[~dim],y[~dim])
        r = np.flatnonzero(dim)
        if not len(r):
            return act,direction
        assert self.alive.all() and self.stride==8
        assert not np.isin(self.y.pos[r],SITES).any()
        item = self.instrument
        assert (self.stock[r]>0).all()
        assert (self.stock[r,item.kind[r]]>item.loaded[r].astype(int)).all()
        ps = alternatives(view.prob[r],view.blind[r],view.now[r])
        choices = choose(meal[r],(draw[r,:2]-.5)*.004,snooze[r],
                         self.stop_cost*(self.y.obj[r]<0).any(1),
                         (item.loaded&item.close)[r],item.kind[r],ps)
        view.opts[r,j] = choices
        # At either endpoint a possible departure. Before the first such opportunity
        # neither the estimated identity nor any intervened estimate could change a step.
        possible = np.isin(choices[:,[A,B]],[LEFT,RIGHT]).any(1)
        assert not (np.isin(choices[:,:4],[LEFT,RIGHT]).any(1)&~possible).any()
        assert (choices[~possible]==choices[~possible,:1]).all()
        view.first[r,j] = possible&~view.offered[r]
        view.offered[r] |= possible
        view.preference[r,j] = meal[r,1]-meal[r,0]
        chosen = choices[:,LIVE]
        act[r] = np.where(chosen==NAP,13,np.where(chosen==BASKET,11+item.kind[r],-1))
        move = (chosen==LEFT)|(chosen==RIGHT)
        if move.any():
            m = r[move]
            side = chosen[move]
            direction[m] = walk(self.y.pos[m],self.seen[m],draw[m],side)
            # Only the environment translates the already committed location into
            # Days.step's physical route index. The network never sees this index.
            dest = SITES[side]
            kind = (self.tree[m,1]==dest).astype(int)
            eq(self.tree[m,kind],dest)
            act[m] = 14+kind
        return act,direction
