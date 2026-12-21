"""004-G. Turn simultaneous local sensations into seven pairs, with no target in the inputs."""
from numba import njit
from canopy_base import (np,eq,SPAN,DAY,CYCLE,SHADE,SITES,readnp,save,previous)
import canopy_net as net
from neighbor_eye import visible, following, fit
from daylife import X,Y

G,H = net.G,net.H
MASK = np.arange(G)==4
NAMES = ("place","body","hand","time","neighbor","pattern","fruit")
CLOCK = np.arange(DAY)*2*np.pi/DAY
TIME = np.stack((np.cos(CLOCK),np.sin(CLOCK)),axis=1)
# Texture consists of two raw components, each of which has four levels.
TEXTURE = np.array([(i//4,i%4) for i in range(16)])*(2./3.)-1.
XY = np.stack((X-2,Y-2),axis=1)/2.


def observe(pos,energy,s,hand,clock,awake,actor,mark,colors):
    """No latent variable can be supplied for a missing measurement."""
    n = len(pos)
    eyes = actor>=0
    clear = colors>=0
    seen = np.broadcast_to(awake[:,None],(n,G)).copy()
    seen[:,4] &= eyes
    seen[:,5] &= eyes
    seen[:,6] &= clear
    a = np.zeros((n,G,2))
    a[:,0] = XY[pos]
    a[:,1,0] = energy/48.-1.
    a[:,1,1] = 2*s-1.
    a[:,2] = 2.*(hand<0)-1.
    a[:,3] = TIME[clock%DAY]
    a[eyes,4] = XY[actor[eyes]]
    a[eyes,5] = TEXTURE[mark[eyes]]
    a[clear,6,0] = 2.*colors[clear]-1.
    a[clear,6,1] = -a[clear,6,0]
    a[~seen] = 0.
    return a,seen


@njit(cache=True)
def no_trail(w,v,trace,x):
    """Keep current position and all other senses. Only the past position trace is removed."""
    n = len(w)
    out = np.zeros(n)
    for i in range(n):
        q = v[i,12,-1]
        for j in range(H):
            a = w[i,j,-1]
            for g in range(6):
                d = 2*g
                piece = w[i,j,d]*x[i,g,0]+w[i,j,d+1]*x[i,g,1]
                if g!=4:
                    piece += w[i,j,14+d]*trace[i,d]
                    piece += w[i,j,15+d]*trace[i,d+1]
                a += piece
            q += np.tanh(a)*v[i,12,j]
        out[i] = q
    return out


@njit(cache=True)
def accumulate(seen,x,pred,parts,deleted,nobs,loss,penalty,lesion):
    for i in range(len(seen)):
        for g in range(G):
            if not seen[i,g]:
                continue
            nobs[i,g] += 1
            for k in range(2):
                e = pred[i,g,k]-x[i,g,k]
                loss[i,g] += .5*e*e
                for j in range(H):
                    r = parts[i,g,j,k]
                    penalty[i,g,j] += .5*r*(r-2*e)
                if deleted is not None:
                    for z in range(G):
                        r = deleted[i,g,z,k]-x[i,g,k]
                        lesion[i,g,z] += .5*(r*r-e*e)


class Senses:
    def __init__(self,p,c,b,name,meta):
        self.c,self.b = c,b
        fresh = net.empty(p.seed,p.ids)
        self.rank = None
        if b:
            src = readnp(previous(c,b)/"net"/name)
            eq(src["ids"],p.ids)
            assert src["tick"]==p.tick+94320
            self.state = {k:src[k] for k in fresh}
            if b>=2:
                self.rank = src["rank"]
        else:
            self.state = fresh
        self.nobs = np.zeros_like(fresh["count"])
        self.prior = self.state["count"].copy()
        n = len(p.ids)
        self.loss = np.zeros((n,G))
        self.penalty = np.zeros((n,G,H))
        self.lesion = np.zeros((n,G,G))
        self.meta = meta
        self.dark = meta["dark"]
        self.layout = meta["separate" if c=="separate" else "alloc"]
        self.partner = meta["partner"].repeat(DAY,axis=1)
        self.truth = self.layout.repeat(CYCLE,axis=1)
        self.open = np.zeros(n,bool)
        self.offered = np.zeros(n,bool)
        self.awake = np.zeros((n,SPAN),bool)
        self.dim,self.first = self.awake.copy(),self.awake.copy()
        self.actor = np.full((n,SPAN),-1,"i1")
        self.mark = self.actor.copy()
        self.opts = np.full((n,SPAN,6),-2,"i1")
        self.output = np.full((n,SPAN,3),.5)
        self.preference = np.zeros((n,SPAN),"f4")

    def sense(self,p,j,day):
        slot = j%CYCLE
        pos = p.y.pos
        awake = ~p.asleep
        self.awake[:,j] = awake
        if slot==0:
            p.tree[:] = SITES[self.truth[:,j,None]^np.arange(2)]
            self.open[:] = ~self.dark
            self.offered[:] = False
        # The presence of a body at either landing lifts the shutter until the next
        # provisioning. A shortage is exposed, never an invisible impossible route.
        stock = np.minimum(p.stock+int(p.provision()),3)
        stock[p.y.r,day.kind] -= day.loaded
        self.open |= (slot>=SHADE)|(pos==5)|(pos==19)|(stock<=0).any(1)
        self.dim[:,j] = ~self.open
        who = self.partner[:,j]
        there = pos[who]
        look = awake&visible(pos)&visible(there)&(self.c!="screen")
        a = self.actor[:,j]
        m = self.mark[:,j]
        a[look] = there[look]
        m[look] = self.meta["marks"][who[look]]
        color = np.where(self.open&awake,self.truth[:,j],-1)
        x,seen = observe(pos,p.y.energy,p.s,p.y.obj,p.tick,awake,a,m,color)
        before = no_trail(self.state["w"],self.state["v"],self.state["trace"],x)
        y,masked,parts,removed = net.step(self.state,x,seen,awake,MASK,self.rank)
        accumulate(seen,x,y,parts,removed,self.nobs,self.loss,self.penalty,self.lesion)
        # Both colors are physically complementary. Neither the sensory input nor
        # the actuator imposes the relationship on the network's learned weights.
        if not (y[:,6,0]==-y[:,6,1]).all():
            raise AssertionError("Color predictions not complementary")
        left = self.output[:,j]
        left[awake] = np.clip(.5+.5*np.column_stack(
            (y[:,6,0],masked[:,6,0],before))[awake],0.,1.)
        self.prob,self.blind,self.now = [np.column_stack((v,1.-v)) for v in left.T]

    def store(self,folder,name,p,begin,end):
        eq(self.prior+self.nobs,self.state["count"])
        assert all(np.isfinite(v).all() for v in (*self.state.values(),self.output,self.penalty,self.lesion))
        rank = self.rank if self.rank is not None else (
            np.argsort(-self.penalty,axis=2,kind="stable")[:,:,:4].astype("i4"))
        save(folder/"net"/name,ids=p.ids,tick=end,**self.state,rank=rank,nobs=self.nobs,
             loss=self.loss,penalty=self.penalty,lesion=self.lesion)
        save(folder/"light"/name,ids=p.ids,begin=begin,dark=self.dark,mirror=self.meta["mirror"],
             first=self.first,awake=self.awake,dim=self.dim,actor=self.actor,mark=self.mark,
             prob=self.output[...,0],blind=self.output[...,1],now=self.output[...,2],
             opts=self.opts,preference=self.preference,fertile=p.fertile(),truth=self.truth,
             partner=self.partner)
        # The old observers still see movement. The frosted glass hides tree removal
        # as well as fruit color. Do not create fictitious off-camera meals.
        past = readnp(previous(self.c,self.b)/"social"/name)
        assert past["tick"]==begin
        for k in ("ids","pairs","phase","marks"):
            eq(past[k],self.meta[k])
        same = np.arange(SPAN)%DAY!=DAY-1
        both = (self.actor>=0)&(following(self.actor,-1)>=0)&same[None,:]
        eq(self.partner[both],following(self.partner,-1)[both])
        move = np.where(both&(self.actor//5==2),following(self.actor)!=self.actor,-1).astype("i1")
        scene = np.broadcast_to(((np.arange(SPAN)%DAY)//36).astype("i1"),self.actor.shape)
        view = dict(mark=self.mark,actor=self.actor,scene=scene,move=move,
                    fruit=np.full_like(move,-1),both=both)
        log,memory,forecast = fit(view,begin,past)
        assert not forecast
        for k,v in memory.items():
            if k.startswith("fruit_"):
                eq(v,past[k])
        save(folder/"view"/name,ids=p.ids,begin=begin,**view,**log)
        save(folder/"social"/name,ids=p.ids,tick=end,pairs=past["pairs"],phase=past["phase"],
             marks=past["marks"],**memory)
