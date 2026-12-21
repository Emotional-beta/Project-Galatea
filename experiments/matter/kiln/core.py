"""A closed, discrete matter model. No presets or target outcomes in the kernel."""
from dataclasses import dataclass
import numpy as np
from numba import njit

# carrier, plus, minus, negative with an angle lock, negative cap, positive cap
POLE = np.array([0,1,-1,-1,-1,1],dtype=np.int8)
PORTS = np.array([0,4,4,4,1,1],dtype=np.int8)
POWER = np.array([0,2,2,2,5,5],dtype=np.int32)
SCALE = 1.0 / 4294967296


@dataclass(frozen=True)
class Rules:
    barrier: int = 4
    loose: float = .18
    linked: float = .94
    mobility: float = .24
    trap: bool = False       # collect the heat released by every new link
    freeze: bool = False     # disable link changes for a fixed-network test
    pivots: bool = True
    cap_power: int = 5

    def __post_init__(self):
        if not all(0 <= x <= 1 for x in (self.loose,self.linked,self.mobility)):
            raise ValueError("probabilities must be in [0,1]")
        if self.barrier < 0 or not 1 <= self.cap_power <= 32:
            raise ValueError("invalid activation cost or cap power")

    def powers(self):
        p=POWER.copy()
        p[4:]=self.cap_power
        return p


@njit(cache=True)
def _next(x):
    x = (x ^ (x << 13)) & 0xffffffff
    x ^= x >> 17
    return (x ^ (x << 5)) & 0xffffffff


@njit(cache=True)
def _evolve(width, z, h, b, deg, ids, rng, n, power, barrier, loose,
            linked, mobility, trap, freeze, pivots, counters):
    """Fixed-width random stream: 5 words per proposed local event, including nulls."""
    size=len(z)
    for _ in range(n * 4 * size):
        rng=_next(rng)
        e=int(rng*SCALE*(2*size))
        rng=_next(rng)
        op=rng >> 30
        rng=_next(rng)
        u=rng*SCALE
        rng=_next(rng)
        v=rng*SCALE
        rng=_next(rng)
        t=rng*SCALE
        i=e//2
        j=i+(width if e%2 else 1)
        if j>=size or (e%2==0 and j%width==0):
            continue
        if op<2:
            if u<(linked if b[e] else loose):
                total=h[i]+h[j]
                h[i]=int(v*(total+1))
                h[j]=total-h[i]
        elif op==2:
            if freeze or POLE[z[i]]*POLE[z[j]]!=-1:
                continue
            a=i if u<.5 else j
            energy=power[z[i]]*power[z[j]]
            if b[e]:
                if h[a]>=barrier+energy:
                    b[e]=0
                    deg[i]-=1
                    deg[j]-=1
                    h[a]-=energy
                    counters[1]+=1
                    counters[4]+=energy
            elif h[a]>=barrier and deg[i]<PORTS[z[i]] and deg[j]<PORTS[z[j]]:
                b[e]=1
                deg[i]+=1
                deg[j]+=1
                counters[0]+=1
                counters[3]+=energy
                if trap:
                    counters[2]+=energy
                else:
                    h[a]+=energy
        elif u<mobility:
            if deg[i]==0 and deg[j]==0:
                a=i
                c=j
            elif pivots and b[e] and deg[i]==1 and deg[j]==1:
                # Only a free dimer can pivot. The bond follows its moving end.
                anchor=i if v<.5 else j
                a=j if v<.5 else i
                direction=int(4*t)
                if direction==0:
                    if anchor%width==0:
                        continue
                    c=anchor-1
                elif direction==1:
                    if (anchor+1)%width==0:
                        continue
                    c=anchor+1
                elif direction==2:
                    c=anchor-width
                else:
                    c=anchor+width
                if c<0 or c>=size or deg[c]!=0:
                    continue
                ne=2*min(anchor,c)+int(direction>=2)
                b[e]=0
                b[ne]=1
                deg[a]=0
                deg[c]=1
                counters[6]+=1
            else:
                continue
            z[a],z[c]=z[c],z[a]
            h[a],h[c]=h[c],h[a]
            ids[a],ids[c]=ids[c],ids[a]
            counters[5]+=1
    return rng


class World:
    """One occupant per site. Heat moves with the occupant. Edge slots are right, down."""
    def __init__(self, grid, seed, bonded=False, rules=Rules(), heat=0):
        g=np.asarray(grid)
        if (g.ndim!=2 or min(g.shape)<2 or not np.issubdtype(g.dtype,np.integer)
                or g.min()<0 or g.max()>=len(POLE)):
            raise ValueError("invalid lattice or element")
        self.height,self.width=g.shape
        self.size=g.size
        self.rules=rules
        self.rng=int(seed)&0xffffffff
        if self.rng==0:
            raise ValueError("zero random stream")
        self.z=g.astype(np.int8).ravel().copy()
        self.original=self.z.copy()
        self.ids=np.arange(g.size,dtype=np.int32)
        self.h=np.broadcast_to(np.asarray(heat,dtype=np.int64),g.shape).flatten()
        if self.h.min()<0:
            raise ValueError("negative initial balance")
        self.b=np.zeros(2*g.size,np.int8)
        self.tick=self.external=0
        self.counters=np.zeros(7,np.int64)
        self.edges=np.arange(2*g.size)
        self.i=self.edges//2
        self.j=self.i+np.where(self.edges%2,self.width,1)
        valid=(self.j<g.size)&((self.edges%2==1)|(self.j%self.width!=0))
        self.valid=valid
        if isinstance(bonded,(bool,np.bool_)):
            if bonded:
                ix=self.i[valid]
                jx=self.j[valid]
                self.b[valid]=POLE[self.z[ix]]*POLE[self.z[jx]]==-1
        else:
            self.b[:]=np.asarray(bonded).reshape(self.b.shape)
        self.deg=self.degrees()
        self.start=int(self.h.sum())-self.binding()
        self.check()

    def step(self,n=1):
        if int(n)!=n or n<0:
            raise ValueError("invalid duration")
        r=self.rules
        self.rng=int(_evolve(self.width,self.z,self.h,self.b,self.deg,self.ids,
                            self.rng,int(n),r.powers(),r.barrier,r.loose,r.linked,
                            r.mobility,r.trap,r.freeze,r.pivots,self.counters))
        self.tick+=int(n)
        return self

    def degrees(self):
        if np.any(self.b[~self.valid]) or np.any((self.b<0)|(self.b>1)):
            raise ValueError("invalid edge")
        mask=self.b!=0
        return np.bincount(np.r_[self.i[mask],self.j[mask]],minlength=self.size).astype(np.int8)

    def binding(self):
        mask=self.b!=0
        p=self.rules.powers()[self.z]
        return int((p[self.i[mask]]*p[self.j[mask]]).sum())

    def apply(self, sites, amount, clamp=False):
        sites=np.asarray(sites,dtype=np.int64).ravel()
        if not sites.size:
            return
        if sites.min()<0 or sites.max()>=self.size or len(np.unique(sites))!=len(sites):
            raise ValueError("invalid or duplicate sites")
        old=self.h[sites]
        new=np.maximum(0,np.broadcast_to(np.asarray(amount,dtype=np.int64),old.shape)
                       + (0 if clamp else old))
        self.h[sites]=new
        self.external+=int((new-old).sum())

    def check(self):
        mask=self.b!=0
        assert np.array_equal(self.degrees(),self.deg)
        assert np.all((0<=self.deg)&(self.deg<=PORTS[self.z]))
        assert np.all(POLE[self.z[self.i[mask]]]*POLE[self.z[self.j[mask]]]==-1)
        assert self.h.min()>=0
        assert np.array_equal(np.sort(self.ids),np.arange(self.size))
        assert np.array_equal(self.z,self.original[self.ids])
        assert self.residual()==0, "heat ledger does not balance"

    def residual(self):
        return int(self.h.sum())-self.binding()+int(self.counters[2])-self.start-self.external

    def adjacency(self):
        links=self.b.reshape(self.height,self.width,2).astype(bool)
        return links[:,:-1,0], links[:-1,:,1]

    def shape(self, field):
        return field.reshape(self.height,self.width)

    def save(self,path):
        import json
        np.savez_compressed(path,grid=self.shape(self.original),z=self.z,ids=self.ids,
                            b=self.b,h=self.h,tick=self.tick,counters=self.counters,
                            external=self.external,start=self.start,rng=self.rng,
                            rules=json.dumps(vars(self.rules)))

    @classmethod
    def load(cls,path):
        import json
        with np.load(path,allow_pickle=False) as f:
            w=cls(f['grid'],int(f['rng']),rules=Rules(**json.loads(str(f['rules']))))
            for k in ('z','ids','b','h','counters'):
                setattr(w,k,f[k])
            for k in ('external','start','tick'):
                setattr(w,k,int(f[k]))
            w.deg=w.degrees()
            w.check()
            return w
