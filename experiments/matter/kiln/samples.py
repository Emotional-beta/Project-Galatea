"""Initial layouts, boundary operations and readouts, separate from local rules."""
import sys
from pathlib import Path
import numpy as np

from core import World, Rules
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from elastic import network_shear


def crystal(height,width):
    y,x=np.indices((height,width))
    return np.where((x+y)%2,1,np.where(y%2,2,3)).astype(np.int8)


def strip(seed, rules=Rules(), width=28, height=12, bonded=False):
    return World(crystal(height,width),seed,bonded=bool(bonded),rules=rules)


def immersed(seed, rules=Rules(), width=28, height=12, fill=4, radius=4):
    base=np.zeros((height,width),dtype=np.int8)
    a=width//2-radius
    b=width//2+radius
    base[:,a:b]=crystal(height,2*radius)
    w=World(base,seed,bonded=True,rules=rules)
    # All sites outside the plate are initially unbound, including its interface.
    w.original[w.z==0]=fill
    w.z[w.z==0]=fill
    w.check()
    return w


def impulse(w,size=12,depth=2):
    w.apply(np.arange(w.size).reshape(w.height,w.width)[:,:depth],size)


def stiffness(w):
    k=network_shear(*w.adjacency(), w.shape(w.z)==3)
    return 0. if k<1e-10 else k


def displaced(w):
    return float(np.mean(w.ids!=np.arange(w.size)))


def escape(w, distance=2):
    """Fraction of initial plate occupants at least distance columns outside either face."""
    mask=(w.original>0)&(w.original<=3)
    orig=np.flatnonzero(mask)%w.width
    current=np.flatnonzero(mask[w.ids])%w.width
    return float(((current<=orig.min()-distance)|(current>=orig.max()+distance)).mean())


def bond_columns(w):
    """Each column counts rod endpoints. Maximal interior degree is four."""
    return w.shape(w.deg).sum(axis=0)/(4*w.height)


def spanning(w):
    horiz,vert=w.adjacency()
    todo=list(range(0,w.size,w.width))
    seen=set(todo)
    for p in todo:
        y,x=divmod(p,w.width)
        if x==w.width-1:
            return True
        for d,ok in [(1,horiz[y,x]),(-1,x>0 and horiz[y,x-1]),
                     (w.width,y<w.height-1 and vert[y,x]),(-w.width,y>0 and vert[y-1,x])]:
            if ok and p+d not in seen:
                todo.append(p+d)
                seen.add(p+d)
    return False
