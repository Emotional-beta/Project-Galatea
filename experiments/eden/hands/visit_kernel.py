"""004-E. Receiver-local projection and 003-B habit restricted to equivalent moves."""
from visit_base import np
from motion import CFG, SITE, KEY, G, probability, choose
from yard import D
from public_floor import BASE

DIR = np.arange(4)
BITS = (1<<DIR).astype("u1")
ALLOWED = (np.arange(16)[:,None] & BITS)!=0
WIDTH = ALLOWED.sum(1)
SMALL = np.arange(25)
CENTER = np.isin(SMALL%5,[1,2,3]) & np.isin(SMALL//5,[1,2,3])
KID_KEY = np.where(CENTER,(SMALL//5-1)*3+3-SMALL%5,9).astype("i1")
assert sorted(KID_KEY[CENTER])==list(range(9))


def projection(place,partner,side,other_side):
    """Physical line of sight. A resident already using the opposite pane takes priority."""
    a,b = np.where(place<BASE,place,12),np.where(partner<BASE,partner,12)
    active = SITE[a]>=0
    covered = active & (SITE[b]==(SITE[a]^side^other_side))
    return np.where(active & ~covered,KEY[a],9).astype("i1")


def eligible_mask(pos,bins,raw):
    # Same observable area and identical update to the K1 net, object and hand.
    # Match purpose/yard.py exactly. Endpoints in other regions keep all their old mass.
    to = D[pos]
    region = np.where(to==bins[:,0,None],0,np.where(to==bins[:,1,None],1,
                      np.where(to>=20,2,np.where((to==2)|(to==7),3,4))))
    same = region==region[np.arange(len(pos)),raw,None]
    legal = same & (to!=pos[:,None])
    assert legal[np.arange(len(pos)),raw].all()
    return (legal*BITS).sum(axis=1,dtype="u1")


def restricted(mask,raw,u,key,h):
    """Resample only within the chosen equivalence class, never whether to move."""
    ok = ALLOWED[mask]
    n = WIDTH[mask,None]
    rank = (ok & (DIR[None,:]<raw[:,None])).sum(1)
    uniform = (rank+u)/n[:,0]
    cnt = h[np.arange(len(h)),np.minimum(key,8)] * ok
    alpha,w = CFG["alpha"],CFG["weight"]
    base = ok/n
    b = (cnt + alpha*ok)/(cnt.sum(1,keepdims=True) + alpha*n)
    prob = np.where((key<9)[:,None], (1-w)*base+w*b,base)
    action = choose(prob,uniform)
    # Keep exact original draws for an uninformative visual history, even at a boundary.
    action = np.where((prob==base).all(1),raw,action).astype("i1")
    assert ok[np.arange(len(ok)),action].all()
    return action,prob


def child_turn(pos,bins,raw,u,key,h):
    mask = eligible_mask(pos,bins,raw)
    choice,prob = restricted(mask,raw,u,key,h)
    return choice,mask,prob
