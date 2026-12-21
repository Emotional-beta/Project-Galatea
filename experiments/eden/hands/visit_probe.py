"""004-E. Intervene on one visible position at a time, at recorded decision boundaries."""
from visit_base import np,eq,OPEN,SPAN
from visit_kernel import (D,G,KEY,SITE,KID_KEY,ALLOWED,WIDTH,restricted,probability,choose)


def history(key,act,used,start,end):
    """All nine antecedent counts, excluding the action about to be queried."""
    n,steps = key.shape
    h = np.zeros((n,steps+1,9,4),"i4")
    h[:,0] = start
    i,j = np.nonzero(used & (key<9))
    assert ((act[i,j]>=0)&(act[i,j]<4)).all()
    h[i,j+1,key[i,j],act[i,j]] = 1
    np.cumsum(h,axis=1,out=h)
    eq(h[:,-1],end)
    return h[:,:-1]


def field(z,who):
    pre = who+"_"
    return {k[len(pre):]:v for k,v in z.items() if k.startswith(pre)}


class Read:
    """An actual probability and action, or the read with only the projection changed."""
    def __init__(self,a,child=False):
        self.a = a
        self.child = child
        self.act = a["trace"][...,5].astype("i1")
        movable = a["raw_dir"]>=0
        used = movable & (WIDTH[a["mask"]]>=2) if child else movable
        self.h = history(a["key"],self.act,used,a["h0"],a["h"])
        i,j = np.nonzero(movable)
        k = a["key"][i,j]
        actual,p = self.ask(i,j,k)
        eq(actual,self.act[i,j])
        eq(p.astype("f4"),a["chance" if child else "p"][i,j])
        dest = D if child else G.D
        eq(dest[a["pos"][i,j],actual],a["trace"][i,j,0])

    def ask(self,i,j,key):
        a = self.a
        raw = a["raw_dir"][i,j]
        active = raw>=0
        action = self.act[i,j].copy()
        prob = np.zeros((len(i),4))
        ii,jj = i[active],j[active]
        k = key[active]
        h = self.h[ii,jj]
        u = a["u"][ii,jj]
        if self.child:
            action[active],prob[active] = restricted(a["mask"][ii,jj],raw[active],u,k,h)
        else:
            dist = np.full((len(k),4),.25)
            seen = k<9
            dist[seen] = probability(h[np.flatnonzero(seen),k[seen]])
            prob[active] = dist
            action[active] = choose(dist,u)
        return action,prob


def alternatives(here,act,child_mask=None):
    options = (act[:,None]+np.arange(1,4))%4
    rows = np.arange(len(act))
    if child_mask is None:
        dest = G.D[here[:,None],options]
        legal = SITE[dest]==SITE[here,None]
    else:
        dest = D[here[:,None],options]
        legal = ALLOWED[child_mask[:,None],options] & (KID_KEY[dest]<9)
    j = legal.argmax(1)
    return legal.any(1),options[rows,j].astype("i1"),dest[rows,j]


def compare(model,i,j,key,other):
    current,p = model.ask(i,j,key)
    alt,q = model.ask(i,j,other)
    eq(current,model.act[i,j])
    change = current!=alt
    assert (current[change]<4).all() and (alt[change]<4).all()
    tv = np.abs(p-q).sum(1)/2
    assert (tv[change]>0).all()
    r = np.arange(len(i))
    # A moved bin edge need not have changed both selected directions' own mass.
    x = current.clip(0,3)
    y = alt.clip(0,3)
    mass = np.stack((p[r,x],q[r,x],p[r,y],q[r,y]),axis=1)
    mass[model.a["raw_dir"][i,j]<0] = 0
    return current,alt,change,tv,mass


def events(z):
    elder,child = field(z,"live"),field(z,"child")
    c,a = Read(child,True),Read(elder)
    mutual = (child["key"]<9) & (elder["gaze"]<9)
    free = elder["free"] & (c.act<=10)
    base = mutual & free
    first = base & (elder["raw_dir"]>=0)
    first[:,OPEN-2:] = False
    i,j = np.nonzero(first)
    keep = SITE[elder["pos"][i,j+1]]>=0
    i,j = i[keep],j[keep]
    one,two = j+1,j+2
    initial = a.act[i,j]
    valid,alternative,dest = alternatives(elder["pos"][i,j],initial)
    assert valid.all()
    # t+1. Only the elder position in the child's view is replaced.
    ck = child["key"][i,one]
    received = ck<9
    alt_key = np.where(received,KEY[dest],9)
    eq(ck[received],KEY[elder["pos"][i[received],one[received]]])
    assert (ck[received]!=alt_key[received]).all()
    c0,c1,changed,tc,mc = compare(c,i,one,ck,alt_key)
    assert received[changed].all()
    new_pos = child["pos"][i,two].copy()
    new_pos[changed] = D[child["pos"][i[changed],one[changed]],c1[changed]]
    # t+2. Keep the original elder path and personal history to this decision.
    # A former partner in the other pane still has priority. Walking out is separate.
    can = (elder["sky"][i,two]<9) & (a.act[i,two]!=13)
    actual_key = elder["key"][i,two]
    gone = np.where(elder["old"][i,two]<9,elder["old"][i,two],9)
    eq(actual_key,np.where(can,KID_KEY[child["pos"][i,two]],gone))
    new_key = np.where(can,KID_KEY[new_pos],gone)
    a0,a1,shift,ta,ma = compare(a,i,two,actual_key,new_key)
    assert not (shift & ~changed).any()
    returned = changed & (elder["gaze"][i,two]<9) & (new_key<9) & can
    strict = returned & shift & (ta>0)
    mass_shift = (abs(ma[:,0]-ma[:,1])>1e-12) & (abs(ma[:,2]-ma[:,3])>1e-12)
    # Under a fixed outgoing movie the child's answer must coincide with its real one;
    # under a fixed reply the elder must replay its original answer. Masked readings
    # also retain the original partner when the visitor is not the source of the view.
    cut_to = c.ask(i,one,np.full_like(ck,9))[0]
    cut_back = a.ask(i,two,gone)[0]
    replay_child = c.ask(i,one,ck.copy())[0]
    replay_elder = a.ask(i,two,actual_key.copy())[0]
    eq(replay_child,c0)
    eq(replay_elder,a0)
    forward = dict(row=i,j=j,initial=initial,alternative=alternative,dest=dest,
                   received=received,child0=c0,child1=c1,child_alt_pos=new_pos,
                   changed=changed,returned=returned,elder0=a0,elder1=a1,strict=strict,
                   both_mass=strict & mass_shift,broad=shift,
                   elder_dist=returned & (ta>1e-12),tv_child=tc,tv_elder=ta,
                   mass_child=mc,mass_elder=ma,cut_to=cut_to,cut_back=cut_back,
                   replay_child=replay_child,replay_elder=replay_elder)
    # Reverse one-step test. The child initiates an ordinary legal alternative.
    other = base & (child["raw_dir"]>=0)
    other[:,OPEN-1:] = False
    i,j = np.nonzero(other)
    ok,alt,dst = alternatives(child["pos"][i,j],c.act[i,j],child["mask"][i,j])
    ok &= KID_KEY[child["pos"][i,j+1]]<9
    i,j,alt,dst = i[ok],j[ok],alt[ok],dst[ok]
    one = j+1
    receives = elder["gaze"][i,one]<9
    k = elder["key"][i,one]
    new = np.where(receives,KID_KEY[dst],k)
    a0,a1,shift,tv,mass = compare(a,i,one,k,new)
    assert receives[shift].all()
    reverse = dict(row=i,j=j,initial=c.act[i,j],alternative=alt,dest=dst,received=receives,
                   elder0=a0,elder1=a1,shift=shift,tv=tv,mass=mass)
    return forward,reverse
