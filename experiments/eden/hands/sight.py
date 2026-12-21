"""004-A. Project one-way physical events. Never pass a teacher action label to recall."""
from meeting import Y, OUT, MAIN, T0, T1, T2, T3, np, read, ASSIGN, token, digest
from daylife import X as XX, Y as YY

W = Y["window"]
UNSEEN = -9
FRAME = np.dtype([("tick","<i4"),("site","i1"),("wheel_x","i1"),
                  ("contact","i1"),("travel_left","i1"),("travel_right","i1"),
                  ("before","i1"),("after","i1")])


def roster(seed):
    rows = sorted((r for r in read(ASSIGN) if int(r["seed"])==seed),key=lambda r:int(r["id"]))
    assert [int(r["id"]) for r in rows]==list(range(Y["n"]))
    return rows


def column(rows,key):
    return np.array([int(r[key]) for r in rows])


def environment(rows):
    """An external rendering pass, grouped by natural-history archive."""
    n = len(rows)
    view = {k:np.zeros((n,W),"i1") for k in ("contact","travel_left","travel_right","before","after")}
    index = {r["file"]:r for r in read(OUT/"elders.csv")}
    archives = {}
    for i,r in enumerate(rows):
        name = token(int(r["elder_seed"]),r["elder_arm"])
        archives.setdefault(name,[]).append(i)
    for name,ix in archives.items():
        path = MAIN/"trial"/name
        assert digest(path)==index[name]["trial"]
        with np.load(path,allow_pickle=False) as f:
            lookup = {int(x):j for j,x in enumerate(f["ids"])}
            src = [lookup[int(rows[i]["elder_id"])] for i in ix]
            np.testing.assert_array_equal(f["rule"][src],column(rows,"rule")[ix])
            fruit = f["kind"][src,None]
            np.testing.assert_array_equal(fruit[:,0],column(rows,"kind")[ix])
            t = T1-int(f["begin"])
            assert int(f["begin"])==T0
            # Use before/after tray state, not a success flag. No cuts or rescheduling.
            tray = f["loaded"][src,t:t+W+1]
            op = f["op"][src,t:t+W]
            wheel = column(rows,"wheel_x")[ix,None]
            contact = np.where(op<0,0,np.where(op==0,wheel,-wheel))
            view["contact"][ix] = contact
            # A pulse and return at one control. The signs describe angular vs linear travel.
            for side,k in ((-1,"travel_left"),(1,"travel_right")):
                view[k][ix] = np.where(contact==side,np.where(wheel==side,1,-1),0)
            view["before"][ix] = np.where(tray[:,:-1],fruit,-1)
            view["after"][ix] = np.where(tray[:,1:],fruit,-1)
    return view


def observe(view,pos,sleep,site,wheel,condition):
    """Each column is emitted after that interval, from the child's initial line of sight."""
    assert condition in Y["groups"]
    n = len(pos)
    pages = np.full((n,Y["sight_capacity"]),UNSEEN,dtype=FRAME)
    section = pages[:,:W]
    window = (abs(YY[pos]-2)<=1) & ~sleep[:,:W]
    front = window & (abs(XX[pos]-2)<=1)
    visible = window & (condition!="solo")
    show = {"contact":visible & (condition=="full"),
            "travel_left":front & (condition in ("motion","full")),
            "travel_right":front & (condition in ("motion","full")),
            "before":visible, "after":visible}
    for k,mask in show.items():
        section[k] = np.where(mask,view[k],UNSEEN)
    section["tick"] = np.where(visible,np.arange(W)+T1,UNSEEN)
    detail = visible & (condition in ("motion","full"))
    section["wheel_x"] = np.where(detail,wheel[:,None],UNSEEN)
    section["site"] = np.where(visible,site[:,None],UNSEEN)
    return pages


def points(pages):
    """Local contact evidence. Occlusion is not a report of no motion."""
    hand = pages["contact"]
    left,right = pages["travel_left"],pages["travel_right"]
    moved_l,moved_r = abs(left)==1, abs(right)==1
    travel = moved_r.astype("i1")-moved_l.astype("i1")
    has_hand = abs(hand)==1
    conflict = (has_hand & (travel!=0) & (hand!=travel)) | (moved_r & moved_l)
    point = np.where(has_hand,hand,travel)
    return np.where(conflict,0,point)


def recall(pages):
    """Estimate outcomes at pairs of identifiable parts. No reward for matching a hand."""
    point = points(pages)
    wheel = pages["wheel_x"]
    part = np.where((point!=0)&(abs(wheel)==1),(point!=wheel).astype("i1"),-1)
    contiguous = np.diff(pages["tick"],axis=1)==1
    valid = contiguous & (part[:,:-1]>=0) & (part[:,1:]>=0)
    valid &= (pages["before"][:,1:]==-1) & (pages["after"][:,1:]!=UNSEEN)
    counts = np.zeros((len(pages),2,2),"i4")
    hits = np.zeros((*counts.shape,2),"i4")
    i,j = np.nonzero(valid)
    a,b = part[i,j],part[i,j+1]
    np.add.at(counts,(i,a,b),1)
    fruit = pages["after"][i,j+1]
    k = fruit>=0
    np.add.at(hits,(i[k],a[k],b[k],fruit[k]),1)
    return hits/counts.clip(min=1)[...,None],counts


def coverage(view,pos,sleep):
    """Shared eligibility in the unmasked trajectory. Never fed to a choice."""
    inside = abs(YY[pos]-2)<=1
    awake = inside & ~sleep[:,:W]
    front = awake & (abs(XX[pos]-2)<=1)
    arrival = (view["before"]==-1)&(view["after"]>=0)
    hand = (view["contact"]!=0) & awake
    complete = arrival & hand & np.column_stack((np.zeros(len(pos),bool),hand[:,:-1]))
    clear = complete & front & np.column_stack((np.zeros(len(pos),bool),front[:,:-1]))
    later_sleep = np.maximum.accumulate(sleep[:,::-1],axis=1)[:,::-1][:,1:W+1]
    departed = (~inside & np.maximum.accumulate(complete,axis=1)).any(1)
    return dict(opportunity=(clear&later_sleep).any(1),left=departed,
                solo=np.zeros(len(pos),bool),fruit=(arrival&awake&later_sleep).any(1),
                motion=(clear&later_sleep).any(1),full=(complete&later_sleep).any(1),
                clear_count=clear.sum(1),complete_count=complete.sum(1),
                saw_arrival=(arrival&awake).any(1),saw_contact=hand.any(1),
                demonstration=arrival.any(1),observed_ticks=awake.sum(1),
                slept=sleep.any(1))
