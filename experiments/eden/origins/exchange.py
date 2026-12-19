"""Exploratory dissociation: old knowledge and the particular six-day episode."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from world import OUT, RAW, GROUPS, CFG, key, np, write_csv, recall

VARIANTS=['own','same_rule','other_rule','other_hands','other_episode']


def pair(p):
    # Holding the rich side fixed prevents swapping an orchard with an
    # unvisited place. No choice depends on the holdout observations.
    same=np.full(len(p.ids),-1)
    flip=np.full(len(p.ids),-1)
    order=np.argsort(p.ids)
    for i in range(len(order)):
        row=order[i]
        others=np.roll(order,-(i+1))[:-1]
        candidates=others[p.first[others]==p.first[row]]
        design=(p.release[candidates]==p.release[row])&(p.delay[candidates]==p.delay[row])
        if design.any():
            same[row]=candidates[design][0]
        if (~design).any():
            flip[row]=candidates[~design][0]
    return same,flip


def one(job):
    s,a=job
    with np.load(RAW/f'end198-{key(s,a)}') as z:
        p=SimpleNamespace(**{k:z[k] for k in ('ids','link_score','link_count','recent','first','delay','release')})
    with np.load(RAW/f'part4-{key(s,a)}') as f:
        np.testing.assert_array_equal(f['ids'],p.ids)
        sight=f['sight']
        obs=f['visible']
        touch=f['first_touch']
    with np.load(OUT/'readout'/key(s,a)) as labels:
        late=np.flatnonzero(labels['day']>=199)
        answer={k:labels[k][late] for k in ('day','row','site','wind','done','target','y')}
    same,other=pair(p)
    valid=(same>=0)&(other>=0)
    assert (same[valid]!=np.flatnonzero(valid)).all()
    rows=[]
    for d in range(28):
        idx=(answer['day']==199+d)&valid[answer['row']]
        r,j=answer['row'][idx],answer['site'][idx]
        if len(r):
            own=p.recent[r,j]
            shared=p.recent[same[r],j]
            moved=own.copy()
            moved[:,:,:4]=shared[:,:,:4]
            y=answer['y'][idx]
            np.testing.assert_array_equal(y,obs[r,d,j,2])
            assert (sight[r,d,j]>=0).all()
            wind=answer['wind'][idx]
            for v,(mind,memory) in enumerate(zip([r,same[r],other[r],r,r],[own,own,own,moved,shared])):
                prob,change,pick=recall.read(p,mind,memory,1)
                claim=change>=CFG['threshold']
                pos=(y==1)&~wind
                correct=pos&claim&(pick==answer['target'][idx])
                rows.append([v,len(r),((prob-y)**2).sum(),pos.sum(),correct.sum(),wind.sum(),
                             (wind&~claim).sum()])
        rec=np.concatenate(((touch[:,d]>=0).astype('u1'),obs[:,d]),axis=2)
        p.recent[:,:,1:]=p.recent[:,:,:-1].copy()
        p.recent[:,:,0]=rec
    return len(valid),valid.sum(),np.asarray(rows).reshape(28,len(VARIANTS),7)[:,:,1:].sum(0)


if __name__=='__main__':
    out=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for g,seeds in GROUPS.items():
            if g=='12301':
                continue
            parts=list(pool.map(one,[(s,a) for s in seeds for a in CFG['arms']]))
            for name,z in zip(VARIANTS,sum(x[2] for x in parts)):
                n,err,pos,k,neg,m=z
                out.append(dict(group=g,variant=name,paths=sum(x[0] for x in parts),matched=sum(x[1] for x in parts),
                            seen=int(n),brier=err/n,positive=int(pos),hit=int(k),negative=int(neg),
                            correct_neg=int(m),balanced=(k/pos+m/neg)/2))
    write_csv(OUT/'exchange.csv',out)
