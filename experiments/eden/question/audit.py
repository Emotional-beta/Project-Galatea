"""Independent checks on the archive, with counterfactual agreement per actor."""
from flower import (CFG,SEEDS,GROUPS,RAW,NAT,OUT,G,W,MODES,np,distance,write_csv)
from summary import measures,MEASURES


def audit(s,a,adjusted):
    key=f'{a}-{s}.npz'
    root=OUT/'attribution' if adjusted else RAW
    with np.load(root/key) as z,np.load(NAT/f'life-{key}') as f:
        d={k:z[k] for k in z.files}
        normal=f['trace']
        np.testing.assert_array_equal(f['ids'],d['ids'])
        asleep=f['sleep']
        duration=f['sleep_ticks']
    ok=d['eligible'].astype(bool)
    assert (duration[ok]>=18).all()
    assert ((d['wake']-asleep)[ok]==duration[ok]).all()
    assert (normal[d['wake']>=0,d['wake'][d['wake']>=0],5]!=13).all()
    for k,(i,t) in enumerate(d['keys']):
        end=d['wake'][i]+W
        pre=normal[i,t-1]
        assert (pre[1:3]>=0).all() and normal[i,t,5]<=10
        assert d['t0'][i]<t<end
        pos=normal[i,d['t0'][i]:t,0].astype(int)
        dist=distance(pos,d['site'][i])
        assert dist[-1]>=3 and (dist[np.argmax(dist>=3):]>0).all()
        path=d['trace'][k,:end-t]
        assert path[0,0]==pre[0] and path[0,5]==10 and (path[:,15]==1).all()
        stop=d['interrupt'][k]
        done=d['touch'][k]
        for j,(cell,act) in enumerate(path[1:,[0,5]].astype(int),1):
            if t+j==stop:
                assert act>10
                break
            if t+j==done:
                assert act==10 and cell==d['site'][i]
                break
            prev=int(path[j-1,0])
            assert 0<=act<4 and G.D[prev,act]==cell
            assert distance(prev,d['site'][i])==distance(cell,d['site'][i])+1
    result=measures(d)
    events=result[:,0,:,MEASURES.index('test')]
    m=4 if adjusted else 0
    hit=events[:,m]&ok
    paired=hit&events[:,1]
    identical=paired&(d['take'][:,0,m]==d['take'][:,0,1])&(d['command'][:,0,m]==d['command'][:,0,1])
    # The evaluated test is always a single previously offered lever.
    for i in np.flatnonzero(hit):
        assert d['command'][i,0,m]==d['env'][i,2]
        assert d['output'][i,0,m]==int(d['env'][i,2]==d['env'][i,0])
        assert d['prediction2'][i,0,m]==2*(1-d['output'][i,0,m])
    return dict(seed=s,arm=a,adjusted=int(adjusted),eligible=int(ok.sum()),walks=len(d['keys']),
                single=int(hit.sum()),same=int(identical.sum()),only_open=int((hit&~paired).sum()),
                only_solved=int((ok&events[:,1]&~hit).sum()))


if __name__=='__main__':
    rows=[audit(s,a,b) for s in SEEDS for a in CFG['arms'] for b in (False,True)]
    write_csv(OUT/'audit.csv',rows)
    for g,seeds in GROUPS.items():
        for b in (0,1):
            subset=[r for r in rows if r['seed'] in seeds and r['adjusted']==b]
            print(g,b,{k:sum(r[k] for r in subset) for k in list(rows[0])[3:]})
