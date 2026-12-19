"""Audit the fixed-handle gesture against K1 and validate saved engagement episodes."""
from bench import initial,RAW,OUT,SEEDS,CFG,T,LOC,G,DAY,NAT,Garden,np
from hands import DIR,METRICS
from native import Handle,DIR as ONE


def original():
    # Make the crank and floor histories identical. K1 should take a loose
    # object a step away on exactly the draws that turn the fixed handle.
    p=initial(12908,'stable')
    n=len(p.ids)
    p.expand(45)
    p.y.pos[:]=G.index[9,9]
    p.y.obj[:]=[0,1]
    for block in range(4):
        q=p.select(p.y.r)
        q.y.obj[:,0]=G.index[9,10]
        h=p.select(p.y.r)
        h.__class__=Handle
        h.finger=np.repeat(p.y.memory[:,0,4,None,:],2,axis=1)
        h.progress=np.zeros((n,2),int)
        h.stage=np.zeros((n,1),int)
        h.station=np.full_like(h.stage,-1)
        h.signal=np.zeros_like(h.stage,bool)
        h.offer=np.zeros_like(h.stage,float)
        h.working=np.ones(n,bool)
        u=np.random.default_rng(100+block).random((n,3))
        mask=np.ones(n,bool)
        a=q.play(mask,u)
        b=h.play(mask,u)
        # The kernel logs the completed pickup (9), not gesture index 4.
        np.testing.assert_array_equal(h.stage[:,0]>0,a==9)
        np.testing.assert_array_equal(b,np.where(a==9,10,a))
        np.testing.assert_array_equal(q.y.pos,h.y.pos)
        np.testing.assert_allclose(q.routine,h.routine)
        np.testing.assert_allclose(h.offer,.2)
        assert (a==9).any()


def check(seed,arm):
    key=f'{arm}-{seed}.npz'
    with np.load(RAW/key) as f,np.load(DIR/key) as d,np.load(ONE/key) as native:
        np.testing.assert_array_equal(f['ids'],native['ids'])
        np.testing.assert_array_equal(f['ids'],d['ids'])
        hand=f['hand']
        z=f['trace']
        assert (z[:,:,:,15]==1).all()
        for b,k in enumerate(['standard','small','flex']):
            i,t=np.where(hand[b]>=0)
            prev=np.column_stack((f['start'],z[b,:,:-1,0])).astype(int)
            station=hand[b,i,t]
            np.testing.assert_array_equal(station,LOC[prev[i,t]])
            np.testing.assert_array_equal(z[b,i,t,0],prev[i,t])
            rec=d[k]
            assert len(rec)==len(i)
            assert (rec[...,3]>=0).sum()==(rec[...,1]==3).sum()
            for j in range(2):
                assert ((rec[:,:,2*j:2*j+2,3]==-1)|(rec[:,:,2*j:2*j+2,3]==j)).all()
            if b==2:
                np.testing.assert_array_equal(rec[:,0,0,0],f['chosen'][i,t])
            # Check individual counts in all variants, including both tables.
            for s in (0,1):
                for side in (0,1):
                    active=(station[:,None,None]==s)&(rec[:,:,:,0]==side)
                    running=np.cumsum(active,axis=0)
                    origin=np.zeros((len(prev),*active.shape[1:]),int)
                    starts=np.searchsorted(i,np.arange(len(prev)))
                    ok=starts>0
                    origin[ok]=running[starts[ok]-1]
                    actual=running-origin[i]
                    np.testing.assert_array_equal(rec[:,:,:,1][active],1+(actual[active]-1)%3)
        scores=d['scores']
        # Complementary motor outcomes reverse the network's first-completion contrast.
        assert (scores[:,1,:,METRICS.index('lead')].sum(1)==0).all()
        assert (scores[:,:4,:,0]==scores[:,0,0,0,None,None]).all()
        assert (scores[:,0,0,0]==10*(hand[0]>=0).sum(1)).all()
    return len(prev)


if __name__=='__main__':
    original()
    print('K1 parity checks: 1024')
    print('archived paths including 609:',sum(check(s,a) for s in SEEDS for a in CFG['arms']))
    p=Garden.load(NAT/'end86-stable-12301.npz')
    assert p.width==45 and p.tick==86*DAY
    print('resume',p.ids,p.run(DAY)[:,-1,6],p.tick)
