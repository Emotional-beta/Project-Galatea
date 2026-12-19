"""Check archived trials against observed first choices, path geometry and weather timing."""
from trail import CFG, G, SEEDS, OUT, RAW, np


def audit(seed,arm,history):
    filename=f'{history}-{arm}-{seed}.npz'
    with np.load(RAW/filename) as f, np.load(OUT/'choices'/filename) as c:
        z=f['trace']
        n=len(f['ids'])
        assert z.shape==(n,2,7,CFG['window'],16)
        assert (z[...,15]==1).all() and (z[...,6]>0).all()
        start=f['began']
        dest=f['arrived']
        back=f['home']
        a,b,d=np.indices(start.shape)
        assert (start>=8).all() and c['offered'].all()
        pos=z[...,0].astype(int)
        assert (pos[a,b,d,start-1]==f['start'][:,None,None]).all()
        first=pos[a,b,d,start]
        axis=np.where(G.X[first]!=G.X[f['start']][:,None,None],0,1)
        assert ((d==0)|(axis==(d-1)//3)).all()
        # The unseen wing's outer three squares have not been entered during the preview.
        s=np.sign(G.X[f['start']])[:,None,None,None]
        x,y=s*G.X[pos],s*G.Y[pos]
        preview=np.arange(z.shape[3])<start[...,None]
        beyond=np.where(b[...,None]==0,x,y)
        other=np.where(b[...,None]==0,y,x)
        assert ((beyond*preview).max(-1)==13).all()
        assert ((other*preview).max(-1)<=10).all()
        for t in range(12):
            prev=pos[a,b,d,start+t-1]
            act=z[a,b,d,start+t,5].astype(int)
            step=pos[a,b,d,start+t]
            moving=(back>=0)|((dest>=0)&(t<4))
            assert (act[moving]<4).all()
            np.testing.assert_array_equal(step[moving],G.D[prev[moving],act[moving]])
        last=pos[a,b,d,back]
        for j in (0,1):
            reached=(back>=0)&(d>0)&((d-1)%3==j)
            assert ((last==f['sites'][:,None,None,j])|~reached).all()
        due=(d>0)&(dest>=0)&f['storm'][:,None,None]
        protected=(pos[a,b,d,dest+8][...,None]==f['sites'][:,None,None,:2]).any(-1)
        np.testing.assert_array_equal(f['hit'],np.where(due&~protected,dest+8,-1))
        np.testing.assert_array_equal(f['ids'],c['index'][::4,1])
        model='guided' if history=='training' else 'learned'
        for gate in ('open','closed','surprise','irrelevant','erase'):
            route=c[model+'_'+gate].astype(int)
            expected=c['index'][:,3] if gate in ('open','irrelevant','erase') else 2
            assert ((route==0)|((route-1)%3==expected)).all()
        return n


if __name__=='__main__':
    for h in ('incidental','training'):
        n=sum(audit(s,a,h) for s in SEEDS for a in CFG['arms'])
        print(h,n,'histories including 609;',n*14,'itineraries')
