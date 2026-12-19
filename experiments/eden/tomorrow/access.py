"""Exploratory sealed-card pickup after the unsuccessful home delivery."""
from choices import ROOT, OUT, GARDEN, MORN, CONF, W, COST, TEMP, CardDay, np, write_csv
from garden import grid
from report import load, number
import sys

DEST = ROOT/'results'/'access'


class Pickup(CardDay):
    def decide(self, draw):
        act, direction = super().decide(draw)
        t = self.tick-self.start
        if t >= W['delivery_slot']:
            board = grid(self.width)
            d = abs(board.X[self.y.pos]-board.X[self.dest])+abs(board.Y[self.y.pos]-board.Y[self.dest])
            first = self.alive & (act == -1) & ~self.asleep & (d <= 1) & (self.delivered>=0) & (self.found<0)
            self.found[first] = t
            yes = first & (self.utility-COST+TEMP*self.noise[:,0] > TEMP*self.noise[:,1])
            self.opened[yes] = self.delivered[yes]
            act[yes] = 18
        return act,direction


def run(seed):
    allrows = load(seed)
    output = []
    for arm in CONF['arms']:
        key = f'{arm}-{seed}.npz'
        p = Pickup.load(MORN/f'start-{key}')
        records = [r for r in allrows if r['arm']==arm]
        def values(k):
            return np.array([number(r[k]) for r in records])
        np.testing.assert_array_equal(p.ids,values('id'))
        with np.load(MORN/f'actions-{key}') as z:
            old=z['pre_move']
        g=grid(p.width)
        dist=abs(g.X[p.tree]-g.X[old,None])+abs(g.Y[p.tree]-g.Y[old,None])
        site=p.tree[p.y.r,dist.argmin(1)]
        delivered = values('delivered').astype(int)
        strength = values('strength')
        preferred = values('tile').astype(int)
        noise = np.stack([np.random.default_rng([817,seed,int(i)]).gumbel(size=2) for i in p.ids])
        traces = {}
        result = dict(id=p.ids, seed=np.repeat(seed,len(old)),arm=np.repeat(arm,len(old)),site=site,
                      home_before=old,delivered=delivered,preferred=preferred)
        for branch in ['home','tree','opposite','body']:
            q=p.select(p.y.r)
            q.start,q.reserve=q.tick,True
            q.dest=np.full_like(site,12) if branch=='home' else site
            q.parcel=np.where(delivered<0,-1,delivered^int(branch=='opposite'))
            q.noise=noise
            q.utility=strength*(q.parcel==preferred)*int(branch!='body')
            q.offer,q.second,q.viewed,q.found,q.opened=(np.full(len(old),-1) for _ in range(5))
            trace=q.run(W['stop_slot'])
            # Parent tracks passive view at home. Only opening the envelope counts here.
            traces[branch]=trace
            act=trace[:,:,5]
            assert np.array_equal((act==18).sum(1),q.opened>=0)
            assert ((q.opened<0)|(q.found>=0)).all()
            result[branch+'_time']=q.found
            result[branch+'_encounter']=(q.found>=0).astype(int)
            result[branch+'_open']=(q.opened>=0).astype(int)
            result[branch+'_food']=np.isin(act,[11,12,14,15]).sum(1)*10
            result[branch+'_sleep']=(act==13).sum(1)*10
            result[branch+'_alive']=q.alive.astype(int)
            assert np.all(q.alive)
        for branch in ('opposite','body'):
            np.testing.assert_array_equal(result['tree_time'],result[branch+'_time'])
            equal = result['tree_open']==result[branch+'_open']
            np.testing.assert_array_equal(traces['tree'][equal],traces[branch][equal])
        for k in ('open','food','sleep'):
            result['diff_'+k]=result['tree_'+k]-result['body_'+k]
        output.extend([{k:v[i] for k,v in result.items()} for i in p.y.r])
        np.savez_compressed(DEST/f'actions-{key}',ids=p.ids,noise=noise,**traces)
    write_csv(DEST/f'paths-{seed}.csv',output)
    print(seed,len(output),flush=True)
    return output


def summarize(groups):
    output=[]
    for label,records in groups.items():
        # Rows within a seed are ordered by childhood, so group by explicit identity.
        births={}
        for r in records:
            births.setdefault((r['seed'],r['id']),[]).append(r)
        assert all(len(x)==3 for x in births.values())
        keys=[k for k in records[0] if k.startswith('diff_') or k.endswith(('_open','_encounter','_alive'))]
        x=np.array([[[r[k] for k in keys] for r in rows] for rows in births.values()])
        y=x.mean(1)
        rng=np.random.default_rng(827)
        reps=np.stack([np.bincount(rng.integers(len(y),size=len(y)),minlength=len(y)) for _ in range(5000)])
        ci=np.percentile(reps@y/len(y),[2.5,97.5],axis=0)
        for k,total,mean,low,high in zip(keys,x.sum((0,1)),y.mean(0),*ci):
            output.append(dict(group=label,metric=k,n=len(records),total=total,mean=mean,lo=low,hi=high))
    write_csv(DEST/'summary.csv',output)


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    records=[r for s in CONF['discovery'] for r in run(s)]
    run(CONF['example'])
    summarize(dict(old=records,new=run(CONF['replication'])))
