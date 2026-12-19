"""Separate first sight at 08:00 from genuine entries and within-visit changes."""
from concurrent.futures import ProcessPoolExecutor

from echo import CFG, DAY, RAW, OUT, LOOK, np, w, mem
from moment import DEST, LENGTH, EMPTY, respond
from witness import AUDIT, evidence, rebuild, choose, retrieve
from outcomes import GROUPS, PEOPLE, interval, pack

TEST = mem.H*DAY


def main_views(token):
    with np.load(RAW/f'run-{token}') as z:
        trace = z['trace']
        pos = np.column_stack((z['start'],trace[:,:-1,0].astype(int)))
    with np.load(AUDIT/f'check-{token}') as z:
        r,t,j = z['r'],z['t'],z['j']
        new = (LOOK[pos[r,t-1]]!=j)
        awake = (trace[r,t-1,5]==13)
        origin = z['wild']&~z['wind']
        pulled = z['hit'][:,0]!=EMPTY
        exact = (z['target']==z['hit']).all(1)&origin
        assert (LOOK[pos[r,t]]==j).all()
    morning = (t%DAY==0)
    assert (morning|new|awake).all()
    return np.stack([[m.sum(),(origin&m).sum(),(pulled&m).sum(),(m&exact).sum()]
         for m in [np.ones_like(new),morning,~morning,new,awake,~new&~awake]])


def check(job):
    s,arm = job
    token = w.key(s,arm)
    old = main_views(token)
    with np.load(DEST/f'run-{token}') as file:
        z = dict(file)
    r,t,j = z['r'],z['t'],z['j']
    days = t//DAY
    onset = z['onset']
    images = z['images']
    all_r,d,all_j = np.indices(onset.shape)
    time = d*DAY+onset
    here = images[all_r,time]>>3==all_j
    both = here & (images[all_r,time-1]>>3==all_j)
    assert both.sum()==len(r) and both[r,days,j].all()
    assert (onset[r,days,j]==t%DAY).all()
    assert (z['before']==images[r,t-1]).all() and (z['now']==images[r,t]).all()
    assert not (z['before']&4).any()
    assert ((z['now']&4>0)==z['wild'][r,days,j]).all()
    assert np.all((images[images!=EMPTY]>>3)<4)
    # Recompute openings and tactile traces independently from action history.
    first,count,hand = evidence(z['note'],z['hand'])
    main = t>=TEST
    totals = np.stack([[m.sum(),(m&here).sum(),(m&both).sum()] for m in
        [z['wild'],z['wild']&(d<mem.H),z['wild']&(d>=mem.H),~z['wild']&(d>=mem.H)]])
    for name in ('r','t','j','film','past','win','before','now'):
        z[name] = z[name][main]
    r,t,j = z['r'],z['t'],z['j']
    d = t//DAY
    wire,film,past = z['wire'][r],z['film'],z['past']
    assert (past[:,0]>=128).all()
    fresh = rebuild(first,hand,r,t,CFG['capacity'])
    np.testing.assert_array_equal(fresh,film)
    lag,k = z['delay'][r],z['release'][r]
    wind = z['gust'][r,d-lag,j]
    has = count[r,d-lag,j,k]>0
    wild = z['wild'][r,d,j]
    assert (wild==(wind|has)).all()
    target = np.stack((16*lag+4*j+k,first[r,d-lag,j,k].astype(int)),axis=1)
    ut = (d-lag)*DAY+target[:,1]
    target = np.column_stack((target,hand[r,ut])).astype('u1')
    target[~has] = EMPTY
    true = z['now']
    later = true & np.uint8(251)
    fake = later ^ np.uint8(2)
    data = dict(r=r,t=t,j=j,seed=np.full(len(t),s),id=z['ids'][r],wind=wind,wild=wild,
                target=target,origin=wild&~wind,bed_edge=((true^z['before'])&2)>0)
    for key,image in [('actual',true),('defer',later),('foil',fake)]:
        winner = respond(z['before'],image,film,wire,past)
        if key=='actual':
            np.testing.assert_array_equal(winner,z['win'])
        data[key] = choose(film,winner)
    np.testing.assert_array_equal(data['actual'],z['picks'][r,t])
    score = np.abs(mem.associates(wire,past,mem.BITS[true,1:3])).max(1)
    data['calendar'] = retrieve(film,j,score)
    np.savez_compressed(AUDIT/f'moment-{token}',**data)
    return s,old,totals,data


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(check,[(s,a) for s in PEOPLE for a in w.CFG['arms']]))
    timing,opportunities,score,paired = [],[],[],[]
    for group,seeds in GROUPS.items():
        selected = [p for p in paths if p[0] in seeds]
        first = np.sum([p[1] for p in selected],axis=0)
        for name,(n,own,pulled,correct) in zip(
             ['all','08:00','later','enter','wake','already_here'],first):
            timing.append(dict(group=group,condition=name,views=n,origin=own,active=pulled,correct=correct))
        sums = np.sum([p[2] for p in selected],axis=0)
        for name,(n,near,continuous) in zip(['all','warm','test','no_bloom_test'],sums):
            opportunities.append(dict(group=group,condition=name,garden_days=n,here=near,continuous=continuous))
        x = pack([p[3] for p in selected])
        pos = x['origin']
        proper = {}
        for k in ['actual','defer','foil','calendar']:
            proper[k] = (x[k]==x['target']).all(1)&pos
        for name,mask in [('own',pos),('only_edge',pos&~x['bed_edge']),('also_bed',pos&x['bed_edge']),
                          ('wind',x['wind']),('no_bloom',~x['wild'])]:
            vals = dict(group=group,condition=name,views=mask.sum())
            for k,m in proper.items():
                vals[k+'_fired'] = ((x[k][:,0]!=EMPTY)&mask).sum()
                vals[k+'_correct'] = (m&mask).sum()
            score.append(vals)
        if group in ('main',str(CFG['new']),'all'):
            items = {'actual':(proper['actual'],pos)}
            for name in ('defer','foil','calendar'):
                items['gain_over_'+name]=(proper['actual'].astype(int)-proper[name],pos)
            paired.extend(dict(group=group,**row) for row in interval(x['seed']*100000+x['id'],items))
    for name,rows in [('morning',timing),('moments',opportunities),
                      ('timing',score),('timing_paired',paired)]:
        w.write_csv(OUT/f'{name}.csv',rows)
    for r in score:
        if r['group'] in ('all','main',str(CFG['new'])) and r['condition']=='own':
            print(r)


if __name__=='__main__':
    main()
