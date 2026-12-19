"""Outcomes and paired cluster intervals. Each resample preserves three childhoods."""
from echo import OUT, CFG, SEEDS, DAY, np, w, RAW, mem
from witness import AUDIT, NONE, SIZES, retrieve

PEOPLE = [s for s in SEEDS if s!=w.CFG['example']]
GROUPS = {'main':w.CFG['main'],**{str(s):[s] for s in PEOPLE if s not in w.CFG['main']},
          'all':PEOPLE}
MODELS = ['hit','no_wild','no_bed','calendar','invert','latest','same','rotate',
          'details','other','lottery','low','high']+['slots'+str(k) for k in SIZES]


def pack(items):
    return {name:np.concatenate([z[name] for z in items]) for name in items[0]}


def load(seed,arm):
    token=w.key(seed,arm)
    with np.load(AUDIT/f'check-{token}') as z:
        d = dict(z)
    with np.load(RAW/f'views-{token}') as z:
        ok = z['t']>=DAY*mem.H
        assert np.array_equal(z['t'][ok],d['t'])
        sight = mem.BITS[z['seen'][ok],5:7].copy()
        sight[:,1] = 1-sight[:,1]
        score = mem.associates(z['wire'][ok],z['past'][ok],sight)
        d['invert'] = retrieve(z['film'][ok],d['j'],score.max(1))
    length = len(d['t'])
    d['seed'] = np.full(length,seed)
    d['arm'] = np.full(length,w.CFG['arms'].index(arm))
    return d


def interval(clusters, items):
    """items map names to per-sighting numerator and denominator arrays."""
    labels, inv = np.unique(clusters,return_inverse=True)
    n = len(labels)
    def total(signal):
        return np.bincount(inv,weights=signal.astype(float),minlength=n)
    table = np.column_stack([total(item) for pair in items.values() for item in pair])
    rng = np.random.default_rng(CFG['random'])
    boot = np.empty((CFG['resamples'],table.shape[1]))
    for b in range(0,len(boot),192):
        z = boot[b:b+192]
        z[:] = rng.multinomial(n,np.full(n,1/n),len(z)) @ table
    for i,metric in enumerate(items):
        x,y = table[:,2*i:2*i+2].sum(0)
        est,den = boot[:,2*i:2*i+2].T
        mask=den>0
        if y:
            low, high = np.percentile(est[mask]/den[mask],[2.5,97.5])
            yield dict(metric=metric,clusters=n,numerator=x,denominator=int(y),
                       estimate=x/y,low=low,high=high)


def summarize(label,d,counts,scores,paired):
    wild = d['wild']
    cue = d['bed'].astype(bool)
    wind = d['wind']
    have = d['n']>0
    pos = wild&~wind
    yes = d['hit'][:,0]!=NONE
    true = (d['hit']==d['target']).all(1)&have
    def match(k):
        return (d[k]==d['target']).all(1)&have
    groups = {'all':np.ones(len(yes),bool), 'own':pos, 'once':pos&(d['n']==1),
        'repeat':pos&(d['n']>1), 'earlier':pos&d['newer'], 'both_retained':pos&d['both'],
        'no_later':pos&~d['newer'], 'alone':pos&~cue, 'two':pos&cue,
        'wind':wind,'wind_only':wind&~have, 'both_sources':wind&have,
        'absent':~wild,'neither':~wild&~cue,
        'first_half':pos&(d['t']<31*DAY),'last_half':pos&(d['t']>=31*DAY)}
    groups.update({a:pos&(d['arm']==i) for i,a in enumerate(w.CFG['arms'])})
    groups.update({f'lag{a}':pos&(d['lag']==a) for a in (3,4)})
    for group, mask in groups.items():
        counts.append(dict(group=label,condition=group,views=mask.sum(),wild=(mask&wild).sum(),
            origin_exists=(mask&have).sum(),present=(mask&d['present']).sum(),
            fired=(mask&yes).sum(),same_day_action=(mask&have&(d['hit'][:,0]==d['target'][:,0])).sum(),
            exact=(mask&true).sum(),other=(mask&yes&~true).sum(),quiet=(mask&~yes).sum(),
            latest=(mask&match('latest')).sum(),same_kind=(mask&match('same')).sum(),
            no_wild=(mask&match('no_wild')).sum(),calendar=(mask&match('calendar')).sum()))
    for k in MODELS:
        valid = d['paired'] if k=='other' else np.ones_like(pos)
        ok = valid&pos
        fired = d[k][:,0]!=NONE
        exact = match(k)
        entries = int(k[5:]) if k.startswith('slots') else CFG['capacity']
        scores.append(dict(group=label,mode=k,eligible=ok.sum(),
            bytes=70+3*entries if (k.startswith('slots') or k=='hit') else '',
            present=(ok&fired).sum(),gist=(ok&(d[k][:,0]==d['target'][:,0])).sum(),
            correct=(ok&exact).sum(),rate=(ok&exact).sum()/ok.sum(),
            outside=(valid&~pos).sum(),outside_fired=(valid&~pos&fired).sum(),
            wind=(valid&wind).sum(),wind_fired=(valid&wind&fired).sum(),
            wind_origin=(valid&wind&exact).sum(),
            absent=(valid&~wild).sum(),absent_fired=(valid&~wild&fired).sum(),
            newer=(ok&d['newer']).sum(),newer_hit=(ok&d['newer']&exact).sum()))
    if label in ('main','all',str(CFG['new'])):
        items = {'exact':(true&pos,pos),'wind_activation':(yes&wind,wind),
                 'no_flower_activation':(yes&~wild,~wild)}
        for k in ('same','rotate','other','no_wild','calendar','lottery','slots8','slots12','slots96'):
            den = pos&d['paired'] if k=='other' else pos
            items['gain_over_'+k] = ((true.astype(int)-match(k))*den,den)
        for row in interval(d['seed']*100000+d['id'],items):
            paired.append(dict(group=label,**row))


def main():
    data, summary, scores, paired, warmup = {},[],[],[],[]
    for s in PEOPLE:
        arms = [load(s,a) for a in w.CFG['arms']]
        for a,d in zip(w.CFG['arms'],arms):
            n,active,known,wild = d.pop('warm')
            warmup.append(dict(seed=s,arm=a,views=n,fired=active,with_touch=known,wild=wild))
        data[s] = pack(arms)
    for name,seeds in GROUPS.items():
        summarize(name,pack([data[s] for s in seeds]),summary,scores,paired)
    for name,rows in [('views',summary),('controls',scores),('paired',paired),('warmup',warmup)]:
        w.write_csv(OUT/f'{name}.csv',rows)
    for r in summary:
        if r['group'] in ('main','all',str(CFG['new'])) and r['condition']=='own':
            print(r)


if __name__=='__main__':
    main()
