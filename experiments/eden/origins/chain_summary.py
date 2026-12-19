"""Score blind replays against interventions only after predictions were saved."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv
from chain import FOLDER,TEST
from world import CFG, DAY, GROUPS, OUT, np, key, write_csv

LIMIT=CFG['threshold']
LABELS=['original','chain','no_weather','visible_change','last_bed','last_plant','chain_no_cut']
ITEM=np.arange(24)


def truth(folder):
    with (folder/'bed_events.csv').open(encoding='utf-8-sig',newline='') as src:
        return {(int(r['seed']),r['arm'],int(r['id']),int(r['day']),int(r['patch'])):r for r in csv.DictReader(src)}


def records(seeds,table):
    data=[]
    base=0
    for s in seeds:
        for a in CFG['arms']:
            with np.load(FOLDER/key(s,a)) as f:
                ix=f['idx']
                ids=f['ids']
                pred=f['records']
            necessary=np.zeros(pred.shape[:2],bool)
            prior=[]
            for i,(r,d,site,t) in enumerate(ix):
                k=(s,a,int(ids[r]),d+115,site)
                lab=table.pop(k)
                assert int(lab['slot'])==t%DAY
                necessary[i,list(map(int,lab['necessary'].split()))]=True
                prior.append([int(lab[x]) for x in ('pick','claim','flower','sow')])
            prior=np.asarray(prior).reshape(-1,4)
            source=np.column_stack([np.full(len(ix),s),np.full(len(ix),CFG['arms'].index(a)),ids[ix[:,0]],
                                     ix[:,1]+115,ix[:,2],ix[:,3],ix[:,0]+base])
            data.append((source,necessary,prior,pred))
        base+=len(ids)
    return tuple(np.concatenate(items) for items in zip(*data)),base


def select(drop,active,start,cut):
    delta=np.where(active,drop,-np.inf)
    best=delta.max(axis=1,keepdims=True)
    pick=np.where((delta==best)&(delta>=cut),start,0)
    return np.where(pick.max(1)>0,pick.argmax(1),-1)


def ratio(x,y):
    return x/y if y else ''


def analyze(group,batch,events,summary,paired,items):
    (source,truth_mat,older,pred),n=batch
    day=source[:,3]
    active=pred[:,:,0]>0
    changed=pred[:,:,2]>0
    # The observation is at the start of this slot. The last prior gesture
    # finishes one tick after its start. Require 48 full elapsed hours.
    exact=active&((source[:,5,None]-pred[:,:,1])>=2*DAY)
    assert not (truth_mat&~active).any()
    delta=pred[:,:,3]-pred[:,:,4]
    dry=pred[:,:,5]-pred[:,:,6]
    old,confidence,flower,sow=older.T
    latest=pred[:,:,2].argmax(1)
    picks=np.column_stack((np.where(confidence,old,-1),select(delta,active,pred[:,:,0],LIMIT),
        select(dry,active,pred[:,:,0],LIMIT),np.where(changed.any(1),latest,-1),flower,sow,
        select(delta,active,pred[:,:,0],1e-12)))
    for i,(s,a,who,d,site,t,b) in enumerate(source):
        chosen=picks[i,1]
        row=dict(seed=s,arm=CFG['arms'][a],id=who,day=d,patch=site,slot=t%DAY,
                 necessary=' '.join(map(str,ITEM[truth_mat[i]])),**dict(zip(LABELS,picks[i])))
        row.update(strict=' '.join(map(str,ITEM[truth_mat[i]&exact[i]])),
                   selected_ok=int(chosen>=0 and truth_mat[i,chosen]),
                   strict_ok=int(chosen>=0 and truth_mat[i,chosen] and exact[i,chosen]),
                   drop=delta[i,chosen] if chosen>=0 else '')
        events.append(row)
    cl=source[:,6]
    if n>1:
        sample=np.random.default_rng(CFG['seed']).multinomial(n,np.full(n,1/n),size=CFG['resamples']).astype(float)
    for part in range(1,5):
        use=(day-115)//28==part-1
        neg=use&~truth_mat.any(1)
        for metric,qual in [('all',truth_mat),('two_dates',truth_mat&(ITEM[None,:]>=4)),
                            ('48h',truth_mat&exact)]:
            ok=use&qual.any(1)
            hit=ok[:,None]&(picks>=0)&qual[np.arange(len(day))[:,None],picks]
            for l,label in enumerate(LABELS):
                correct=hit[:,l].sum()
                summary.append(dict(group=group,part=part,metric=metric,method=label,seen=use.sum(),
                    eligible=ok.sum(),hits=correct,rate=ratio(correct,ok.sum()),none=neg.sum(),
                    false=(neg&(picks[:,l]>=0)).sum(),claims_on_pos=(ok&(picks[:,l]>=0)).sum()))
            if part==4 and metric in ('all','48h') and n>1 and ok.any():
                totals=sample@np.bincount(cl[ok],minlength=n)
                hit_by_id=np.column_stack([np.bincount(cl[row],minlength=n) for row in hit.T])
                draws=sample@hit_by_id
                use_sample=totals>0
                draws=draws[use_sample]/totals[use_sample,None]
                for l,label in enumerate(LABELS):
                    if l==1:
                        continue
                    low,high=np.percentile(draws[:,1]-draws[:,l],[2.5,97.5])
                    paired.append(dict(group=group,metric=metric,against=label,
                                difference=(hit[:,1].sum()-hit[:,l].sum())/ok.sum(),low=low,high=high))
        for kind in range(4):
            for domain,filter_ in [('all',active),('48h',exact),('changed',changed),('unchanged',active&~changed)]:
                valid=use[:,None]&(ITEM[None,:]%4==kind)&filter_
                pos=valid&truth_mat
                neg=valid&~truth_mat
                for name,claim in [('chain',delta>=LIMIT),('no_weather',dry>=LIMIT),('immediate',changed)]:
                    items.append(dict(group=group,part=part,kind=kind,domain=domain,method=name,
                        positive=pos.sum(),tp=(claim&pos).sum(),negative=neg.sum(),fp=(claim&neg).sum(),
                        sensitivity=ratio((pos&claim).sum(),pos.sum()),specificity=ratio((neg&~claim).sum(),neg.sum())))


if __name__=='__main__':
    lab=truth(OUT)
    hold=truth(OUT/'holdout')
    detail=[];summary=[];paired=[];items=[]
    for group,seeds in {**GROUPS,str(TEST):[TEST]}.items():
        analyze(group,records(seeds,hold if group==str(TEST) else lab),detail,summary,paired,items)
    assert not lab and not hold
    for name,rows in [('chain',summary),('chain_cases',detail),('chain_pairs',paired),('chain_items',items)]:
        write_csv(OUT/(name+'.csv'),rows)
