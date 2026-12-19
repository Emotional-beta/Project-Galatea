"""Post-hoc source discrimination when more than one past act is necessary."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from chain_summary import (truth,records,TEST,OUT,GROUPS,np,CFG,write_csv,ITEM,LIMIT,select)


def bounds(group,n,ix,mask,outcomes):
    if n==1 or not mask.any():
        return ['','']
    r=np.random.default_rng(CFG['seed'])
    sample=r.multinomial(n,np.full(n,1/n),size=CFG['resamples']).astype(float)
    num,den=(np.bincount(ix[mask],weights=x[mask],minlength=n) for x in (outcomes,np.ones(len(ix))))
    values=sample@np.column_stack([num,den])
    present=values[:,1]>0
    return np.percentile(values[present,0]/values[present,1],[2.5,97.5])


def analyze(group,seeds,lab):
    (src,necessary,prior,data),n=records(seeds,lab)
    row=np.arange(len(src))
    active=data[:,:,0]>0
    old=active&((src[:,5,None]-data[:,:,1])>=2*144)
    changed=data[:,:,2]>0
    gap=data[:,:,3]-data[:,:,4]
    claim=(gap>=LIMIT)&active
    chosen=select(gap,active,data[:,:,0],LIMIT)
    target=old&necessary
    top=(chosen>=0)&target[row,chosen]
    any_old=(claim&target).any(1)
    wrong_old=(claim&old&~necessary).any(1)
    final=(src[:,3]>=199)
    ix=src[:,6]
    ok=final&target.any(1)
    overlap=ok&(chosen>=0)&~old[row,chosen]&necessary[row,chosen]
    window=old&claim
    lo,hi=bounds(group,n,ix,ok,any_old)
    totals=dict(group=group,eligible=ok.sum(),primary=(top&ok).sum(),any_hit=(ok&any_old).sum(),
                any_low=lo,any_high=hi,also_later=(any_old&overlap).sum(),also_wrong=(ok&any_old&wrong_old).sum(),
                clean_hit=(ok&any_old&~wrong_old).sum(),total_claims=window[final].sum(),
                right_claims=(window&necessary)[final].sum(),actual=target[final].sum(),
                no_old=(final&~ok).sum(),wrong_on_none=(final&~ok&wrong_old).sum())
    # Compare pairs from the same flower and of the same action type, both
    # visible changes. One was necessary under removal, the other redundant.
    pairs=[]
    for age,mask in [('all',active),('48h',old)]:
        for kind in [0,1]:
            valid=mask&changed&(ITEM[None,:]%4==kind)
            r,h,b=np.where((valid&necessary)[:,:,None]&(valid&~necessary)[:,None,:])
            for part in range(1,5):
                keep=(src[r,3]-115)//28==part-1
                a,j,k=r[keep],h[keep],b[keep]
                if len(a)==0:
                    continue
                margin=gap[a,j]-gap[a,k]
                rank=np.where(abs(margin)<=1e-12,.5,(margin>0).astype(float))
                recent=(data[a,j,1]>data[a,k,1]).astype(float)
                low,high=bounds(group,n,ix[a],np.ones(len(a),bool),rank-recent)
                pairs.append(dict(group=group,kind=kind,part=part,age=age,pairs=len(a),
                    flowers=len(np.unique(a)),births=len(np.unique(ix[a])),
                    better=(rank==1).sum(),tied=(rank==.5).sum(),worse=(rank==0).sum(),
                    model=rank.mean(),recent=recent.mean(),gain=rank.mean()-recent.mean(),
                    low=low,high=high,
                    older_needed=(recent==0).sum(),older_wins=((recent==0)&(rank==1)).sum()))
    return totals,pairs


if __name__=='__main__':
    lab=truth(OUT)
    totals=[];pairs=[]
    for g,seeds in {**GROUPS,str(TEST):[TEST]}.items():
        a,b=analyze(g,seeds,lab if g!=str(TEST) else truth(OUT/'holdout'))
        totals.append(a)
        pairs.extend(b)
    write_csv(OUT/'multiple.csv',totals)
    write_csv(OUT/'matched.csv',pairs)
