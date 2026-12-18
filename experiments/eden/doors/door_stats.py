"""Marginal probabilities, paired responses and outcomes. No pooling across study sets."""
import csv
from cohort import Start,OUT,ORIGINAL,REPEAT,ARMS,np
from door_task import GROUPS,ENDS,probability
from followup import EXTRA
from autonomy import VERSIONS
from room import Room

SETS={"D":ORIGINAL,"new":REPEAT}


def save(name,rows):
    with (OUT/f"{name}.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def read(name):
    with (OUT/f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def ci(x):
    x=np.asarray(x,dtype=float)*100
    m=x.mean()
    r=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(gap=m,lo=m-r,hi=m+r)


def effect(p):
    return np.diff(np.diff(p.astype(float),axis=0),axis=1).ravel()


def join(files,prefix,key,axis=2):
    return np.concatenate([f[prefix+key] for f in files],axis=axis)


def load(ids,filename):
    out=[]
    for s in ids:
        with np.load(OUT/filename.format(s)) as z:
            out.append(dict(z))
    return out


def metrics(t):
    # Count completed trips to a meal, capped at 24. Count all deaths in the denominator.
    alt,opened,energy,alive=t.transpose(2,0,1)
    alt=alt.astype(bool)
    went=np.column_stack((np.ones(len(t),bool),alive[:,:-1])).astype(bool)
    ate=opened.astype(bool)&alive.astype(bool)
    after_b=alt.cumsum(1)>0
    delays=np.where(ate.any(1),ate.argmax(1)+1,24)
    return dict(survived=alive[:,-1].sum(),switched=alt[:,0].sum(),any_B=alt.any(1).sum(),
        back_A=(after_b & ~alt & went).any(1).sum(),retry_A=(~alt[:,0]).sum(),
        B_by_three=alt[:,:3].any(1).sum(),got_food=ate.any(1).sum(),
        ate_by_two=ate[:,:2].any(1).sum(),meals=ate.sum(1).mean(),capped_seconds=8*delays.mean())


def main():
    returns=[]
    effects,life,contrast,ablation,dual,free,entries=[],[],[],[],[],[],[]
    for cohort,ids in SETS.items():
        for s in ids:
            b=Start(s)
            room=Room(s,b.energy)
            entries.append(dict(set=cohort,seed=s,at256=b.entered,n=b.n,first=room.practice_first.sum(),
                                last=room.practice_last.sum(),tries=room.trials.sum()))
        n=sum(x["n"] for x in entries if x["set"]==cohort)
        scores={}
        for g in GROUPS+("middle",):
            files=load(ids,"doors-{}-"+g+".npz")
            for name,parts in list(zip(ids,[[f] for f in files]))+[("all",files)]:
                f=join(parts,"","forecast")
                p=.1+.8/(1+np.exp(-5*(f[:,:,:,1]-f[:,:,:,0])))
                t=join(parts,"","track")
                alt=t[:,:2,:,7,0]
                row=dict(set=cohort,seed=name,group=g,n=p.shape[-1],**ci(effect(p)))
                row.update({"draw_"+k:v for k,v in ci(effect(alt)).items()})
                for j,a in enumerate(("s","c")):
                    for k,e in enumerate(("normal","miss")):
                        key=a+"_"+e
                        row[key]=p[j,k].mean()*100
                        row[key+"_count"]=alt[j,k].sum()
                        row[key+"_A"]=f[j,k,:,0].mean()*100
                        row[key+"_B"]=f[j,k,:,1].mean()*100
                effects.append(row)
            scores[g]=effect(p)
            assert f.shape[2]==n
            for j,a in enumerate(ARMS):
                for k,e in enumerate(ENDS):
                    life.append(dict(set=cohort,group=g,arm=a,end=e,n=n,**metrics(t[j,k,:,7:])))
        for a,b in (("same","opposite"),("same","random"),("opposite","random")):
            contrast.append(dict(set=cohort,compare=a+"-"+b,n=n,**ci(scores[a]-scores[b])))
        old,new=[join(load(ids,"doors-{}-"+v+".npz"),"","track")[:,1,:,7:,:] for v in ("same","middle")]
        for j,a in enumerate(ARMS):
            common=(old[j,:,:2,0]&new[j,:,:2,0]).all(1)&(old[j,:,1,2]>0)
            for version,track in (("same",old),("middle",new)):
                returns.append(dict(set=cohort,version=version,arm=a,both_BB=common.sum(),
                                    next_A=(track[j,common,2,0]==0).sum()))
        cost={}
        for v in ("same",)+EXTRA:
            z=load(ids,"cost-{}-"+v+".npz")
            p=join(z,"","choice")
            live=cost[v]=join(z,"","alive").astype(float)
            q=join(z,"","forecast",1)
            if v in scores:
                np.testing.assert_allclose(effect(p[:,:2]),scores[v],atol=1e-9)
                main_life=[r["survived"] for r in life if r["set"]==cohort and r["group"]==v]
                np.testing.assert_array_equal(main_life,live.sum(2).ravel())
            for j,a in enumerate(ARMS):
                rec=dict(set=cohort,version=v,arm=a,n=n,**ci(effect(p[:,:2])),
                         fail=p[j,1].mean()*100,B1=q[j,:,1,1].mean()*100,B2=q[j,:,2,1].mean()*100)
                for k,e in enumerate(ENDS):
                    rec[e]=int(live[j,k].sum())
                    rec.update({e+"_"+key:value for key,value in ci(live[j,k]-cost["same"][j,k]).items()})
                ablation.append(rec)
        duals=join(load(ids,"cues-{}.npz"),"","p",-1)
        for link,x in zip(("fruit","lamp"),duals):
            for label,ave in (("fruit",1),("lamp",0)):
                dual.append(dict(set=cohort,informative=link,test=label,n=n,**ci(effect(x.mean(axis=ave)))))
        z=load(ids,"free-{}.npz")
        for v in VERSIONS:
            for b_open,t in enumerate(join(z,"",v,-1)):
                eligible=t[:,0]>0
                common=eligible.all(0)
                p=t[:,2:4]
                free.append(dict(set=cohort,version=v,B_open=b_open,n=n,s=eligible[0].sum(),c=eligible[1].sum(),
                     both=common.sum(),**ci(effect(p[:,:,common])),all_entrants_gap=effect(p).mean()*100,
                     s_miss=p[0,1,common].mean()*100,c_miss=p[1,1,common].mean()*100))
    save("returns",returns)
    for name,rows in zip(("effects","life","contrast","practice","cues","autonomy","entry"),
                         (effects,life,contrast,ablation,dual,free,entries)):
        save(name,rows)


if __name__=="__main__":
    main()
