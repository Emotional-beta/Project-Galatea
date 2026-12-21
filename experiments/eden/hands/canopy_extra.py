"""Read-only 004-G supplements. No new world ticks and no feedback to the learner."""
import argparse
from canopy_base import (np,eq,BEGIN,DAY,CYCLE,SPAN,BLOCKS,ROOT,OUT,SCORED,AUDITED,
                         JOBS,token,folder,readnp,read,csvout,check_snapshot,snapshot,
                         run_jobs,roster)
from canopy_score import choice_file,utility,bootstrap
from visit_stats import denominator
from canopy_frozen import freeze
from canopy_meals import meals

SUP = OUT/"supplement-plan.sha256"
AUX = OUT/"analysis-code-v2.sha256"
EXTRA = OUT/"analysis.sha256"


def flag_average(ids,index,flag,values):
    def tally(x):
        return np.bincount(index,weights=x,minlength=128)[ids]
    n = tally(flag)
    return n.astype(int),tally(flag*values)/np.maximum(1,n)


def measures(data,ids):
    late = data["block"]>=2
    z = {k:v[late] for k,v in data.items()}
    truth = z["truth"]
    p = z["probe"]
    assert ((p>0)&(p<1)).all()
    weight = np.where(truth==1,p,1-p)
    bits = np.log2(2*weight)
    yes = z["landing"]>=0
    seen = z["actor"]>=0
    eq(bits[~yes],0.)
    score = utility(z["opts"],truth,z["fertile"])
    i = z["id"]
    d = z["prob"]-.5
    cue = z["prob"]-z["blind"]
    # A descriptive decomposition: Brier advantage = aligned displacement - spread.
    sign = (2*truth.astype(float)-1)
    aligned = d*sign
    noise = d*d
    np.testing.assert_allclose(aligned-noise,.25-(z["prob"]-truth)**2,atol=1e-14)
    measures = dict(bits=bits,decoder=np.where(p==.5,.5,((p>.5)==truth).astype(float)),
                    advantage=.25-(z["prob"]-truth)**2,aligned=aligned,spread=noise,
                    direction=sign*cue,shift=np.abs(cue),
                    brier_cut=(z["blind"]-truth)**2-(z["prob"]-truth)**2,
                    brier_now=(z["now"]-truth)**2-(z["prob"]-truth)**2,
                    action_cut=score[:,0]-score[:,1],action_now=score[:,0]-score[:,2],
                    change=(z["opts"][:,0]!=z["opts"][:,1]).astype(float))
    out = {}
    for label,mask in (("all",np.ones(len(i),bool)),("arrival",yes),
                       ("none",~yes),("visible",seen),("away",~seen),
                       ("arrived_out",yes&~seen),("arrived_here",yes&seen),
                       ("arrived_same",yes&~z["opposite"]),("arrived_other",yes&z["opposite"])):
        for k,v in measures.items():
            n,m = flag_average(ids,i,mask,v)
            out[label+"_n"] = n
            out[label+"_"+k] = m
    return out


def following_pair(data,ids):
    """Within person, same visible destination, different partners requiring opposite responses."""
    use = (data["block"]>=2)&(data["landing"]>=0)
    d = {k:v[use] for k,v in data.items()}
    score = utility(d["opts"],d["truth"],d["fertile"])
    selected = d["opts"][:,0]
    went = (selected==0)|(selected==1)
    toward = np.where(went,np.where(selected==(d["landing"]==19),1.,-1.),0.)
    result = []
    for who in ids:
        cells = []
        for site in (5,19):
            local = (d["id"]==who)&(d["landing"]==site)
            same,other = local&~d["opposite"],local&d["opposite"]
            if not same.any() or not other.any():
                continue
            assert not set(d["partner"][same])&set(d["partner"][other])
            cells.append([toward[same].mean(),toward[other].mean(),
                          (score[same,0]-score[same,1]).mean(),
                          (score[other,0]-score[other,1]).mean()])
        result.append([len(cells),*(np.mean(cells,axis=0) if cells else np.zeros(4))])
    a = np.array(result)
    return dict(pair_cells=a[:,0].astype(int),follow_same=a[:,1],follow_other=a[:,2],
                follow_difference=a[:,1]-a[:,2],pair_action_same=a[:,3],pair_action_other=a[:,4])


def batch(job):
    rows = sorted((r for r in roster() if r["dark"] and (r["seed"],r["arm"])==job),key=lambda r:r["id"])
    ids = np.array([r["id"] for r in rows])
    for c in ("linked","separate"):
        data = readnp(choice_file(c,job))
        a = measures(data,ids)
        if c=="linked":
            a.update(following_pair(data,ids))
        for j,row in enumerate(rows):
            row.update({c+"_"+k:v[j].item() for k,v in a.items()})
    return rows


def report(rows):
    output = []
    for group in ("initial","replication","pooled"):
        pool = [r for r in rows if group=="pooled" or r["group"]==group]
        alt = [r for r in pool if r["separate_arrival_n"]]
        if alt:
            values = np.array([[r["separate_arrival_bits"]] for r in alt])
            (m,lo,hi), = bootstrap(alt,values,404516)
            output.append(dict(group=group,subset="independent_arrival",**denominator(alt),
                               count=sum(r["separate_arrival_n"] for r in alt),
                               metric="bits",mean=m,lo=lo,hi=hi))
        for subset in ("all","arrival","none","visible","away","arrived_out","arrived_here",
                       "arrived_same","arrived_other","paired"):
            paired = subset=="paired"
            key = "linked_pair_cells" if paired else "linked_"+subset+"_n"
            part = [r for r in pool if r[key]>0 or subset=="all"]
            if not part:
                continue
            fields = (["follow_same","follow_other","follow_difference","pair_action_same",
                       "pair_action_other"] if paired else
                      ["bits","decoder","advantage","aligned","spread","direction","shift",
                       "brier_cut","brier_now","action_cut","action_now","change"])
            prefix = "linked_" if paired else "linked_"+subset+"_"
            v = np.array([[r[prefix+k] for k in fields] for r in part])
            if subset=="all":
                ref = np.array([r["separate_all_bits"] for r in part])
                v = np.column_stack((v,ref,v[:,0]-ref))
                fields += ["independent_bits","delta_bits"]
            labels = dict(group=group,subset=subset,**denominator(part),count=sum(r[key] for r in part))
            for k,(m,lo,hi) in zip(fields,bootstrap(part,v,404516)):
                label = dict(labels)
                if k=="independent_bits":
                    label["count"] = sum(r["separate_all_n"] for r in part)
                output.append(dict(label,metric=k,mean=m,lo=lo,hi=hi))
    return output


def check_values(rows,stats):
    people = [r for r in read(OUT/"people.csv") if r["stage"]=="late"]
    ix = {(r["seed"],r["arm"],r["id"]):r for r in people}
    assert len(rows)==len(ix)==576
    for x in rows:
        r = ix[str(x["seed"]),x["arm"],str(x["id"])]
        assert int(r["linked_opportunities"])==x["linked_all_n"]
        assert int(r["linked_landings"])==x["linked_arrival_n"]
        for k,v in (("advantage",float(r["linked_chance"])-float(r["linked_network"])),
                    ("action_cut",float(r["linked_action"])-float(r["linked_blind_action"])),
                    ("brier_cut",float(r["linked_blind"])-float(r["linked_network"]))):
            assert abs(v-x["linked_all_"+k])<1e-10
    for r in stats:
        assert np.isfinite([r["mean"],r["lo"],r["hi"]]).all()


def analyze(workers):
    for f in (SUP,AUX,SCORED,AUDITED):
        check_snapshot(f)
    if EXTRA.exists():
        check_snapshot(EXTRA)
        return
    rows = [r for job in JOBS for r in batch(job)]
    data = report(rows)
    check_values(rows,data)
    csvout(OUT/"cue_people.csv",rows)
    csvout(OUT/"cues.csv",data)
    files = meals()+freeze(workers)
    obtained = read(OUT/"frozen_people.csv")
    keys = {(r["seed"],r["arm"],r["id"]):r for r in read(OUT/"people.csv") if r["stage"]=="late"}
    assert len(obtained)==576
    for r in obtained:
        q = keys[r["seed"],r["arm"],r["id"]]
        assert abs(float(q["linked_network"])-float(r["live_fruit_brier"]))<1e-12
    snapshot(EXTRA,[AUX,AUDITED,SUP,OUT/"cue_people.csv",OUT/"cues.csv",*files])
    check_snapshot(EXTRA)
    print("Replayed and paired",len(obtained),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("step",choices=("plan","run"))
    parser.add_argument("--workers",type=int,default=7)
    args = parser.parse_args()
    if args.step=="plan":
        check_snapshot(SUP)
        if not AUX.exists():
            snapshot(AUX,[SUP,ROOT/"canopy_extra.py",ROOT/"canopy_frozen.py",ROOT/"test_canopy_frozen.py",
                          ROOT/"canopy_meals.py",ROOT/"test_canopy_extra.py"])
        check_snapshot(AUX)
    else:
        analyze(args.workers)
