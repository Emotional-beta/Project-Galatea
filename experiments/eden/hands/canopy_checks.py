"""Post hoc sensitivity of the position ablation using only the saved per-person scores."""
from canopy_base import OUT,ROOT,read,csvout,snapshot,check_snapshot,np,SCORED,AUDITED
from canopy_score import bootstrap
from visit_stats import denominator

DONE = OUT/"sensitivity-v2.sha256"


def contrasts(r):
    def benefit(c,target):
        # Brier: fewer errors is better. Direction: larger is better.
        key,ref = ("blind","network") if target=="prediction" else ("action","blind_action")
        return float(r[c+"_"+key])-float(r[c+"_"+ref])
    assert int(r["screen_blind_changed"])==0
    for target in ("prediction","direction"):
        assert benefit("screen",target)==0
        main = benefit("linked",target)
        alt = benefit("separate",target)
        yield target,"linked",main
        yield target,"separate",alt
        yield target,"difference",main-alt
    for c in ("separate","screen"):
        yield "direction","vs_"+c,float(r["linked_action"])-float(r[c+"_action"])
        yield "discomfort","vs_"+c,float(r[c+"_cost"])-float(r["linked_cost"])
    yield "prediction","vs_half",float(r["linked_chance"])-float(r["linked_network"])
    yield "direction","vs_half",float(r["linked_action"])-float(r["linked_flat_action"])


def summarize():
    people = [r for r in read(OUT/"people.csv") if r["stage"]=="late"]
    main = read(OUT/"effects.csv")
    for group in ("initial","replication","pooled"):
        all_rows = [r for r in people if group=="pooled" or group==r["group"]]
        for scope in ("all","original"):
            rows = [r for r in all_rows if scope=="all" or r["original"]=="1"]
            assert len(rows)*(3 if scope=="original" else 1)==len(all_rows)
            assert denominator(rows)["births"]==len(all_rows)//3
            assert denominator(rows)["clusters"]==len(all_rows)//6
            v = np.array([[x for _,_,x in contrasts(r)] for r in rows])
            assert np.isfinite(v).all()
            counts = {c+"_opportunities":sum(int(r[c+"_opportunities"]) for r in rows)
                      for c in ("linked","separate","screen")}
            for j,((m,lo,hi),(k,reference,_)) in enumerate(zip(bootstrap(rows,v,404522),contrasts(rows[0]))):
                if reference=="linked" and scope=="all":
                    target = "network" if k=="prediction" else "action"
                    a, = [r for r in main if r["group"]==group and r["metric"]==target
                          and r["stage"]=="late" and r["comparison"]=="blind"]
                    assert abs(float(a["diff"])-m)<1e-12
                if reference=="difference":
                    np.testing.assert_allclose(v[:,j],v[:,j-2]-v[:,j-1],atol=1e-14)
                yield dict(group=group,scope=scope,**denominator(rows),**counts,
                           metric=k,reference=reference,mean=m,lo=lo,hi=hi)


def main():
    for f in (SCORED,AUDITED):
        check_snapshot(f)
    if not DONE.exists():
        rows = list(summarize())
        assert len(rows)==72
        file = OUT/"sensitivity.csv"
        csvout(file,rows)
        snapshot(DONE,[SCORED,AUDITED,ROOT/"canopy_checks.py",file])
    check_snapshot(DONE)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
