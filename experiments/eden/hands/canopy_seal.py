"""Verify the primary and supplementary files, including the exact reader data."""
import argparse
import json
from canopy_base import (np,eq,OUT,ROOT,PLAN,CODE,LIVED,SCORED,AUDITED,R,COMMON,END,BEGIN,SPAN,
                         BLOCKS,NATURAL,CONDS,read,readnp,digest,snapshot,check_snapshot,period,token)
from canopy_life import check_kid
from canopy_elders import verify_files
from canopy_extra import SUP,AUX,EXTRA
from canopy_order import PRE as ORDER_PRE, CODE as ORDER_CODE, DONE as ORDER
from canopy_witness import PLAN as ANSWER_PLAN, DONE as ANSWER
from canopy_readings import CHECKED
from canopy_trace import DONE as TRACE
from canopy_arrivals import DONE as ARRIVALS
from canopy_checks import DONE as SENSITIVITY
from canopy_view import render

LOCK = OUT/"supplement.sha256"
MANIFESTS = (PLAN,CODE,LIVED,SCORED,AUDITED,SUP,AUX,EXTRA,ORDER_PRE,ORDER_CODE,
             ORDER,ANSWER_PLAN,ANSWER,CHECKED,TRACE,ARRIVALS,SENSITIVITY,
             *(period(b)/"complete.sha256" for b in range(BLOCKS)))


def files():
    return [*MANIFESTS,*(ROOT/k for k in ("canopy_examples.py","canopy_view.py","canopy_seal.py",
                "canopy_register.py","CANOPY-RESULTS.md","CANOPY-DIAGNOSIS.md","CANOPY-REPRODUCE.md")),
            *(OUT/k for k in ("004-G.html","examples.csv","examples.json"))]


def continuation(archives):
    elders = read(OUT/"elder_periods.csv")
    kids = read(OUT/"child_periods.csv")
    assert len(elders)==168 and len(kids)==180
    assert elders[-42:]==read(OUT/"elders.csv") and kids[-45:]==read(OUT/"archives.csv")
    adults = {r["file"]:r for r in read(R.OUT/"elders.csv")}
    fresh = {(r["condition"],r["file"]):r for r in read(R.OUT/"archives.csv")
             if r["condition"] in NATURAL}
    assert len(adults)==42 and len(fresh)==27
    for b in range(BLOCKS):
        ea,ka = elders[b*42:b*42+42],kids[b*45:b*45+45]
        assert ea==read(period(b)/"elders.csv") and ka==read(period(b)/"children.csv")
        end = BEGIN+(b+1)*SPAN
        assert all(int(r["tick"])==end and int(r["block"])==b for r in ea+ka)
        assert sum(int(r["n"]) for r in ea)==5091 and len({r["file"] for r in ea})==42
        assert all(int(r["n"])==128 and int(r["age"])==31027200+(b+1)*SPAN*600 for r in ka)
        assert len({(r["condition"],r["file"]) for r in ka})==45
        assert all(sum(r["condition"]==c for r in ka)==9 for c in CONDS)
        for r in ea:
            assert r["previous_body"]==adults[r["file"]]["body"]
            if archives:
                verify_files(r)
        for r in ka:
            c,name = r["condition"],r["file"]
            src = c if b or c in NATURAL else "linked"
            prev = fresh[src,name]
            for key in ("body","tool","social"):
                assert r["previous_"+key]==prev[key+"_hash"]
            if b:
                assert r["previous_net"]==prev["net_hash"]
            assert r["sight_hash"]==prev["sight_hash"]
            if archives:
                check_kid(r)
                assert r["sight_hash"]==digest(COMMON/(c if c in NATURAL else "linked")/name)
        adults = {r["file"]:r for r in ea}
        fresh = {(r["condition"],r["file"]):r for r in ka}
    assert end==END==159696


def evidence():
    def table(k):
        return read(OUT/(k+".csv"))
    totals = {r["metric"]:int(r["count"]) for r in table("opportunities")
              if r["group"]=="pooled" and r["stage"]=="late" and r["condition"]=="linked"}
    n = totals["opportunities"]
    assert n==totals["stayed"]+totals["rich_side"]+totals["poor_side"]
    assert totals["arrived"]==n-totals["stayed"]+totals["free_arrival"]
    a, = [r for r in table("switches") if r["group"]=="pooled" and r["intervention"]=="blind"]
    for k in ("changed","reversed"):
        assert int(a[k])==totals["blind_"+k]
    t, = [r for r in table("witness_counts") if r["group"]=="pooled" and
          r["relation"]=="all" and r["branch"]=="linked"]
    assert int(t["late"])==n and int(t["late_landings"])==totals["landings"]
    assert int(t["together"])<=int(t["training"])<=int(t["landings"])<=int(t["early"])
    w = [r for r in table("recovery") if r["group"]=="pooled"]
    m, = [r for r in table("meals") if r["group"]=="pooled" and r["subset"]=="all"]
    for k in ("n","next28","next4","ate_here"):
        assert sum(int(r[k]) for r in w)==int(m[k])
    assert int(m["n"])==n and int(m["changed"])==totals["blind_changed"]
    assert len(table("witness_people"))==len(table("frozen_people"))==len(table("cue_people"))==576
    main = [r for r in table("effects") if r["stage"]=="late" and r["metric"]=="network"
            and r["comparison"]=="chance"]
    for r in main:
        x, = [q for q in table("frozen") if q["group"]==r["group"] and
              q["metric"]=="fruit_brier" and q["model"]=="live"]
        assert abs(float(r["live"])-float(x["mean"]))<1e-12


def scenes():
    payload = json.loads((OUT/"examples.json").read_text(encoding="utf8"))
    html = (OUT/"004-G.html").read_text(encoding="utf8")
    assert render(payload)==html
    assert json.loads(html.split('<script type="application/json" id="source">')[1].split("</script>")[0])==payload
    stories,index = payload["stories"],read(OUT/"examples.csv")
    assert len(index)==len(stories)==9
    for k in ("seed","arm","id","partner","landing","live"):
        assert index[0][k]==index[1][k]
    assert int(index[0]["step_gain"])>0>int(index[1]["step_gain"])
    for story,r in zip(stories,index):
        assert story["title"]==r["title"]
        tick,who = int(r["tick"]),int(r["id"])
        name = token(int(r["seed"]),r["arm"])
        d = readnp(OUT/"journeys"/name)
        k, = np.flatnonzero((d["id"]==who)&(d["tick"]==tick))
        q = story["frames"][story["focus"]]
        assert q["awake"] and q["dim"] and q["tick"]==tick
        for field in ("prob","blind","truth"):
            assert q[field]==d[field][k]
        eq(d["opts"][k,:2],[int(r["live"]),int(r["cut"])])
        assert int(r["meal_tick"])==d["meal_tick"][k]
        frames = {f["tick"]:f for f in story["frames"]}
        assert frames[tick+1]["pos"]==d["endpos"][k]
        if int(r["landing"])>=0:
            moment = int(r["landed_at"])
            assert frames[moment]["visible"] and frames[moment-1]["visible"]
            assert frames[moment]["other"]==int(r["landing"])!=frames[moment-1]["other"]
        due = int(r["meal_tick"])+2
        if due in frames:
            assert frames[due]["gain"]==d["replenishment"][k]


def verify(archives=False,require_lock=True):
    for doc in MANIFESTS:
        check_snapshot(doc)
    if require_lock:
        check_snapshot(LOCK)
    continuation(archives)
    evidence()
    scenes()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    verify(args.archives,LOCK.exists())
    if not LOCK.exists() and not args.check_only:
        snapshot(LOCK,files())
        check_snapshot(LOCK)
    print("Verified",len(MANIFESTS),"manifests, 180 child and 168 elder batches, 9 scenes. Full files:",
          args.archives,"Sealed:",LOCK.exists())
