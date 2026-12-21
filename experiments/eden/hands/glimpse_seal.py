"""Cross-check life continuity, predeclared summaries, and the standalone reader."""
import argparse
import json
from glimpse_base import (G,OUT,ROOT,BEGIN,END,BLOCKS,SPAN,CYCLES,STUDY,CONDS,NATURAL,COMMON,
                          PRIOR,PLAN,CODE,LIVED,SCORED,AUDITED,np,eq,read,digest,period,folder,
                          seniors,check_snapshot,snapshot)
from glimpse_life import check_kid
from glimpse_elders import verify_files
from glimpse_experiment import INHERITED
from glimpse_score import GROUPS
from glimpse_view import render
from glimpse_examples import story,grouped
from glimpse_readings import PLAN as READ_PLAN, IMPL as READ_CODE, DONE as READ_DONE
from glimpse_boundary import PRE as EDGE_PLAN, IMPL as EDGE_CODE, DONE as EDGE_DONE

LOCK = OUT/"complete.sha256"
MANIFESTS = (PRIOR,PLAN,CODE,*INHERITED,LIVED,AUDITED,SCORED,READ_PLAN,READ_CODE,READ_DONE,
             EDGE_PLAN,EDGE_CODE,EDGE_DONE,*(period(b)/"complete.sha256" for b in range(BLOCKS)))


def record(r,flag):
    assert r=={k:str(v) for k,v in json.loads(flag.read_text(encoding="utf8")).items()}


def continuation(archives):
    elders = read(OUT/"elder_periods.csv")
    kids = read(OUT/"child_periods.csv")
    assert len(elders)==168 and len(kids)==180
    assert elders[-42:]==read(OUT/"elders.csv") and kids[-45:]==read(OUT/"archives.csv")
    adults = {r["file"]:r for r in read(G.OUT/"elders.csv")}
    fresh = {(r["condition"],r["file"]):r for r in read(G.OUT/"archives.csv")
             if r["condition"] in NATURAL}
    assert len(adults)==42 and len(fresh)==27
    for b in range(BLOCKS):
        ea,ka = elders[b*42:b*42+42],kids[b*45:b*45+45]
        assert ea==read(period(b)/"elders.csv") and ka==read(period(b)/"children.csv")
        end = BEGIN+(b+1)*SPAN
        assert all(int(r["tick"])==end and int(r["block"])==b for r in ea+ka)
        assert sum(int(r["n"]) for r in ea)==5091 and len({r["file"] for r in ea})==42
        assert all(int(r["n"])==128 and int(r["age"])==39321600+(b+1)*SPAN*600 for r in ka)
        assert len({(r["condition"],r["file"]) for r in ka})==45
        assert all(sum(r["condition"]==c for r in ka)==9 for c in CONDS)
        for r in ea:
            flag = seniors(b)/"done"/(r["file"]+".json")
            record(r,flag)
            assert r["previous_body"]==adults[r["file"]]["body"]
            if archives:
                verify_files(r)
        for r in ka:
            c,name = r["condition"],r["file"]
            record(r,folder(c,b)/"done"/(name+".json"))
            src = c if b or c in NATURAL else "linked"
            prev = fresh[src,name]
            for key in ("body","tool","social"):
                assert r["previous_"+key]==prev[key+"_hash"]
            assert r["previous_net"]==prev["net_hash"]
            assert r["sight_hash"]==prev["sight_hash"]
            if archives:
                check_kid(r)
                assert r["sight_hash"]==digest(COMMON/(c if c in NATURAL else "linked")/name)
        adults = {r["file"]:r for r in ea}
        fresh = {(r["condition"],r["file"]):r for r in ka}
    assert end==END==173520


def table(name):
    return read(OUT/(name+".csv"))


def index(name,*keys):
    rows = table(name)
    ix = {tuple(r[k] for k in keys):r for r in rows}
    assert len(ix)==len(rows)
    return ix


def evidence():
    assert END==BEGIN+BLOCKS*SPAN
    assert len(table("audit"))==180 and len(table("health_people"))==3*576*BLOCKS
    cases = index("opportunities","group","condition","stage")
    info = index("conditional","group","condition","stage","metric")
    effects = index("effects","group","condition","stage","metric")
    seen = index("feedback","group","condition","stage","source")
    refs = index("reference","group","condition","metric")
    bg = index("background","group","block","metric")
    layers = index("layers","group","condition","block","metric")
    pair = index("layers_paired","group","block","metric")
    for group,n in zip(GROUPS,(192,384,576)):
        for c in STUDY:
            for stage,blocks in (("early",2),("late",2),("all",4)):
                k = group,c,stage
                v = {p:int(x) for p,x in cases[k].items() if p not in ("group","condition","stage")}
                assert v["cycles"]==n*CYCLES*blocks and v["n"]==n
                assert v["same"]==v["repeat"]+v["renew"]<=v["exact"]<=v["cycles"]
                assert 0<=v["both"]<=v["any_same"]<=n
                assert v["departure"]==v["correct"]+v["wrong"]<=v["same"]
                assert v["changed"]==v["better"]+v["worse"]+v["tied"]
                assert v["reversed"]<=v["changed"]
                assert int(info[*k,"actual_gap"]["n"])==v["both"]
                assert int(effects[*k,"network_loss"]["n"])==v["any_same"]
                assert int(effects[*k,"swap_gain"]["n"])==n
                a = seen[*k,"all"]
                assert int(a["events"])==int(a["visible"])+int(a["missing"])==v["same"]
                assert int(a["visible"])==v["seen_after"]==sum(int(x) for p,x in a.items() if p.startswith("lag_"))
                assert int(a["lag_0"])==0
                for label in ("repeat","renew"):
                    assert int(seen[*k,label]["events"])==v[label]
                if stage=="late":
                    for x,y in (("probe_gain","feedback_gain"),("network_loss","live_loss")):
                        assert abs(float(effects[*k,x]["mean"])-float(refs[group,c,y]["mean"]))<1e-13
        for j in range(BLOCKS):
            b = str(j)
            for c,k in zip(STUDY,"LRM"):
                a = float(bg[group,b,k]["mean"])
                assert abs(a-float(layers[group,c,b,"direction_total"]["mean"]))<1e-13
                eq(float(layers[group,c,b,"direction_frozen"]["mean"]),0.)
            assert abs(float(pair[group,b,"reversal_total"]["mean"])-float(bg[group,b,"both"]["mean"]))<1e-13
    for stage in ("early","late","all"):
        for c in STUDY:
            for k in ("cycles","exact","same","seen_after","changed","departure","both","any_same"):
                assert sum(int(cases[g,c,stage][k]) for g in GROUPS[:2])==int(cases["pooled",c,stage][k])
    flags = table("gates")
    assert len(flags)==3
    for k in ("information","learned","useful"):
        decision = int(all(int(r[k]) for r in flags if r["group"]!="pooled"))
        assert all(int(r["replicated_"+k])==decision for r in flags)
    for s in table("triples"):
        assert int(s["n"])<=int(s["assigned"]) and int(s["triplets"])>=int(s["n"])


def scenes():
    data = json.loads((OUT/"examples.json").read_text(encoding="utf8"))
    html = (OUT/"004-H.html").read_text(encoding="utf8")
    assert render(data)==html and grouped()==data["groups"]
    assert json.loads(html.split('<script type="application/json" id="source">')[1].split("</script>")[0])==data
    examples = table("examples")
    assert len(examples)==len(data["stories"])>=4
    for raw,scene in zip(examples,data["stories"]):
        d = {k:(float(v) if k in ("p","q") else v if k in
                ("condition","group","cluster","arm","reason","title") else int(v)) for k,v in raw.items()}
        assert story(d)==scene


def files():
    return [*MANIFESTS,*(ROOT/k for k in ("glimpse_register.py","glimpse_resume.py",
            "glimpse_seal.py","glimpse_examples.py","glimpse_view.py","GLIMPSE-RESULTS.md",
            "GLIMPSE-DIAGNOSIS.md","GLIMPSE-REPRODUCE.md","canopy_examples.py")),
            *(OUT/k for k in ("004-H.html","examples.json","examples.csv","opening.csv"))]


def verify(archives=False,check_only=True):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for f in MANIFESTS:
        check_snapshot(f)
    continuation(archives)
    evidence()
    scenes()
    if not check_only and not LOCK.exists():
        snapshot(LOCK,files())
    check_snapshot(LOCK)
    print("004-H checked",len(MANIFESTS),"manifests; next tick",END,
          "archives",archives,"digest",digest(LOCK))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archives",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args = parser.parse_args()
    verify(args.archives,args.check_only)
