"""Read-only integrity and agreement checks on the memory study's existing evidence."""
import ast
import json
from xml.etree import ElementTree
from common import HERE, OUT, TEST, ARMS, csv, np, sources


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def stats(name):
    data = read(name)
    idx = {(int(r["seed"]),r["condition"],r["probe"],r["step"],r["metric"]):r for r in data}
    assert len(data)==len(idx) and {int(r["seed"]) for r in data}==set(TEST)
    assert all(np.isfinite([float(r[k]) for k in ("mean","lo","hi")]).all() for r in data)
    return idx


def near(x,y):
    np.testing.assert_allclose(float(x),float(y),rtol=0,atol=1e-12)


def main():
    meta = json.loads((OUT/"checks.json").read_text())
    assert meta["hashes"]==sources()["hashes"] and meta["check"]==104
    for path in HERE.glob("*.py"):
        ast.parse(path.read_text(encoding="utf-8"))
    for name in ("reversal","retention","observer"):
        assert ElementTree.parse(OUT/(name+".svg")).getroot().tag.endswith("svg")
    main,feedback,latent,retention,observer,orders,rev,fair,transfer,strength = [
        stats(k) for k in ("effects","feedback","latent","retention","observer",
                           "orders","reversal","fair","transfer","strength")]
    curves,pairs,subjects = read("curves"),read("pairs"),read("individual")
    assert len(curves)==len(TEST)*2*3*24
    assert len(read("predictions"))==len(TEST)*256*len(ARMS)*6
    assert len(read("observer_person"))==len(TEST)*256*2
    for seed in TEST:
        def value(table,*idx):
            return float(table[seed,*idx]["mean"])
        def primary(probe,t,metric):
            return value(main,"wood",probe,str(t),metric)
        for condition in ("wood","stone"):
            for mode in ("original","matched","bias"):
                near(value(latent,condition,mode,"current","choice"),0)
                near(value(latent,condition,mode,"interaction","m_error"),0)
            near(value(latent,condition,"matched","current","predict"),0)
        for probe in ("learn_M","learn_R","learn_mix"):
            near(primary(probe,"avg","choice"),value(feedback,"wood",probe,"8","total"))
        for t in ("4","8","16","64"):
            for k in ("choice","predict"):
                near(primary("home",t,k),value(retention,"MRRM","home",t,k))
        for condition in ("wood","wait"):
            subset = [r for r in subjects if int(r["seed"])==seed and r["condition"]==condition
                      and r["probe"]=="home" and r["step"]=="4"]
            assert len({r["island"] for r in subset})==len(subset)==256
            near(np.mean([float(r["choice"]) for r in subset]),value(main,condition,"home","4","choice"))
            a = value(observer,condition,"path","144","accuracy")
            assert .5<=a<=1 and abs(value(observer,condition,"path","144","signed"))<.02
        matched = [r for r in pairs if int(r["seed"])==seed]
        assert len(matched)==153
        for group, threshold in (("all",0),("same4",4),("same5",5)):
            selected = [r for r in matched if int(r["matched_tail"])>=threshold]
            for k in ("choice","predict","learn"):
                near(np.mean([float(r[k]) for r in selected]),value(orders,"wood",group,"4",k))
        for phase in ("stable","switch"):
            r = [x for x in curves if int(x["seed"])==seed and x["phase"]==phase and
                 x["direction"]=="both" and 1<=int(x["received"])<=8]
            assert len(r)==8
            for k in ("A","B","window","ema","advantage_B","extra_gain_B"):
                near(np.mean([float(x[k]) for x in r]),value(rev,phase,"both","early",k))
        near(value(rev,"interaction","both","early","extra_gain_B"),
             value(rev,"switch","both","early","extra_gain_B")-value(rev,"stable","both","early","extra_gain_B"))
        near(value(fair,"oracle","day","144","brier"),0)
        for task in ("wood","stone"):
            for model in ("H","HS","HV"):
                near(value(transfer,model,task+"_TV","44","mse"),value(strength,"natural",task+"_mse","44",model))
    print("PM02 OK: source fingerprints, 2 cohorts, 153 pairs each, action and prediction contrasts, figures.")


if __name__=="__main__":
    main()
