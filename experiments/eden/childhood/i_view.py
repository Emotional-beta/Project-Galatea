"""Pack orchard decisions and aggregate percentages into one self-contained page."""
import json
from grow import np,ROOT,OUT,PERIOD,decode
from i_stats import read

ARMS=("stable","replay","change","shadow","positive")


def package():
    with np.load(OUT/"child-12301.npz") as z:
        log=np.stack([decode(z[name+"_code"][170]) for name in ARMS[:3]],1)
    orchard=dict(island=170,period=PERIOD,rounds=log.tolist())
    times={}
    for row in read("time"):
        if row["cohort"]=="all":
            times.setdefault(row["phase"],{}).setdefault(row["window"],{})[row["arm"]]=[
                float(row[k])*100 for k in ("old","target","random","rest")]
    pace=[float(r["pp"]) for r in read("pace") if r["cohort"]=="all" and r["metric"]=="late_random"]
    rotation={}
    for row in read("rotation_summary"):
        if row["group"]=="fixed" and row["reveal"]=="1" and row["wiring"]!="delta":
            key=row["wiring"]+row["flip"]+"_"+row["end"]
            rotation.setdefault(key,{})[row["measure_pp"]]=float(row["mean"])
    lamp={}
    for r in read("balanced"):
        if r["group"]=="changing" and r["signal"] in ("direct","inverse"):
            lamp.setdefault(r["mode"]+"_"+r["signal"]+"_"+r["end"],{})[r["metric"]]=float(r["mean"])
    return orchard,dict(times=times,pace=pace,rotation=rotation,lamp=lamp)


def build():
    scene,info=package()
    encode=lambda data:json.dumps(data,separators=(",",":"),ensure_ascii=False,allow_nan=False)
    page=(ROOT/"viewer.txt").read_text(encoding="utf8")
    body=(ROOT/"findings.txt").read_text(encoding="utf8")
    html=page.replace("__ORCHARD__",encode(scene)).replace("__FINDINGS__",body.replace("__DATA__",encode(info)))
    (OUT/"伊甸园-001I.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    build()
