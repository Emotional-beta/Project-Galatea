"""Build the offline lab with the paired island log and choice curves embedded."""
import json
from g_stats import read
from mechanism import ROOT,OUT,entry,np


def pack():
    seed=12301
    i=int(np.flatnonzero(entry(seed)["index"][1]==170).item())
    def allrows(name):
        return [r for r in read(name) if r["cohort"]=="all"]
    with np.load(OUT/f"life-{seed}.npz") as d:
        path=d["1_mark_track"][:,:,i,:]
    assert np.array_equal(path[0,:67],path[1,:67])
    assert path[0,67,1]==path[1,67,1]==2
    assert path[0,67,2] and not path[1,67,2]
    return dict(path=path.tolist(),start={k:[[float(r[m]) for m in ("light","brace","random","skip")]
                        for r in allrows("first_move") if r["name"]==k] for k in ("use","locked")},
                life={r["world"]:float(r["late_switch"]) for r in allrows("worlds") if r["method"]=="mark"},
                price={k:[{m:float(r[m]) for m in ("cost","stop","repeat","other","flash")}
                          for r in allrows("choices") if r["resolved"]=="0" and r["name"]==k] for k in ("use","locked","sham","bonus")},
                brain={r["name"]:[float(r[k]) for k in ("other","repeat","flash","stop")]
                       for r in allrows("neural") if r["step"]=="1" and r["resolved"]=="0"},
                field=[{k:float(r[k]) for k in ("other","flash","stop")} for r in allrows("field_choices")])


def build():
    vendor=ROOT.parent/"movement"/"vendor"
    library="/*"+(vendor/"THREE-LICENSE.txt").read_text(encoding="utf8")+"*/\n"+(vendor/"three.min.js").read_text(encoding="utf8")
    assert "</script" not in library.lower()
    findings=(ROOT/"findings.txt").read_text(encoding="utf8")
    findings=findings.replace("__DATA__",json.dumps(pack(),ensure_ascii=False,separators=(",",":"),allow_nan=False))
    template=(ROOT/"viewer.txt").read_text(encoding="utf8")
    result=template.replace("__THREE__",library).replace("__FINDINGS__",findings)
    (OUT/"伊甸园-001G.html").write_text(result,encoding="utf8")


if __name__=="__main__":
    build()
