"""Rebuild the offline page from the raw tracks and paired statistics."""
import json
from cohort import Start,ROOT,OUT,ORIGINAL,np
from room import Room
from door_stats import read
from door_task import GROUPS

TITLES=("第一组 · 分开学","第二组 · 共用经验","第三组 · 初次相遇","第三组 · 同规律",
        "第三组 · 无关","第三组 · 相反规律","追加 · 遇过长故障")


def payload():
    s=ORIGINAL[0]
    b=Start(s)
    island=170
    i=int(np.flatnonzero(b.index==island)[0])
    row={r["group"]:r for r in read("effects") if r["set"]=="D" and r["seed"]=="all"}
    stories=[]
    rows=[]
    for g,title in zip(GROUPS+("middle",),TITLES):
        r=row[g]
        rows.append(dict(id=g,title=title,normal=[float(r[a+"_normal"]) for a in "sc"],
                         fail=[float(r[a+"_miss"]) for a in "sc"],**{k:float(r[k]) for k in ("gap","lo","hi")}))
        with np.load(OUT/f"doors-{s}-{g}.npz") as z:
            for j,mode,ending in ((1,"once","只卡一次"),(2,"reverse","一直卡住")):
                arms=[]
                for t in z["track"][:,j,i]:
                    steps=[]
                    for alt,op,e,live in t:
                        steps.append(dict(alt=bool(alt),open=bool(op),e=int(e),alive=bool(live)))
                        if not live:
                            break
                    arms.append(steps)
                stories.append(dict(id=g,title=title+" / "+ending,mode=mode,island=island,
                    side=int(Room(s,b.energy).side[i]),energy=int(b.energy[i]),arms=arms,
                    q=(z["forecast"][:,1,i,0]*100).tolist()))
    cues=[float(r["gap"]) for r in read("cues") if r["set"]=="D"]
    practice=[int(r["once"]) for r in read("practice") if r["set"]=="D" and r["version"] in ("same","middle")]
    return dict(n=int(row["same"]["n"]),rows=rows,stories=stories,cues=cues,practice=practice)


def build():
    template=(ROOT/"viewer.txt").read_text(encoding="utf8")
    vendor=ROOT.parent/"movement"/"vendor"
    three="/*"+(vendor/"THREE-LICENSE.txt").read_text(encoding="utf8")+"*/\n"+(vendor/"three.min.js").read_text(encoding="utf8")
    assert "</script" not in three.lower()
    assert template.count("__DATA__")==template.count("__THREE__")==1
    html=template.replace("__DATA__",json.dumps(payload(),ensure_ascii=False,allow_nan=False,separators=(",",":"))).replace("__THREE__",three)
    (OUT/"伊甸园-001E.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    build()
