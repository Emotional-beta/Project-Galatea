"""Build one local HTML page. All plots and the individual playback use saved measurements."""
import json
from playroom import ROOT, OUT, np
from summarize_play import read, TOYS


def pack():
    def rows(name,**kwargs):
        return [r for r in read(name) if r['cohort']=='all' and r.get('source','0')=='0'
                and all(r[k]==str(v) for k,v in kwargs.items())]
    def one(name,**kwargs):
        x,=rows(name,**kwargs)
        return x
    def floats(row,keys):
        return [float(row[k]) for k in keys]
    with np.load(OUT/'number-0-12301.npz') as z:
        i=np.flatnonzero(z["index"]==170).item()
        path=z["shared"][i]
        rule=z["rule"][i]
        order=z["perm"][i]
        probe=z["shared_probe"][i,:,1,0]
        k=path[:,0]==1
        assert np.array_equal(path[k,3],rule[path[k,1]])
    return dict(
        order=[(0,2,1)[x] for x in order],reverse=(np.flatnonzero(~rule)+1).tolist(),
        log=path.tolist(),probe=probe.tolist(),
        time={p:floats(one("time",mode="numbered",part=p),TOYS) for p in ("early","hour","late")},
        learn=[floats(r,["complex_probe","random_probe","complex_hit","random_hit"])
                for r in rows("curves",mode="numbered")],
        switch={mode:[floats(r,["fixed","random","original","accuracy"])
                        for r in rows("added",mode=mode) if r["end"]!="0"]
                 for mode in ("none","error10","gain10","gain40")},
        people=[float(one("individuals",phase=p,group="top")["pp"]) for p in ("original","held")],
        twins=floats(one("twins",mode="numbered",group="top",case="relearn",end="full"),["target","reference"]),
        wiring={r["case"]:float(r["pp"]) for r in rows("network")},
        paired=floats(one("matched",mode="numbered",metric="first120"),["fixed","random"]))


def build():
    data=pack()
    page=(ROOT/"viewer.txt").read_text(encoding="utf8")
    panel=(ROOT/"findings.txt").read_text(encoding="utf8")
    page=page.replace("__REVERSE__",json.dumps(data.pop("reverse"))).replace("__ORDER__",json.dumps(data.pop("order")))
    page=page.replace("__FINDINGS__",panel.replace("__DATA__",json.dumps(data,ensure_ascii=False,allow_nan=False)))
    (OUT/"伊甸园-001H.html").write_text(page,encoding="utf8")


if __name__=="__main__":
    build()
