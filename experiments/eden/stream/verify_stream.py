"""Cross-check the inherited start, and re-run the selected births on their own streams."""
import json
from concurrent.futures import ProcessPoolExecutor
from island import *
from initiative import journey
from perception import DECAY,MIN_EVIDENCE,ERROR_LIMIT
from mixed_stream import stream,select,pool

CFG=json.loads((ROOT/"baseline-001f-v1.json").read_text(encoding="utf-8"))


def check(seed):
    b=Start(seed)
    w=scene(b)
    pred=observe(w.senses)
    stats=life(b,w,"detect",pred["p"])
    with np.load(OUT/f"island-{seed}.npz") as z:
        for k,x in stats.items():
            np.testing.assert_array_equal(x,z["detect_"+k])
    counts={"n":b.n,"detect":stats["live"].sum(1)}
    with np.load(OUT/f"initiative-{seed}.npz") as z:
        for name in (("change","mix") if seed in REPEAT else ("change",)):
            h=None
            if name=="mix":
                w,_=stream(seed,b.n)
                p=observe(w.senses,targets=(6,))["p"][:,:,0]
                h,_=select(p,pool(w.senses),w.senses[:,:,6])
            stats=np.stack([journey(b,w,a,"learn",h) for a in (0,1)])
            np.testing.assert_array_equal(stats,z[name+"_learn"])
            counts["touch_learn" if name=="change" else "mixed_learn"]=stats[:,:,0].sum(1)
    return counts


if __name__=="__main__":
    parent=json.loads((ROOT/CFG["parent"]).read_text(encoding="utf-8"))
    assert parent["candidate"]["name"]==CFG["inherited"]
    cfg=CFG["stream"]
    assert (cfg["decay"],cfg["minimum_mass"],cfg["alarm_limit"])==(DECAY,MIN_EVIDENCE,ERROR_LIMIT)
    with ProcessPoolExecutor(5) as pool:
        for cohort,seeds in SETS.items():
            assert list(seeds)==CFG["cohorts"][cohort]
            records=list(pool.map(check,seeds))
            totals={k:np.sum([r[k] for r in records],axis=0).tolist() for k in records[0]}
            assert CFG["counts"][cohort]==totals
            print(cohort,totals,flush=True)
