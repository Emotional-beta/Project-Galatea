"""Check saved states and replay the third group's choices and survival from memory."""
import json
import numpy as np
from cohort import Start,ROOT,OUT,ORIGINAL,REPEAT,DEV
from door_task import trial,make
from pairing import LINKS
from followup import curriculum
from learn import initial

cfg=json.loads((ROOT/"baseline-001e-v1.json").read_text(encoding="utf-8"))


def verify():
    parent=json.loads((ROOT/cfg["parent"]).read_text(encoding="utf-8"))
    assert cfg["original"]==list(ORIGINAL)==parent["controlled"]["seeds"]
    assert cfg["irregular"]==list(REPEAT)
    assert sum(w.size for w in initial(1,1))==cfg["third"]["parameters"]
    for i,seeds in enumerate((ORIGINAL,REPEAT)):
        totals={k:np.zeros(2,dtype=int) for k in cfg["check"]}
        n=0
        for s in seeds:
            b=Start(s)
            n+=b.n
            for v in (*LINKS,"middle"):
                with np.load(OUT/f"doors-{s}-{v}.npz") as z:
                    t=z["track"][:,1]
                    f=z["forecast"][:,1]
                    for arm in (0,1):
                        model=make(b,v,arm)
                        values,track=trial(b,model,"once")
                        np.testing.assert_allclose(values,f[arm],atol=1e-9)
                        np.testing.assert_array_equal(track,t[arm])
                    if v in totals:
                        totals[v]+=t[:,:,7,0].sum(1,dtype=int)
                    if v=="middle":
                        totals["middle_once_alive"]+=t[:,:,-1,3].sum(1,dtype=int)
                        _,gates=curriculum(s,b.n,v)
                        assert not gates[:,:4,26:38].any() and (gates.sum(2)==52).all()
        assert cfg["n_eligible"][i]==n
        for key,value in totals.items():
            assert value.tolist()==cfg["check"][key][i],(key,value)
        print(n,"verified",totals,flush=True)


if __name__=="__main__":
    verify()
