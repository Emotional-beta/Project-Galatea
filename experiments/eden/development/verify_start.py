"""Check the preserved starts and rerun a full controlled batch in a temporary folder."""
from contextlib import redirect_stdout
from tempfile import TemporaryDirectory
import io
import json
import argparse
from pathlib import Path
import numpy as np
import orchard
from free.free_life import SEEDS, PLANS, START, STOP, ADULT, END
from sensitivity import HELD
from frequency import BATCHES
from choice_rules import COHORT, initialize
from replica import SEEDS as REPEAT, schedules
from free.free_life import develop
from free.transfer.live_transfer import NEW


def verify(full=False):
    root=orchard.HERE
    cfg=json.loads((root/"baseline-001d-v1.json").read_text(encoding="utf-8"))
    parent=json.loads((root/cfg["parent"]).read_text(encoding="utf-8"))
    assert cfg["inherited"]==parent["general"]
    n=cfg["natural"]
    assert list(SEEDS)==n["seeds"] and list(NEW)==n["replication"]
    assert [START,STOP,ADULT,END]==[n[k] for k in ("begin","end","adult","last")]
    for g in ("cluster","scatter"):
        assert list(PLANS[g])==n[g]
    for series,key in ((HELD,"probe_seeds"),(BATCHES,"frequency_seeds"),(COHORT,"rule_seeds")):
        assert list(series)==cfg[key]
    for series,expected in zip((SEEDS,NEW),n["shared_adults"]):
        count=0
        for seed in series:
            with np.load(root/"free"/"transfer"/f"transfer-{seed}.npz") as z:
                count+=int(z["both"].sum())
        assert count==expected
    spec=cfg["controlled"]
    assert spec["seeds"]==list(orchard.SEEDS)
    reader=orchard.Reader(1,1)
    assert reader.rate==cfg["predictor"]["learning_rate"]
    assert sum(v.size for v in (reader.u,reader.w,reader.b))==cfg["predictor"]["parameters"]
    base=orchard.OUT
    counts={k:np.zeros(4,int) for k in orchard.JUVENILE}
    for i,seed in enumerate(orchard.SEEDS):
        filename=f"orchard-{seed}.npz"
        with np.load(base/filename) as old:
            for k in counts:
                counts[k]+=np.array([old[f"{k}_once_alt"].sum()]+[old[f"{k}_{m}_alive"].sum() for m in ("normal","once","reverse")])
            assert old["eligible"].sum()==spec["eligible"][i]
            if not full and i>0:
                continue
            with TemporaryDirectory() as folder:
                try:
                    orchard.OUT=Path(folder)
                    with redirect_stdout(io.StringIO()):
                        orchard.run(seed)
                    with np.load(orchard.OUT/filename) as now:
                        assert set(old.files)==set(now.files)
                        for key in old:
                            np.testing.assert_array_equal(now[key],old[key])
                    print("matched",seed,len(old.files),"fields",flush=True)
                finally:
                    orchard.OUT=base
    for k,totals in counts.items():
        assert totals.tolist()==[spec["alt_after_miss"][k]]+spec["survival"][k]
    check_replica(full)
    print("cohorts, predictor and conditions matched")


def check_replica(full=False):
    base=orchard.OUT
    cfg=json.loads((orchard.HERE/"baseline-001d-v1.json").read_text(encoding="utf-8"))
    assert list(REPEAT)==cfg["replica_seeds"]
    from copy import deepcopy
    from collections import Counter
    for version in (cfg["inherited"],cfg["candidate"]["name"]):
        totals=Counter()
        for seed in REPEAT:
            selected=full or seed==REPEAT[0]
            if selected:
                b=initialize(seed,version).grow(START)
            with np.load(base/f"replica-{seed}.npz") as archive:
                for arm,plan in schedules(seed).items():
                    pref=f"{version}_{arm}_"
                    totals[arm]+=int(archive[pref+"adult"].sum())
                    if selected:
                        d=develop(deepcopy(b),plan)
                        for field in ("adult","misses","energy","opportunities"):
                            np.testing.assert_array_equal(d[field],archive[pref+field])
        for arm in totals:
            assert totals[arm]==cfg["replica_adults"][arm][version]
        print(version,"adults",totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--full",action="store_true")
    verify(p.parse_args().full)

