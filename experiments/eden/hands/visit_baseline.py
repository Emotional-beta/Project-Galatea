"""004-E. Lock the protocol; run the branches that never see a visiting elder."""
import argparse
import json

from visit_base import *
from visit_child import Children
from visit_peers import update_peers

CHILD_FILES = ("body","tool","raw","predict","window","view","social")


def plan():
    if not PLAN.exists():
        records = check_in()
        csvout(ROSTER,records)
        files = [ROOT/f for f in (
            "VISITS.md","visit_base.py","visit_kernel.py","visit_child.py",
            "visit_peers.py","visit_health.py","visit_baseline.py","test_visit_start.py",
            "neighbor_eye.py","neighbor_life.py","elder.py","device.py","meeting.py",
            "follow.py","apprentice.py","yard_b.py","episodes_b.py","sensation.py","pending.py",
            "young.json","elder.json","../days/daylife.py","../purpose/yard.py","../purpose/touch.py",
            "../response/motion.py","../response/config.json","../window/common.py","../window/frames.py",
            "../recognize/cues.py","../afterwork/workshop.py","../afterwork/f_life.py",
            "../unmet/g_life.py","../relay/c_life.py","../table/room.py","../table/public_floor.py")]
        snapshot(PLAN,[ROSTER,OLD/"end.sha256",OLD/"supplement.sha256",
                       OLD/"elders.csv",OLD/"archives.csv",OLD/"roster.csv",*files])
    check_snapshot(PLAN)
    assert assign()==roster()
    print("visits",len(roster()),"start",BEGIN,"end",END)


def check_files(row):
    dest = folder(row["condition"],int(row["block"]))
    for k in CHILD_FILES:
        assert digest(dest/k/row["file"])==row[k+"_hash"],(k,row["file"])


def children(job,c,b,sky=None,check=None):
    name = token(*job)
    dest = folder(c,b)
    flag = dest/"done"/(name+".json")
    lock = digest(PLAN if c in ("blind","short","split") else CODE)
    if flag.exists():
        r = json.loads(flag.read_text(encoding="utf8"))
        assert r["code"]==lock and r["condition"]==c and r["block"]==b
        check_files(r)
        return r
    group = Children(*job,c,b)
    if sky is None:
        assert c in ("blind","short","split")
        sky = np.full((len(group.p.ids),SPAN),9,"i1")
    assert sky.shape==(128,SPAN) and (sky[:,OPEN:]==9).all()
    for j in range(SPAN):
        group.step(j,sky[:,j])
    if check is not None:
        check(group)
    row = group.finish(dest)
    row = dict(update_peers(row),code=lock)
    flag.parent.mkdir(parents=True,exist_ok=True)
    tmp = flag.with_suffix(".tmp")
    tmp.write_text(json.dumps(row),encoding="utf8")
    tmp.replace(flag)
    print(c,b+1,name,row["tick"],flush=True)
    return row


def one(job):
    return [children(job,c,b) for c in ("blind","short","split") for b in range(BLOCKS)]


def baseline(workers):
    check_snapshot(PLAN)
    if BASELINE.exists():
        check_snapshot(BASELINE)
        return
    rows = [r for group in run_jobs(one,JOBS,workers) for r in group]
    assert len(rows)==len(JOBS)*3*BLOCKS
    csvout(OUT/"baseline.csv",rows)
    snapshot(BASELINE,[PLAN,OUT/"baseline.csv"])
    check_snapshot(BASELINE)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","run"))
    parser.add_argument("--workers",type=int,default=7)
    args = parser.parse_args()
    if args.stage=="plan":
        plan()
    else:
        baseline(args.workers)
