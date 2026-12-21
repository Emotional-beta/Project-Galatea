"""004-D. Freeze all observer-local predictions before starting any child test day."""
import argparse

from meeting import snapshot
from neighbor_life import (BEGIN, CUT, END, DAY, NATURAL, LAYOUTS, B, Y, ROOT, OUT,
                           CODE, LOCK, JOBS, read, csvout, run_jobs, check_snapshot,
                           token, life, target)
from neighbor_eye import people, watch

FROZEN = OUT/"frozen.sha256"
FINAL = OUT/"observations.sha256"


def plan():
    for path in (LOCK,B/"implementation.sha256",B/"end.sha256",B/"supplement.sha256"):
        check_snapshot(path)
    assert (BEGIN,CUT,END) == (781*DAY,805*DAY,821*DAY)
    if not CODE.exists():
        people_file = OUT/"roster.csv"
        rows = [r for seed in Y["seeds"] for r in people(seed)]
        assert len(rows)==384 and len(set(r["cluster"] for r in rows))==96
        csvout(people_file,rows)
        files = [ROOT/name for name in (
            "neighbors.py","neighbor_life.py","neighbor_eye.py","neighbor_score.py",
            "neighbor_stats.py","test_neighbors.py","episodes_b.py","sight.py",
            "yard_b.py","sensation.py","pending.py","apprentice.py","follow.py",
            "device.py","young.py","meeting.py","../days/daylife.py",
            "../days/results/diet.npz","../days/results/half-future.npz",
            "../purpose/touch.py","../window/common.py","../recognize/cues.py")]
        snapshot(CODE,[LOCK,B/"implementation.sha256",people_file,*files])
    check_snapshot(CODE)


def training(job):
    return [watch(life(token(*job),c,"learn"),"learn") for c in NATURAL]


def testing(job):
    return [watch(life(token(*job),c,"test"),"test") for c in NATURAL+LAYOUTS]


def run(stage,workers):
    check_snapshot(LOCK)
    check_snapshot(CODE)
    first = stage == "learn"
    previous,seal = (CODE,FROZEN) if first else (FROZEN,FINAL)
    check_snapshot(previous)
    if seal.exists():
        check_snapshot(seal)
        print("Already recorded",seal)
        return
    assert first or len(read(OUT/"learning.csv"))==27
    if first:
        assert not any(target(c,"test").exists() for c in NATURAL+LAYOUTS)
    records = [row for job in run_jobs(training if first else testing,JOBS,workers)
               for row in job]
    assert len({(r["condition"],r["file"]) for r in records}) == (27 if first else 45)
    table = OUT/("learning.csv" if first else "archives.csv")
    csvout(table,records)
    files = [table,previous]
    if first:
        files.extend(target(c,"learn")/kind/token(*job)
                     for c in NATURAL for kind in ("forecast","social") for job in JOBS)
    check_snapshot(CODE)
    check_snapshot(previous)
    snapshot(seal,files)
    check_snapshot(seal)
    print(stage,"sealed",len(records),seal)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","learn","test"))
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    if args.stage == "plan":
        plan()
    else:
        run(args.stage,args.workers)
