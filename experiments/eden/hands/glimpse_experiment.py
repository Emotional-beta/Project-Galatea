"""004-H. Continue once, verify the physical and personal records, then evaluate predictions."""
import argparse
import time
from glimpse_base import (G,PRIOR,ROOT,PLAN,CODE,LIVED,SCORED,AUDITED,OUT,assign,
                          roster,snapshot,check_snapshot)
from glimpse_life import lives
from glimpse_audit import audit
from glimpse_score import score

INHERITED = (G.CODE,G.OUT/"order-code.sha256",G.OUT/"analysis-code-v2.sha256")
SOURCES = ("glimpse_base","glimpse_life","glimpse_elders","glimpse_experiment",
           "glimpse_score","glimpse_replay","glimpse_old","glimpse_window",
           "glimpse_panel","glimpse_audit","test_glimpse","test_glimpse_elders",
           "test_glimpse_score","test_glimpse_panel","test_glimpse_old",
           "test_glimpse_window","test_glimpse_replay","canopy_frozen","canopy_motor",
           "visit_health","visit_child","neighbor_eye","neighbor_life")


def preflight():
    for f in (PRIOR,PLAN,*INHERITED):
        check_snapshot(f)
    assert roster()==assign()
    files = [ROOT/(f+".py") for f in SOURCES]
    assert all(f.is_file() for f in files)
    return files


def plan():
    files = preflight()
    if not CODE.exists():
        snapshot(CODE,[PLAN,*INHERITED,*files])
    check_snapshot(CODE)
    print("Implementation fixed",CODE,flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["preflight","plan","run","live","audit","score"])
    parser.add_argument("--workers",type=int,default=9)
    args = parser.parse_args()
    t = time.perf_counter()
    if args.action=="preflight":
        print(len(preflight()),"individual source files checked")
        return
    if args.action=="plan":
        plan()
        return
    assert args.workers>0
    for f in (PLAN,CODE,*INHERITED):
        check_snapshot(f)
    if args.action in ("run","live"):
        lives(args.workers)
        print("Lives elapsed",round(time.perf_counter()-t,1),flush=True)
    if args.action in ("run","audit","score"):
        check_snapshot(LIVED)
        if not AUDITED.exists():
            files = audit(args.workers)
            snapshot(AUDITED,[PLAN,CODE,LIVED,*files])
        check_snapshot(AUDITED)
        print("Audit complete",round(time.perf_counter()-t,1),flush=True)
    if args.action in ("run","score"):
        if not SCORED.exists():
            files = score(args.workers)
            snapshot(SCORED,[LIVED,AUDITED,*files])
        check_snapshot(SCORED)
        print("Scored",round(time.perf_counter()-t,1),flush=True)


if __name__=="__main__":
    main()
