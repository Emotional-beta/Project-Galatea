"""004-G. Freeze a single calendar, continue paired lives, score and audit."""
import argparse
import time
from canopy_base import (OUT,ROOT,PLAN,CODE,LIVED,SCORED,AUDITED,snapshot,check_snapshot,
                         verify_entry,roster,assign)
from canopy_life import lives
from canopy_score import score
from canopy_audit import audit


def plan():
    check_snapshot(PLAN)
    assert roster()==assign()
    if not CODE.exists():
        files = [ROOT/f for f in ("canopy_base.py","canopy_net.py","canopy_sense.py",
            "canopy_choice.py","canopy_life.py","canopy_elders.py","canopy_experiment.py",
            "canopy_score.py","canopy_audit.py","test_canopy.py","test_canopy_net.py",
            "test_canopy_score.py","visit_world.py","visit_peers.py","visit_stats.py",
            "visit_baseline.py","visit_base.py","elders_neighbors.py","../relay/c_life.py",
            "../afterwork/workshop.py","../unmet/g_life.py","../table/room.py",
            "../response/motion.py","../afterwork/f_life.py","../window/flowers.py")]
        snapshot(CODE,[PLAN,*files])
    check_snapshot(CODE)
    print("Implementation fixed",CODE,flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["plan","run","live","score","audit"])
    parser.add_argument("--workers",type=int,default=10)
    args = parser.parse_args()
    t = time.perf_counter()
    if args.action=="plan":
        plan()
        return
    for f in (PLAN,CODE):
        check_snapshot(f)
    if args.action in ("run","live"):
        lives(args.workers)
        print("Lives elapsed",round(time.perf_counter()-t,1),flush=True)
    if args.action in ("run","score","audit"):
        check_snapshot(LIVED)
        if not SCORED.exists():
            files = score(args.workers)
            snapshot(SCORED,[LIVED,*files])
        check_snapshot(SCORED)
        print("Scored",round(time.perf_counter()-t,1),flush=True)
    if args.action in ("run","audit"):
        if not AUDITED.exists():
            files = audit(args.workers)
            snapshot(AUDITED,[PLAN,CODE,LIVED,SCORED,*files])
        check_snapshot(AUDITED)
        print("Audit complete",round(time.perf_counter()-t,1),flush=True)


if __name__=="__main__":
    main()
