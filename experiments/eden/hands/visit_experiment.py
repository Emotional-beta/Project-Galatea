"""004-E. Fix the live implementation, then run hosts, exact replay and scoring."""
import argparse
from visit_base import *
import visit_world
import visit_record
import visit_score


def plan():
    check_snapshot(PLAN)
    if not CODE.exists():
        assert not (OUT/"elder_periods.csv").exists()
        assert not any(seniors(b).exists() for b in range(BLOCKS))
        sources = [ROOT/k for k in (
            "visit_experiment.py","visit_world.py","visit_record.py","visit_score.py",
            "visit_probe.py","visit_stats.py","test_visits.py","elders_neighbors.py",
            "elder.py","entry.py","../recognize/e_life.py","../table/d_life.py")]
        snapshot(CODE,[PLAN,*sources])
    check_snapshot(CODE)
    print("Locked",CODE,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("plan","elders","children","score","run"))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    if args.stage=="plan":
        plan()
    if args.stage in ("elders","run"):
        visit_world.run(args.workers)
    if args.stage in ("children","run"):
        visit_record.run(args.workers)
    if args.stage in ("score","run"):
        visit_score.run(min(args.workers,5))
