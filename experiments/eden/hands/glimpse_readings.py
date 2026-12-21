"""004-H. Extra readings on the one frozen set of histories. No new living branches."""
import argparse
import time
from glimpse_base import OUT, ROOT, CODE, LIVED, SCORED, AUDITED, check_snapshot, snapshot
from glimpse_layers import layers
from glimpse_trace import readings

PLAN = OUT/"readings-plan.sha256"
IMPL = OUT/"readings-code.sha256"
DONE = OUT/"readings.sha256"


def plan():
    for f in (CODE,PLAN):
        check_snapshot(f)
    if not IMPL.exists():
        snapshot(IMPL,[PLAN,*(ROOT/(k+".py") for k in
                        ("glimpse_layers","glimpse_trace","glimpse_readings",
                         "test_glimpse_layers","test_glimpse_trace"))])
    check_snapshot(IMPL)


def run(workers):
    for f in (CODE,LIVED,AUDITED,SCORED,PLAN,IMPL):
        check_snapshot(f)
    start = time.perf_counter()
    if not DONE.exists():
        files = readings()
        print("Trace and visible feedback checked",round(time.perf_counter()-start,2),flush=True)
        files += layers(workers)
        snapshot(DONE,[IMPL,SCORED,*files])
    check_snapshot(DONE)
    print("Layers checked",round(time.perf_counter()-start,2),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["plan","run"])
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    if args.action=="plan":
        plan()
    else:
        run(args.workers)
