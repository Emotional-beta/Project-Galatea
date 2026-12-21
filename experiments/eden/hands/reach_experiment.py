"""004-F. Fix the implementation before the first chance to move the tray."""
import argparse
from reach_base import *
from reach_life import lives
from reach_score import score


def lock():
    check_snapshot(PLAN)
    if not CODE.exists():
        assert not any(period(b).exists() for b in range(BLOCKS))
        files = [ROOT/k for k in ("reach_experiment.py","reach_life.py","reach_house.py",
                "reach_peers.py","reach_score.py","test_reach.py","elders_neighbors.py",
                "visit_baseline.py","entry.py","meeting.py","follow.py","episodes_b.py",
                "../unmet/g_life.py","../afterwork/f_life.py","../table/d_life.py",
                "../table/public_floor.py","../relay/c_life.py","../recognize/e_life.py",
                "../window/frames.py","../window/flowers.py","../purpose/touch.py",
                "elder.json","young.json","../response/config.json")]
        snapshot(CODE,[PLAN,*files])
    check_snapshot(CODE)
    print("Locked",CODE,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions")
    p = argparse.ArgumentParser()
    p.add_argument("stage",choices=("plan","live","score","run"))
    p.add_argument("--workers",type=int,default=10)
    args = p.parse_args()
    if args.stage=="plan":
        lock()
    if args.stage in ("run","live"):
        lives(args.workers)
    if args.stage in ("run","score"):
        score(min(4,args.workers))
