"""Continue day 338 with a new panel book and the resident's existing senses."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

# Eden also imports a top-level 'life'. Use the qualified apprentice module.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from experiments.matter.apprentice import life
from garden_adapter import bind

START = 338
SOURCES = [life.ROOT / str(i) / f"day{START}.npz" for i in range(len(life.PEOPLE))]
ROOT = life.visits.OUT / "panel" / "lives"


def run_branch(branch, root=ROOT, days=112, segment=56, resume=False, workshop=None):
    if workshop is None:
        from freeplay import PanelWorkshop
        workshop = PanelWorkshop
    # Reuse the original segment loop with private bindings, just as Eden does
    # for gestures. identity() still reads the original day-226 filenames.
    # The first segment also uses restore_person to preserve tactile history.
    run = bind(life.run_branch, START=START, PEOPLE=SOURCES,
               load_person=life.restore_person, Workshop=workshop)
    return run(branch, root, days, segment, resume)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for source in SOURCES:
        if not source.is_file():
            raise FileNotFoundError(source)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(run_branch, resume=args.resume), range(len(SOURCES))))
    life.save_rows(ROOT / "summary.csv", rows)
    total = dict(branches=len(rows), days=sum(r["days"] for r in rows),
                 alive=sum(r["alive"] for r in rows), **life.totals(rows))
    life.save_rows(ROOT / "total.csv", [total])
    print(total)


if __name__ == "__main__":
    main()
