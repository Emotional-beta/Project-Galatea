"""A novel food reversal and long-life tests on new worlds, never resetting the resident."""
import csv
from datetime import datetime, timezone
from functools import partial
from time import perf_counter

import numpy as np

from experiment import RESULTS, run
from rehearsal import Rehearsal
from memory_net import EventNet, MemoryNet

HELD_OUT = (412181, 412182)
MODELS = {
    "A": ("A", None),
    "C": ("C", None),
    "B": ("B", None),
    "table": ("both", partial(Rehearsal, timing="aligned", replay=6)),
    "network": ("both", partial(MemoryNet, timing="aligned", replay=6)),
    "history": ("both", partial(EventNet, rule="history", replay=6)),
}


def measure(seed, long=False, nutrition=10):
    rows, arrays = [], {}
    prefix = "long" if long else "transfer" if nutrition == 10 else f"nutrition{nutrition}"
    for label, (policy, factory) in MODELS.items():
        if long and label == "B":
            continue
        for changed in ([False] if long or nutrition != 10 else [False, True]):
            start = datetime.now(timezone.utc).isoformat()
            tic = perf_counter()
            d, _ = run(policy, seed=seed, factory=factory, horizon=2048 if long else 512,
                       reverse_at=256 if changed else None, nutrition=nutrition)
            alive256 = (d["death"] > 256) | (d["death"] == 0)
            if not changed:
                base = d
            else:
                for key in ("pre_good", "pre_eaten", "food", "arrival", "pick"):
                    if key in ("arrival", "pick"):
                        np.testing.assert_array_equal(np.minimum(base[key], 256) * (base[key] <= 256),
                                                      np.minimum(d[key], 256) * (d[key] <= 256))
                    else:
                        np.testing.assert_array_equal(base[key], d[key])
                np.testing.assert_array_equal(base["death"] * (base["death"] <= 256),
                                              d["death"] * (d["death"] <= 256))
            i = len(rows)
            row = dict(seed=seed, case=i, model=label, switch=int(changed), n=len(alive256),
                       alive256=int(alive256.sum()),
                       alive512=int(((d["death"] > 512) | (d["death"] == 0)).sum()),
                       alive_end=int(d["alive"].sum()),
                       late8=int((d["alive"] & (d["late"] >= 8)).sum()),
                       next10_8=int((d["post_10_good"] >= 8).sum()),
                       ever_good_after=int((d["first_new"] > 0).sum()),
                       **{key: int(d[key].sum()) for key in ("pre_eaten", "pre_good", "post_eaten",
                                                            "post_good", "late_eaten", "late")},
                       utc_start=start, elapsed_s=round(perf_counter()-tic,3))
            print(seed, label, changed, row["alive256"], row["alive_end"], row["next10_8"], flush=True)
            rows.append(row)
            arrays.update({f"{i}_{k}": v for k,v in d.items()})
    with (RESULTS/f"{prefix}-{seed}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(RESULTS/f"{prefix}-{seed}.npz", **arrays)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--long", action="store_true")
    mode.add_argument("--nutrition", type=int, choices=(6, 8, 10), default=10)
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    for seed in (args.seeds or HELD_OUT):
        measure(seed, args.long, args.nutrition)
