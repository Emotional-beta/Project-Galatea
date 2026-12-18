"""Confirm that 001-B can start again from the exact same conditions."""
import json
from functools import partial
import numpy as np
from experiment import HERE, RESULTS, make, run
from memory_net import EventNet, MemoryNet


def verify():
    cfg = json.loads((HERE / "baseline-001b-v1.json").read_text(encoding="utf-8"))
    parent = json.loads((HERE / cfg["parent"]).read_text(encoding="utf-8"))
    assert all(parent["world"][k] == v for k, v in cfg["body"].items())
    for p in cfg["policies"]:
        factory = partial({"make":make, "MemoryNet":MemoryNet, "EventNet":EventNet}[p["factory"]], **p["options"])
        for i, seed in enumerate(cfg["main_seeds"]):
            d,_ = run(p["name"], cfg["world"]["mode"], seed, cfg["n"], cfg["horizon"], factory=factory)
            with np.load(RESULTS / f"{p['archive']}-{seed}.npz") as archive:
                for k in ("food", "death", "arrival", "pick", "first", "second", "third", "portions", "eaten", "alive"):
                    np.testing.assert_array_equal(d[k], archive[f"{p['case']}_{k}"])
            assert d["alive"].sum() == p["alive"][i]
            print(seed, p["archive"], p["alive"][i])


if __name__ == "__main__":
    verify()
