"""Read-only integrity and checkpoint checks for the 001 baseline."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EDEN = HERE.parents[1]
DAYS = EDEN / "days"
sys.dont_write_bytecode = True


def verify():
    entries = (HERE / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    files = set()
    for line in entries:
        digest, name = line.split("  ")
        path = EDEN / name
        content = path.read_bytes()
        # Git may check out the two tracked text files with Windows line endings.
        if path.suffix in (".py", ".json"):
            content = content.replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch: {name}")
        files.add(path)
    if len(files) != 47 or len(entries) != len(files):
        raise ValueError("Expected 47 distinct files")

    sys.path.insert(0, str(DAYS))
    from daylife import DAY, Days, future_weights, weights

    config = json.loads((DAYS / "baseline-001p-v1.json").read_text(encoding="utf-8"))
    if config["id"] != "eden-001p-v1" or DAY != 144:
        raise ValueError("Unexpected baseline or day length")
    if weights()["rnn.weight_hh_l0"].shape != (96, 32):
        raise ValueError("Unexpected diet GRU")
    for half in (True, False):
        if future_weights(half)["0.weight"].shape != (64, 5):
            raise ValueError(f"Unexpected future network: half={half}")

    def checkpoint(path, day, half):
        p = Days.load(path)
        params = (p.burn, p.retuned, p.stride, p.sleep_tau, p.stop_cost, getattr(p, "schedule", None))
        expected = (.5, True, 8, 3.5, .1, "bothPause") if half else (1., False, 1, 4.2, 0., None)
        if path not in files or params != expected or (p.tick, p.arm, p.seed, p.mode) != (day*DAY, arm, seed, "steady"):
            raise ValueError(f"Unexpected checkpoint: {path}")
        if seed == 12301:
            np.testing.assert_array_equal(p.ids, [609])
        elif len(p.ids) != 256 or len(np.unique(p.ids)) != 256:
            raise ValueError(f"Unexpected cohort: {path}")
        return p.ids

    for arm in ("stable", "replay", "change"):
        for seed in (12908, 15311, 12307, 12301):
            key = f"{arm}-{seed}.npz"
            ids = checkpoint(DAYS / "results" / f"end-bothPause-b0500-{key}", 30, True)
            later = checkpoint(EDEN / "wishes/natural/results" / f"end-{key}", 44, True)
            np.testing.assert_array_equal(later, ids, err_msg=key)
            if seed != 12307:
                steady = checkpoint(DAYS / "results" / f"end-steady-{key}", 30, False)
                np.testing.assert_array_equal(steady, ids, err_msg=key)
            if seed != 12301:
                path = EDEN / "affect/results" / f"life-{key}"
                with np.load(path, allow_pickle=False) as log:
                    np.testing.assert_array_equal(log["ids"], ids, err_msg=key)
                    if path not in files or log["body"].shape != (len(ids), 7*DAY, 3):
                        raise ValueError(f"Unexpected life log: {path}")
    print("001 OK: 47 SHA256 checks, 33 checkpoints, 9 life logs")


if __name__ == "__main__":
    verify()
