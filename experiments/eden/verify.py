"""Reproduce every individual field and every curve from the saved inputs."""
import csv
import sys
from zipfile import ZipFile

import numpy as np

from run import simulate, trials
from summarize import ROOT, SUITES


def verify(suites):
    with ZipFile(ROOT / "lives.zip") as z:
        for suite in suites:
            cases = trials(suite)
            for trial in cases:
                path = ("replica/" if suite == "replication" else "raw/") + trial.key
                with z.open(path + ".npz") as record, np.load(record) as data:
                    n = len(data["food"])
                    again, curve, _ = simulate(trial, n, int(data["seed"]))
                    assert set(again) == set(data.files) - {"seed"}
                    for key, values in again.items():
                        np.testing.assert_array_equal(values, data[key], err_msg=path+" "+key)
                stored = csv.DictReader(z.read(path + ".csv").decode().splitlines())
                assert curve == [{k: int(v) for k, v in row.items()} for row in stored], path
            print(f"Matched {len(cases)} {suite} cells, all fields and curves", flush=True)


if __name__ == "__main__":
    verify(sys.argv[1:] or SUITES)
