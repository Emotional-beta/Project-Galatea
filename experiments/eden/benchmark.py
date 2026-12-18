"""Measure complete batch simulations in the same process, excluding archive I/O."""
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

from run import Trial, save_csv, simulate


def benchmark():
    torch.set_num_threads(2)
    models = ("B", "table", "A", "C", "rnn")
    for model in models:
        simulate(Trial(model, 3, 120), 16, 528)

    rows = []
    with ZipFile("results/lives.zip") as archive:
        for repeat in range(3):
            for model in np.random.default_rng(317 + repeat).permutation(models):
                trial = Trial(str(model), 3, 120)
                start = perf_counter()
                data, _, _ = simulate(trial, 1024, 20261218)
                elapsed = perf_counter() - start
                with archive.open("raw/" + trial.key + ".npz") as f, np.load(f) as saved:
                    for k, value in data.items():
                        np.testing.assert_array_equal(value, saved[k])
                steps = int(np.where(data["survived"], trial.horizon, data["death"]).sum())
                rows.append(dict(model=model, repeat=repeat+1, live_steps=steps,
                                 seconds=round(elapsed, 5),
                                 live_steps_per_second=round(steps / elapsed)))
    return rows


if __name__ == "__main__":
    save_csv(Path("results/throughput.csv"), benchmark())
