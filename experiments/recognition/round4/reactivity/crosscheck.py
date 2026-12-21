"""Optional read-only comparison with existing transfer.py measurements."""
from score import read, np, HERE, TEST, TRAIN
from replay import ROUTE
import sys

for seed in tuple(map(int, sys.argv[1:])) or TRAIN + TEST:
    values = read(seed)
    for phase, key in (("ask", "reset"), ("original", "base100D")):
        files = list((HERE.parent/"cache").glob(f"{phase}-{seed}-*.npz"))
        assert len(files) == 1, files
        with np.load(files[0]) as f:
            np.testing.assert_array_equal(f["ids"], values["ids"][::3, 0])
            expected = f["val"][:, ROUTE if phase == "ask" else np.arange(8)]
            np.testing.assert_allclose(expected, values[key], atol=1e-12, rtol=0)
    print(seed, "matched")
