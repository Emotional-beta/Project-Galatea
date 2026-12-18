"""Query fresh-fruit policies, without acting on the islands."""
from copy import deepcopy
import numpy as np

from bridge_record import ARMS, HERE, SEEDS, Reader, stream
from summarize_free import save


def query(z, f):
    z = deepcopy(z)
    z.fresh()
    valid = np.ones(len(f), bool)
    for _ in range(6):
        z.see(f, valid, valid)
    normal = deepcopy(z)
    normal.see(f, valid, valid)
    z.see(f, ~valid, valid)
    return np.stack((normal.policy(f), z.policy(f)))


def read(initial, f, sequences):
    z = deepcopy(initial)
    for i in range(max(map(len, sequences))):
        code = np.array([s[i] if i<len(s) else 0 for s in sequences])
        # Reader's half-count diagnostics are discarded by fresh before use.
        z.see(np.maximum(0, code-1)//2, (code>0) & (code%2==0), code>0)
    return query(z, f)


def match(a, b, rng):
    """Subsample each color x observed outcome cell to the lesser count."""
    pair = [a, b]
    keep = [np.ones(len(s), bool) for s in pair]
    for code in range(1,5):
        indices = [np.flatnonzero(s == code) for s in pair]
        limit = min(map(len, indices))
        for idx, mask in zip(indices, keep):
            if len(idx)>limit:
                mask[rng.choice(idx, len(idx)-limit, replace=False)] = False
    x, y = [s[m] for s,m in zip(pair,keep)]
    np.testing.assert_array_equal(np.bincount(x), np.bincount(y))
    return x, y


def measure(seed):
    with np.load(HERE / f"free-{seed}.npz") as archive:
        mask = archive["cluster_adult"] & archive["scatter_adult"]
        full = (archive["cluster_opportunities"]>=24) & (archive["scatter_opportunities"]>=24)
    with np.load(HERE / f"observed-{seed}.npz") as logged:
        seq = [[row[row>0] for row in logged[k][mask]] for k in ARMS]
    f = stream(seed,40).integers(2,size=len(mask))[mask]
    z = Reader(seed)
    for key in ("w","u","b"):
        setattr(z,key,getattr(z,key)[mask])
    z.r = np.arange(len(f))
    z.fresh()
    d = dict(seed=np.full(len(f), seed), island=np.flatnonzero(mask), full=full[mask])
    for arm, rows in zip(ARMS, seq):
        d[arm+"_n"] = np.array(list(map(len,rows)))
        d[arm+"_rises"] = np.array([np.sum(s%2==0) for s in rows])
    def store(name, p):
        for arm, scores in zip(ARMS, p):
            d[name+"_"+arm+"_normal"], d[name+"_"+arm+"_loss"] = scores
    store("all", [read(z,f,s) for s in seq])
    # New fruit has its own weights, equal to the person's original draw.
    store("separate", [query(z,f) for _ in ARMS])
    matched = []
    rng = stream(seed,81)
    for _ in range(16):
        reduced = list(zip(*(match(a,b,rng) for a,b in zip(*seq))))
        matched.append([read(z,f,s) for s in reduced])
    store("matched", np.mean(matched,axis=0))
    d["matched_n"] = np.array(list(map(len,reduced[0])))
    return d


def reports(d):
    for stage,mask in (("adults", np.ones_like(d["full"])), ("full24", d["full"])):
        for name in ("all","matched","separate"):
            means = {}
            changes = []
            for arm in ARMS:
                normal, loss = [d[f"{name}_{arm}_{k}"] for k in ("normal","loss")]
                for k, val in (("normal",normal),("loss",loss),("change",loss-normal)):
                    means[arm+"_"+k] = 100*val[mask].mean()
                changes.append(loss-normal)
            diff = 100*(changes[0]-changes[1])
            if name=="separate":
                assert not diff.any()
            point = diff[mask].mean()
            leave = np.array([diff[mask & (d["seed"]!=s)].mean() for s in SEEDS])
            radius = 2.364624*np.sqrt(7/8*np.sum((leave-leave.mean())**2))
            yield dict(stage=stage, model=name, pairs=mask.sum(), **means, pp=point,
                       low=point-radius, high=point+radius,
                       **{str(s):diff[mask & (d["seed"]==s)].mean() for s in SEEDS})


if __name__=="__main__":
    batches = list(map(measure, SEEDS))
    data = {k:np.concatenate([d[k] for d in batches]) for k in batches[0]}
    np.savez_compressed(HERE / "bridge.npz", **data)
    save("bridge.csv", list(reports(data)))
    for k in ("cluster_n","scatter_n","cluster_rises","scatter_rises","matched_n"):
        print(k, data[k].mean())
