"""Post-hoc challenge: does earlier sensitivity generalize beyond the norm of v?"""
from time import perf_counter
import sys
from common import TRAIN, TEST, OUT, csv, np, Results, sources, write, dump
from transfer import data, read, center


def adjusted(seed,n,norms=None):
    x,y,p = data(seed,n)
    x["HVS"] = np.column_stack((x["HV"],x["S"]))
    length = np.linalg.norm(p.y.v,axis=1)
    assert (length>0).all()
    if norms is None:
        norms = np.median(length.reshape(3,n),axis=1)
    p.y.v *= (np.repeat(norms,n)/length)[:,None]
    np.testing.assert_allclose(np.linalg.norm(p.y.v,axis=1),np.repeat(norms,n),rtol=1e-14)
    moved = np.column_stack((read(p,"wood"),read(p,"stone")))
    np.testing.assert_array_equal(y[:,[2,5]],moved[:,[2,5]])
    return x, {"natural":y[:,[0,3]],"normalized":moved[:,[0,3]]}, p, norms


def estimate(train, test, stats, prior):
    p = test[2]
    stats.start(p)
    for target,y in train[1].items():
        truth = test[1][target]
        m = center(y)
        errors = {}
        for model in ("H","HS","HV","HVS"):
            x = train[0][model]
            mean = center(x)
            scale = (x-mean).std(0)
            scale[scale==0] = 1.
            z = (x-mean)/scale
            coef = np.linalg.solve(z.T@z+.1*len(x)*np.eye(x.shape[1]),z.T@(y-m))
            guess = m + ((test[0][model]-mean)/scale)@coef
            errors[model] = guess-truth
        for col, task in enumerate(("wood","stone")):
            for metric,fn in [("mse",np.square), ("mae",np.abs)]:
                loss = {k:fn(e[:,col]) for k,e in errors.items()}
                if target=="natural" and prior and metric=="mse":
                    for model in ("H","HS","HV"):
                        np.testing.assert_allclose(loss[model].mean(), prior[p.seed,task,model],
                                                   atol=1e-15,rtol=0)
                stats.add(target,task+"_"+metric,44,dict(**loss,
                          add_test=loss["H"]-loss["HS"],add_norm=loss["H"]-loss["HV"],
                          test_after_norm=loss["HV"]-loss["HVS"],level=truth[:,col]))


def main(pilot):
    start = perf_counter()
    sources()
    n = 8 if pilot else 256
    prior = {}
    if not pilot:
        with (OUT/"transfer.csv").open(encoding="utf-8") as fp:
            prior = {(int(r["seed"]),r["probe"].split("_")[0],r["condition"]):float(r["mean"])
                     for r in csv.DictReader(fp) if r["metric"]=="mse" and r["probe"].endswith("TV")}
    stats = Results()
    train = adjusted(TRAIN,n)
    for seed in ([TRAIN] if pilot else TEST):
        estimate(train, adjusted(seed,n,train[-1]),stats,prior)
        print(seed, round(perf_counter()-start,1),flush=True)
    if not pilot:
        write("strength",stats.stats)
        dump("norms",dict(zip(("stable","replay","change"),train[-1].tolist())))


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--pilot"]):
        raise SystemExit("usage: strength.py [--pilot]")
    main(bool(sys.argv[1:]))
