"""Time transfer from the unmodified original D30 fork to D44."""
import sys
from time import perf_counter
from common import (TRAIN, TEST, ARMS, DAY, WASH, EDEN, OUT, Results, stack, check, cohort,
                    apply, assert_matched, histories, scores, delta, np, csv, sources, write)
from daylife import Days

TARGETS = ["TV","act_signed","forecast_signed"]


def early(seed,n):
    arms = []
    for arm in ARMS:
        path = EDEN/"days/results"/f"end-bothPause-b0500-{arm}-{seed}.npz"
        check(path)
        p = Days.load(path)
        assert (p.tick,p.mode,p.schedule,p.arm,p.seed)==(30*DAY,"steady","bothPause",arm,seed)
        assert p.alive.all()
        arms.append(p)
    return stack(arms,n)


def read(p,condition):
    pair,st = histories(p,condition)
    for q in pair:
        apply(q,WASH[:4],*st)
    assert_matched(*pair)
    d = delta(*(scores(q,*st) for q in pair))
    return np.column_stack((d["choice"],-d["wait"],d["predict_signed"]))


def data(seed,n):
    p,today = early(seed,n),cohort(seed,n)
    np.testing.assert_array_equal(p.ids,today.ids)
    memory = p.y.memory.reshape(len(p.ids),15,4)
    frequency = (1+(memory>0).sum(2))/(2+(memory!=0).sum(2))
    h = np.column_stack((p.routine,frequency))
    s = read(p,"wood")
    v = np.linalg.norm(p.y.v,axis=1)[:,None]
    block = np.arange(len(p.ids)).reshape(3,n)
    other = np.roll(block,-1,axis=0).ravel()
    wrong = np.roll(block,1,axis=1).ravel()
    features = dict(G=h[:,:0], H=h, S=s, HS=np.column_stack((h,s)), HV=np.column_stack((h,v)),
                    wrong=np.column_stack((h,s[wrong])), other=np.column_stack((h,s[other])),
                    trained_other=np.column_stack((h,s[other])))
    y = np.column_stack((read(today,"wood"), read(today,"stone")))
    return features,y,today


def center(x):
    means = x.reshape(3,len(x)//3,x.shape[1]).mean(1)
    return np.repeat(means,len(x)//3,axis=0)


def evaluate(train,test,stats,pilot,records):
    features,y,p = test
    stats.start(p)
    n = len(p.ids)//3
    if not pilot:
        with (OUT/"effects.csv").open(encoding="utf-8") as f:
            expected = {(r["condition"],r["metric"]):float(r["mean"]) for r in csv.DictReader(f)
                        if int(r["seed"])==p.seed and r["step"]=="4" and r["probe"]=="home"}
        for i,task in enumerate(("wood","stone")):
            ref = [expected[task,"choice"],-expected[task,"wait"],expected[task,"predict_signed"]]
            np.testing.assert_allclose(y[:,3*i:3*i+3].mean(0), ref, rtol=0, atol=1e-14)
    tr_x, tr_y, _ = train
    errors = {}
    predictions = {}
    for label,x in features.items():
        fit = tr_x["HS" if label in ("wrong","other") else label]
        mx,my = center(fit),center(tr_y)
        if label=="G":
            pred = my
        else:
            scale = (fit-mx).std(0)
            scale[scale==0] = 1.
            z = (fit-mx)/scale
            coef = np.linalg.solve(z.T@z+.1*len(z)*np.eye(z.shape[1]),z.T@(tr_y-my))
            pred = my+((x-mx)/scale)@coef
        predictions[label] = pred
        errors[label] = (y-pred)**2
    for j in range(6):
        task, metric = ("wood","stone")[j//3], TARGETS[j%3]
        for name,d in errors.items():
            e = d[:,j]
            stats.add(name, task+"_"+metric, 44, dict(mse=e, gain_H=errors["H"][:,j]-e,
                      gain_G=errors["G"][:,j]-e, vs_HS=e-errors["HS"][:,j]))
        for i,island in enumerate(p.ids):
            records.append(dict(seed=p.seed, island=island, arm=ARMS[i//n], task=task, target=metric,
                 early_wood=features["S"][i,j%3], observed=y[i,j],
                 **{key:a[i,j] for key,a in predictions.items()}))


def main(pilot):
    sources()
    stats,records = Results(),[]
    start = perf_counter()
    n = 8 if pilot else 256
    training = data(TRAIN,n)
    for seed in ([TRAIN] if pilot else TEST):
        evaluate(training,data(seed,n),stats,pilot,records)
        print(seed,round(perf_counter()-start,1),flush=True)
    if not pilot:
        write("transfer",stats.stats)
        write("predictions",records)


if __name__ == "__main__":
    if sys.argv[1:] not in ([],["--pilot"]):
        raise SystemExit("usage: transfer.py [--pilot]")
    main(bool(sys.argv[1:]))
