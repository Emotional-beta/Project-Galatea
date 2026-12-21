"""Run python -B depth.py --pilot and python -B depth.py."""
from itertools import product
from pathlib import Path
from time import perf_counter
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
import people as p
from people import np

PARAM = p.PROFILES.copy()
PARAM[:32,0] = 8
HIDDEN = PARAM[:32].copy()
HIDDEN[:,0] = 10
D, D10 = p.outcomes(PARAM), p.outcomes(HIDDEN)
SCHEDULES = {"eight": [8]*32, "mixed": [10,6]*16}


def pool(n):
    items = list(product(p.histories(n), [""], [1], [-1,1]))
    items.extend(product(p.histories(n-2), p.histories(2), [-1,1], [-1,1]))
    theta = np.vstack((PARAM,HIDDEN))
    x = np.column_stack([p.choose(theta,*item) for item in items])
    np.testing.assert_array_equal(x[32:64],x[64:])
    if n <= 8:
        np.testing.assert_array_equal(x[:32],x[32:64])
    return items, x[:64].copy()


def greedy(schedule, banks):
    # Represent the joint residual covariance of D and P in the 64-profile basis.
    cov = (np.eye(64)-1/64)/64
    rows, columns = [], []
    for step,n in enumerate(schedule):
        items, prob = banks[n]
        c = cov@prob
        den = (prob*c).sum(0)+(prob*(1-prob)).mean(0)
        gain = ((D.T@c)**2).mean(0)/den
        i = np.argmax(gain.round(15))
        a,b,last,side = items[i]
        rows.append(dict(step=step+1,length=n,index=i,A=a,B=b,last=last,side=side,gain=gain[i]))
        columns.append(prob[:,i])
        cov -= np.outer(c[:,i],c[:,i])/den[i]
    assert len(rows)==32 and sum(len(r["A"])+len(r["B"]) for r in rows)==256
    return rows, np.stack(columns,axis=1)


def run_interview(prob, draws):
    # Same stream for each paired window. 10 and full agree on every question.
    u = np.tile(draws,(3,1,1))
    true_prob = np.vstack((prob,prob[32:]))
    n = len(draws[0])
    answer = (u < true_prob[:,None,:]).reshape(-1,32)
    logl = answer@np.log(prob.T)+(~answer)@np.log1p(-prob.T)
    posterior = np.exp(logl-logl.max(1,keepdims=True))
    posterior /= posterior.sum(1,keepdims=True)
    pred = (posterior@D).reshape(3,32,n,8)
    np.testing.assert_array_equal(pred[1],pred[2])
    if np.array_equal(prob[:32],prob[32:]):
        np.testing.assert_array_equal(pred[0],pred[1])
    z = posterior[:,32:].sum(1).reshape(3,32,n)
    vote = np.where(np.abs(z-.5)<1e-12, .5, (z>.5).astype(float))
    return pred, vote, z


def compute(probs,seed,n,boot):
    draws = np.random.default_rng(seed).random((32,n,32))
    truth = np.vstack((D,D10)).reshape(3,32,1,8)
    samples = {name:run_interview(q,draws) for name,q in probs.items()}
    assert (samples["eight"][1]==.5).all()
    rng = np.random.default_rng([seed,1])
    for discount in ("all",.4,.65,.85,.98):
        keep = np.arange(32) if discount=="all" else np.flatnonzero(PARAM[:32,1]==discount)
        w = rng.multinomial(n, np.full(n,1/n),size=(boot,len(keep))).reshape(boot,-1)/(len(keep)*n)
        def stat(data):
            v = data[keep].ravel()
            lo,hi = np.percentile(w@v,[2.5,97.5])
            return v.mean(),lo,hi
        for name,sl in (("all",slice(None)),("matched",slice(4,None))):
            row = dict(seed=seed,discount=discount,target=name)
            def record(k,x):
                row[k], row[k+"_low"], row[k+"_high"] = stat(x)
            floor = ((truth[0]-truth[1])[:,:,sl]**2).mean(2)/4
            floor10 = ((truth[2]-truth[1])[:,:,sl]**2).mean(2)/4
            row["floor8"] = floor[keep].mean()
            row["floor10"] = floor10[keep].mean()
            losses, acc = {}, {}
            for scheme,(pred,vote,z) in samples.items():
                error = ((pred-truth)[:,:,:,sl]**2).mean(3)
                losses[scheme] = error[:2].mean(0)
                acc[scheme] = (1-vote[0]+vote[1])/2
                record(scheme,losses[scheme])
                record(scheme+"_accuracy",acc[scheme])
                record(scheme+"_ten_mse",error[2])
                record(scheme+"_ten_vote_full",vote[2])
                record(scheme+"_ten_prob_full",z[2])
                pair10 = error[1:].mean(0)
                record(scheme+"_pair10",pair10)
                np.testing.assert_allclose(pair10, floor10+((pred[1]-(truth[2]+truth[1])/2)[:,:,sl]**2).mean(2),atol=1e-15)
            assert (losses["eight"]>=floor-1e-14).all()
            record("gain",losses["eight"]-losses["mixed"])
            record("below_floor",floor-losses["mixed"])
            record("accuracy_gain",acc["mixed"]-acc["eight"])
            row["relative"] = row["gain"]/row["eight"]
            yield row


def save(file,rows):
    with (ROOT/file).open("w", encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    assert __debug__
    start = perf_counter()
    pilot = "--pilot" in sys.argv
    banks = {n:pool(n) for n in (6,8,10)}
    # Verify profile-space updates against the original dense implementation.
    plans,probs = [],{}
    for name,schedule in SCHEDULES.items():
        rows,probs[name] = greedy(schedule,banks)
        plans.extend(dict(scheme=name,**r) for r in rows)
    np.testing.assert_array_equal([r["index"] for r in plans[:32]], p.fixed_design(banks[8][1],D))
    if not pilot:
        save("questions.csv",plans)
    print("locked two plans",round(perf_counter()-start,2),flush=True)
    results = []
    for seed in ((39820,) if pilot else (39821,39822)):
        results.extend(compute(probs,seed,2 if pilot else 64,30 if pilot else 2000))
        print(seed,round(perf_counter()-start,2),flush=True)
    if not pilot:
        save("results.csv",results)
