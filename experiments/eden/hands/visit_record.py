"""Rebuild the complete child histories, including the path-specific fixed playback."""
from collections import defaultdict
from visit_base import *
from visit_baseline import children


def scenes(job,b,keys=None):
    seed,arm = job
    use = [r for r in roster() if (r["seed"],r["arm"],r["block"])==(seed,arm,b)]
    assert len(use)==32
    # Arrays sorted by child id. Members of the same household may span several visits.
    ranks = defaultdict(list)
    for ix,r in enumerate(use):
        ranks[r["elder_seed"]].append((ix,r))
    dest = {}
    for adult_seed,requests in ranks.items():
        path = visitor_file(adult_seed,arm,b)
        with np.load(path,allow_pickle=False) as z:
            assert z["begin"]==BEGIN+SPAN*b
            mapping = {int(q):j for j,q in enumerate(z["ids"])}
            take = [mapping[r["elder_id"]] for ix,r in requests]
            put = [ix for ix,r in requests]
            eq(z["seed"][take],seed)
            eq(z["child"][take],[r["id"] for ix,r in requests])
            fields = keys if keys is not None else (k for k in z.files if k!="begin")
            for k in fields:
                value = z[k][take]
                if k not in dest:
                    dest[k] = np.empty((len(use),)+value.shape[1:],value.dtype)
                dest[k][put] = value
    return use,dest


def replay(job):
    rows = []
    for b in range(BLOCKS):
        cols = ("pos","trace","op","phase","drop","eat","holding","full","draw","prob",
                "key","raw_dir","mask","u","chance","h0","h")
        use,z = scenes(job,b,("live_sky","fixed_sky")+tuple("child_"+k for k in cols))
        i = np.array([r["id"] for r in use])
        def compare(group):
            result = group.results()
            for k in cols:
                eq(result[k][i],z["child_"+k],err_msg=str((job,b,k)))
        for name,c in (("live","linked"),("fixed","replay")):
            sky = np.full((128,SPAN),9,"i1")
            sky[i] = z[name+"_sky"]
            rows.append(children(job,c,b,sky,compare if name=="live" else None))
    return rows


def run(workers):
    for f in (PLAN,CODE,BASELINE,ADULT):
        check_snapshot(f)
    if RECORDED.exists():
        check_snapshot(RECORDED)
        return
    pairs = [r for part in run_jobs(replay,JOBS,workers) for r in part]
    rows = [*pairs,*read(OUT/"baseline.csv")]
    assert len({(r["condition"],int(r["block"]),r["file"]) for r in rows})==5*4*9
    csvout(OUT/"child_periods.csv",rows)
    csvout(OUT/"archives.csv",[r for r in rows if int(r["block"])==BLOCKS-1])
    snapshot(RECORDED,[ADULT,OUT/"child_periods.csv",OUT/"archives.csv"])
    check_snapshot(RECORDED)
