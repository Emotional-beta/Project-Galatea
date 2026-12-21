"""004-E. One paired vote per growing history. Resample whole original neighborhoods."""
from visit_base import np,OPEN


def bootstrap(rows,values):
    if not rows:
        return []
    _,ix,n = np.unique([r["cluster"] for r in rows],return_inverse=True,return_counts=True)
    totals = np.zeros((len(n),values.shape[1]))
    np.add.at(totals,ix,values)
    draws = np.random.default_rng(404302).integers(len(n),size=(5000,len(n)))
    counts = np.bincount((draws+len(n)*np.arange(len(draws))[:,None]).ravel(),
                         minlength=draws.size).reshape(draws.shape)
    dist = (counts@totals)/(counts@n)[:,None]
    bounds = np.quantile(dist,[.025,.975],axis=0)
    return list(zip(values.mean(0),bounds[0],bounds[1]))


def denominator(rows):
    return dict(n=len(rows),births=len({(r["seed"],r["id"]) for r in rows}),
                clusters=len({r["cluster"] for r in rows}))


def unit(rows,labels):
    totals = dict(labels,**denominator(rows))
    for key in ("both","eligible","received","changed","returned","elder_dist","strict",
                "both_mass","broad","reverse","reverse_received","reverse_shift",
                "child_saw","elder_saw","child_replay_saw","elder_fixed_saw"):
        tots = sum(r[key] for r in rows)
        totals[key] = tots
    flags = ("eligible","received","changed","returned","strict","both_mass","broad",
             "reverse","reverse_shift","initiated","adjusted","now","feedback","feedback_now")
    rates = []
    if rows:
        values = np.array([[float(r[k]>0) for k in flags] for r in rows])
        for k,(p,lo,hi) in zip(flags,bootstrap(rows,values)):
            use = [r for r in rows if r[k]>0]
            rates.append(dict(labels,**denominator(rows),metric=k,count=len(use),
                              families=denominator(use)["clusters"],rate=p,lo=lo,hi=hi))
    return totals,rates


def benefit(rows,labels,comparison):
    if not rows:
        return []
    # The sign always gives an improvement to the live condition when positive.
    metrics = [k[5:] for k in rows[0] if k.startswith("live_")]
    if comparison=="blind":
        metrics = [k for k in metrics if not k.startswith("elder_")]
    lower = {"cost","deficit","pressure","low"}
    sign = np.array([1 if k.split("_")[-1] in lower else -1 for k in metrics])
    live,control = [np.array([[r[prefix+"_"+k] for k in metrics] for r in rows],float)
                    for prefix in ("live",comparison)]
    diffs = (control-live)*sign
    out = []
    for j,(metric,(mean,lo,hi)) in enumerate(zip(metrics,bootstrap(rows,diffs))):
        diff = diffs[:,j]
        out.append(dict(labels,**denominator(rows),comparison=comparison,metric=metric,
                        live=live[:,j].mean(),control=control[:,j].mean(),
                        diff=mean,lo=lo,hi=hi,positive=int((diff>0).sum()),
                        equal=int((diff==0).sum()),negative=int((diff<0).sum())))
    return out


def summarize(rows):
    totals,rates,effects,gates = [],[],[],[]
    for group in ("initial","replication","pooled"):
        sample = [r for r in rows if group=="pooled" or r["group"]==group]
        for label,subset in (("all",sample),("original",[r for r in sample if r["original"]]),
                             ("other_arm",[r for r in sample if not r["original"]]),
                             ("feedback",[r for r in sample if r["feedback"]]),
                             ("window",[r for r in sample if r["eligible"]>0])):
            labels = dict(group=group,subset=label)
            total,item = unit(subset,labels)
            totals.append(total)
            rates.extend(item)
            effects.extend(benefit(subset,labels,"replay"))
            if label=="all":
                effects.extend(benefit(subset,labels,"blind"))
        unit_by_key = {r["metric"]:r for r in rates if r["group"]==group and r["subset"]=="all"}
        child = {r["metric"]:r for r in effects if r["group"]==group and r["subset"]=="all"
                 and r["comparison"]=="replay"}
        def sufficient(k):
            return unit_by_key[k]["count"]>=48 and unit_by_key[k]["families"]>=12
        strict = unit_by_key["strict"]
        enough = sufficient("eligible")
        actual = unit_by_key["adjusted"]["families"]>=12
        exact = strict["families"]>=3 and strict["lo"]>0
        feedback = sufficient("feedback")
        changes = enough and actual and exact
        help_body = child["all_cost"]["lo"]>0
        help_tool = child["after_success"]["lo"]>0 and child["after_repeated"]["lo"]>0
        flags = dict(opportunity=enough,observed=actual,strict=exact,feedback=feedback,
                     response=changes,body_gain=help_body,tool_gain=help_tool,
                     helped=changes and feedback and help_body,
                     improved_tool=changes and feedback and help_tool)
        if group=="pooled":
            flags = {k:all(r[k] for r in gates) for k in flags}
        gates.append(dict(group=group,**denominator(sample),**{k:int(v) for k,v in flags.items()}))
    return totals,rates,effects,gates
