"""Read-only checks of the new checkpoints and the examples specified in ELDER.md."""
from collections import Counter
import csv
from elder import OUT, START, STEPS, PARTS, G, read_world, checked, digest, csvout, np
from device import policy, predicted, CFG, DAY
from late_scenes import clock

CUT = CFG["train_days"]*DAY
equal = np.testing.assert_array_equal


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit(row):
    seed,arm = int(row["seed"]),row["arm"]
    name,folder = row["file"],OUT/row["branch"]
    p,minds,eyes,net,lamps,room,gest,tool = read_world(seed,arm,folder)
    paths = {}
    for part in PARTS+["tool"]:
        path = folder/part/name
        assert digest(path)==row[part+"_sha256"]
        paths[part] = path.relative_to(OUT).as_posix()
    assert p.tick == START+STEPS
    for s in (eyes,net,lamps,room,gest,tool):
        equal(s["ids"],p.ids)
        assert s["tick"] == p.tick
    assert np.isfinite(minds["weights"]).all()
    old,_,old_eyes,_,_,old_room,_,_ = read_world(seed,arm,G)
    equal(p.ids,old.ids)
    equal(eyes["mate"],old_eyes["mate"])
    equal(room["table_side"],old_room["table_side"])
    equal(p.tree,old.tree)
    equal(p.layout,old.layout)
    equal(p.y.at,old.y.at+600*STEPS)
    equal(p.spent,old.spent+STEPS*.5)
    n = len(p.ids)
    with np.load(folder/"trial"/name) as f:
        equal(p.ids,f["ids"])
        equal(tool["kind"],old.belief.argmax(1))
        equal(f["energy"][:,-1],p.y.energy.astype("f4"))
        op,phase,drop,eat,close,loaded = [f[k] for k in ("op","phase","drop","eat","close","loaded")]
        equal(drop.sum(1)-eat.sum(1),tool["basket"].astype(int))
        equal(f["ref_belief"],old.belief)
        equal(f["ref_energy"],old.y.energy)
        freq = predicted(tool["pages"])
        ref = (old.y.energy,old.expected.sum(1),old.belief)
        reset = np.full(n,-1)
        equal(policy(freq,reset,*ref),f["probe"])
        pages = tool["pages"].copy()
        pages["first"],pages["second"] = pages["second"].copy(),pages["first"].copy()
        equal(policy(predicted(pages),reset,*ref), f["flip"])
        assert np.allclose(f["blank"],[1/6,1/6,4/6]) and np.allclose(f["full"],f["blank"])
        # Before any observed food, both buttons must have the same likelihood.
        pre = (phase>=0) & (drop.cumsum(1)-drop==0)
        for key in ("p0","p1"):
            assert np.allclose(f[key][pre],1/6)
        # Descriptive accounting: reach, first touch, interruptions, wrong second action.
        kinds = tool["kind"]
        offered = (phase==0).any(1)
        tried = (op>=0).any(1)
        rich = kinds==p.fertile()
        split = {}
        for tag, sub in (("high",rich), ("low",~rich)):
            split[tag+"_n"] = sub.sum()
            split[tag+"_near"] = (sub & close.any(1)).sum()
            split[tag+"_offer"] = (sub & offered).sum()
            split[tag+"_tried"] = (sub & tried).sum()
        start = (op>=0)&(phase==0)
        test = start.copy()
        test[:,:CUT] = False
        right = test & (op == tool["rule"][:,None])
        next_touch = np.column_stack((op[:,1:]>=0,np.zeros(n,bool)))
        reward_seen = np.column_stack((drop[:,1:],np.zeros(n,bool)))
        assert not (reward_seen[:,CUT:] & ~right[:,CUT:]).any()
        split.update(never_close=(~close.any(1)).sum(),no_offer=(~offered).sum(),
                     never_tried=(~tried).sum(),right_start=right.sum(),
                     right_stop=(right & ~next_touch).sum(),
                     right_wrong=(right & next_touch & ~reward_seen).sum(),
                     wrong_start=(test & ~right).sum(),test_won=(test & reward_seen).sum())
    with np.load(folder/"raw/main"/name) as raw:
        act = raw["specific"]
        equal(raw["pos"][:,0],old.y.pos)
        equal(act>=28,op>=0)
        equal(act[op>=0]-28,op[op>=0])
        equal(np.isin(act,[11,12]) & loaded & close & (act==11+tool["kind"][:,None]),eat)
        starts = (op>=0)&(phase==0)
        assert not np.any(starts&~raw["free"])
        # A given outcome may be consumed several ticks later. Do not credit it twice.
        same = eat & (raw["pos"] == p.tree[p.y.r,tool["kind"],None])
        meals = np.isin(act,[11,12])
        age = int(p.y.at[0])
        return dict(branch=row["branch"],seed=seed,arm=arm,people=n,file=name,
                    tick=p.tick,age_seconds=age,energy_min=p.y.energy.min(),energy_max=p.y.energy.max(),
                    lifetime_low_this_run=row["lowest"],meals=meals.sum(),basket_meals=eat.sum(),
                    at_tree=same.sum(),away_from_tree=(eat&~same).sum(),drops=drop.sum(),
                    loaded=int(tool["basket"].sum()),unfinished=int((tool["last"]>=0).sum()),
                    pending_food=(p.pending>=0).sum(),pending_eyes=(eyes["pending"]["tick"]>=0).sum(),
                    **paths,**split)


def selected(people):
    rows = sorted((r for r in people if r["group"]=="initial" and r["branch"]=="main"),
                  key=lambda r:(int(r["seed"]),r["arm"],int(r["id"])))
    for label, filt in (("both", lambda r:r["both"]=="1"),
                        ("miss", lambda r:r["master"]=="0" and int(r["train_drops"])>0)):
        row = next((r for r in rows if filt(r)),None)
        if row is None:
            continue
        name = row["arm"]+"-"+row["seed"]+".npz"
        for branch in ("main","reverse"):
            with np.load(OUT/branch/"trial"/name) as f, np.load(OUT/branch/"raw/main"/name) as g:
                i, = np.flatnonzero(f["ids"]==int(row["id"]))
                op,phase,drop,eat,need,p0,p1,energy = [f[k][i] for k in
                    ("op","phase","drop","eat","need","p0","p1","energy")]
                act = g["specific"][i]
                hits = np.flatnonzero((op>=0)&(phase==0))
                first = np.flatnonzero(drop[:CUT])
                test = hits[hits>=CUT][:5]
                show = sorted(set(hits[:1])|set(test)|set(first[:1]-1))
                for j in show:
                    ok = j+1<STEPS and drop[j+1]
                    later = np.flatnonzero(eat & (np.arange(STEPS)>j+1))
                    yield dict(example=label,file=name,person=row["id"],branch=branch,
                               rule=f["rule"][i],tick=START+j,time=clock(START+j),
                               phase="test" if j>=CUT else "train",op=int(op[j]),
                               p_turn=p0[j],p_pull=p1[j],need=need[j],energy_end=energy[j],
                               next_act=act[j+1] if j+1<STEPS else "",drop=int(ok),
                               eaten=clock(START+later[0]) if ok and len(later) else "")


def main():
    checked()
    manifest = [audit(r) for r in read(OUT/"life-all.csv")]
    assert len(manifest)==81
    csvout(OUT/"continuations.csv",manifest)
    people = read(OUT/"people-all.csv")
    cases = list(selected(people))
    if cases:
        csvout(OUT/"cases.csv",cases)
    print("archives",len(manifest)*8)
    for b in ("main","reverse"):
        rows = [r for r in manifest if r["branch"]==b and r["seed"]!=12301]
        print(b,{k:int(sum(r[k] for r in rows)) for k in
                 ("people","meals","drops","basket_meals","at_tree","away_from_tree",
                  "loaded","unfinished","pending_food","pending_eyes")})
        print(Counter(r["reason"] or "mastered" for r in people
                      if r["branch"]==b and r["group"]!="solo"))


if __name__=="__main__":
    main()
