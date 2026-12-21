"""Read-only reconstruction from saved decisions. Never advance a life."""
from sequence_b import B,LOCK,IMPL,TEST,END,COMMON,check_snapshot,token,np,eq,read,readnp,csvout,digest,snapshot,ROOT
from episodes_b import frequencies,policy
from collections import Counter
from daylife import Days


def main():
    check_snapshot(LOCK)
    check_snapshot(IMPL)
    rows = read(B/"people.csv")
    focus = [r for r in rows if r["condition"]=="linked" and int(r["eligible"])]
    examples = []
    diag = []
    for r in read(B/"archives.csv"):
        c,name = r["condition"],r["file"]
        folder = B/("diagnostic" if c=="masked" else "test")/c
        for k in ("body","tool","raw"):
            assert digest(folder/k/name)==r[k+"_hash"]
        assert digest(COMMON/("linked" if c=="masked" else c)/name)==r["sight_hash"]
        p = Days.load(folder/"body"/name)
        tool = readnp(folder/"tool"/name)
        assert tool["tick"]==END and p.tick==tool["local_tick"]==1008
        assert tool["body_hash"]==r["body_hash"] and tool["observation_hash"]==r["sight_hash"]
        eq(p.ids,tool["ids"])
        eq(p.y.at,700800)
        assert p.alive.all()
        z = readnp(folder/"raw"/name)
        if c=="linked":
            alt = readnp(B/"diagnostic"/"masked"/"raw"/name)
            eq(z["draw"],alt["draw"])
            eyes = readnp(COMMON/"linked"/name)
            for x in focus:
                if (x["seed"],x["arm"])!=(r["seed"],r["arm"]):
                    continue
                i,j = int(x["id"]),int(x["omit_tick"])+1-TEST
                assert z["drop"][i,j]
                post = slice(j+1,None)
                offer = z["phase"][i,post]>=0
                after = z["eat"][i,post]
                reason = ("returned" if int(x["returned"]) else "tray" if not after.any()
                          else "no_offer" if not offer.any() else "other")
                eq(z["trace"][i,:j+1],alt["trace"][i,:j+1])
                # Forensic read of the personally observed short episode, including blanks.
                target = tuple(map(int,x["pattern"][-2:]))
                present = tool["own"][i]
                matches = present[present["tick"]==TEST+j]
                assert len(matches)==1 and tuple(matches[0]["acts"][:2])==target
                assert matches[0]["fruit"][1]==int(x["kind"])
                social = frequencies(eyes["observed"][i])
                past = present[present["tick"]<TEST+j]
                known = frequencies(past)
                # Only describe past content still represented in the terminal memory.
                diff = np.max(np.abs(z["prob"][i]-alt["prob"][i]),axis=1)
                diag.append(dict(seed=x["seed"],arm=x["arm"],id=i,cluster=x["cluster"],
                     copy_tick=x["copy_tick"],omit_tick=x["omit_tick"],remaining=143-j,
                     tray_eaten=int(after.any()),offers=int(offer.sum()),next_tick=x["next_tick"],
                     next_ops=x["next_ops"],reason=reason,prior_short_own=int(int(x["own_before"]) or
                     int(x["prior_direct"])),short_seen=int(x["short_linked"]),
                     short_active_earlier=int(sum(known.get(target,social.get(target,(0,0))))>0),
                     changed_prob=int((diff>1e-12).any()),max_change=diff.max(),
                     changed_ops=int((z["op"][i]!=alt["op"][i]).any())))
        for seed,arm,i in [(46501,"stable",65),(46501,"stable",15),(46503,"stable",39),
                           (46501,"stable",0)]:
            if token(seed,arm)!=name:
                continue
            for j in np.flatnonzero((z["phase"][i]>=0)|z["eat"][i]):
                tick = TEST+j
                minutes = (480+10*j)%1440
                examples.append(dict(seed=seed,arm=arm,id=i,condition=c,tick=tick,
                    clock=f"{minutes//60:02}:{minutes%60:02}",op=z["op"][i,j],
                    turn=z["prob"][i,j,0],pull=z["prob"][i,j,1],other=z["prob"][i,j,2],
                    draw=z["draw"][i,j],need=z["need"][i,j],drop=int(z["drop"][i,j]),
                    eat=int(z["eat"][i,j]),energy_after=z["trace"][i,j,6]))
    assert len(diag)==len(focus)
    csvout(B/"followup.csv",diag)
    csvout(B/"examples.csv",examples)
    print(Counter(d["reason"] for d in diag))
    print(Counter((d["prior_short_own"],d["short_seen"],d["reason"]=="returned") for d in diag))
    print(Counter((d["short_active_earlier"],d["changed_prob"],d["changed_ops"]) for d in diag))
    print("remaining",np.median([d["remaining"] for d in diag]),sum(d["remaining"]<=5 for d in diag))
    print("under 4",[(x["id"],x["next_ops"],x["short_active_earlier"],x["max_change"]) for x in diag if x["reason"]=="returned"])
    snapshot(B/"end.sha256",[LOCK,IMPL,ROOT/"audit_b.py",*B.glob("*.csv")])


if __name__=="__main__":
    main()
