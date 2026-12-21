"""Verify saved same-person controls, release physics, and every natural checkpoint."""
from transfer_c import *
from elders_transfer import FILES,FOLDER
from elder import read_world


def prefix(z1,z2,length,keys):
    for k in keys:
        for i,j in enumerate(length):
            if j and not np.array_equal(z1[k][i,:j],z2[k][i,:j],equal_nan=True):
                raise ValueError((i,k,j))


def first_event(mask):
    return np.where(mask.any(1),mask.argmax(1),SPAN)


def audit_job(job):
    name = token(*job)
    manifest = [r for r in read(OUT/"archives.csv") if r["file"]==name]
    assert len(manifest)==len(CONDS) and set(r["condition"] for r in manifest)==set(CONDS)
    summaries = []
    main = readnp(target("linked")/"raw"/name)
    new = readnp(target("new")/"raw"/name)
    rule_start = readnp(START/"linked"/"tool"/name)
    eligible = main["eligible"]
    original = Days.load(START/"linked"/"body"/name)
    days = np.arange(SPAN)
    for row in manifest:
        c = row["condition"]
        src = source(c)
        f = target(c)
        for k in ("body","raw","tool","predict"):
            assert digest(f/k/name)==row[k+"_hash"]
        assert digest(COMMON/src/name)==row["sight_hash"] and row["code"]==digest(CODE)
        assert digest(START/src/"tool"/name)==row["previous_tool"]
        saved = readnp(f/"tool"/name)
        p = Days.load(f/"body"/name)
        eq(p.y.at,10982400)
        assert p.tick==18144 and saved["tick"]==END and p.alive.all()
        assert row["body_hash"]==saved["body_hash"]
        z = readnp(f/"raw"/name)
        use = z["eligible"]
        m,tape = setup(p,saved,readnp(COMMON/src/name),c,use,END)
        old = rule_start if src=="linked" else readnp(START/src/"tool"/name)
        body = original if src=="linked" else Days.load(START/src/"body"/name)
        eq(z["full"][:,0],old["loaded"])
        eq(z["pos"][:,0],body.y.pos)
        eq(z["trace"][:,:2,12],body.calories)
        eq(z["holding"][:,0],(body.y.obj<0).any(1))
        eq(z["draw"],main["draw"])
        eq(saved["kind"],old["kind"])
        eq(saved["rule"],old["rule"]^(use&c.startswith("reverse")))
        moved = use & (c=="panel" or c in TESTS)
        trees = use & (c=="trees" or c in TESTS)
        eq(saved["site"],np.where(moved,np.where(old["site"]==11,2,22),old["site"]))
        eq(p.tree,np.where(trees[:,None],[9,15],body.tree))
        assert (z["trace"][:,:,10:12]==p.tree[:,None,:]).all()
        prev = np.column_stack((old["last"],z["op"][:,:-1]))
        eq(z["drop"],(z["phase"]==1)&(prev==saved["rule"][:,None])&
                     (z["op"]==1-saved["rule"][:,None]))
        eq(z["full"][:,1:],((z["full"] & ~z["eat"])|z["drop"])[:,:-1])
        eq(saved["loaded"].astype(int),old["loaded"].astype(int)+z["drop"].sum(1)-z["eat"].sum(1))
        meals = z["trace"][:,:,5,None]==[11,12]
        pre = np.concatenate((body.stock[:,None,:],z["trace"][:,:-1,8:10]),axis=1)
        eq(z["trace"][:,:,8:10]+meals,np.minimum(3,pre+(days%24==0)[None,:,None]))
        exposed = 0
        identical = 0
        decisive = 0
        if src=="linked":
            eq(use,eligible)
            for k in ("trace","op","phase","eat","full","drop","d","holding","prob","cost"):
                eq(z[k][~use],main[k][~use],err_msg=k)
            identical = int((~use).sum())
            if c in TESTS or c=="old_none":
                refer = new if c in TESTS else main
                a = first_event(refer["phase"]>=0)
                eq(a,first_event(z["phase"]>=0))
                exposed = int((use & (a<SPAN)).sum())
                prefix(refer,z,a,("trace","op","drop","eat"))
                prefix(refer,z,np.minimum(a+1,SPAN),("pos","d","holding","phase","full","need","gains"))
                if c.endswith("_none"):
                    ix = np.flatnonzero(use & (a<SPAN))
                    q = z["prob"][ix,a[ix]]
                    np.testing.assert_allclose(q,np.tile([1/6,1/6,4/6],(len(ix),1)),atol=1e-14)
            if c.startswith("reverse"):
                orig = readnp(target(c.replace("reverse","new"))/"raw"/name)
                a = first_event(z["drop"]|orig["drop"])
                ix = np.flatnonzero(use & (a<SPAN))
                decisive = len(ix)
                assert (z["drop"][ix,a[ix]]^orig["drop"][ix,a[ix]]).all()
                prefix(orig,z,np.minimum(a+1,SPAN),
                       ("trace","op","phase","full","eat","prob","cost","draw","need","gains"))
                del orig
        summaries.append(dict(file=name,condition=c,n=len(use),eligible=int(use.sum()),
                         same_prior=identical,matched_offer=exposed,first_divergent_drop=decisive,
                         minimum=float(z["trace"][:,:,6].min()),tick=int(p.tick)+Y["days_start"]))
    return summaries


def audit():
    check_snapshot(CODE)
    check_snapshot(LOCK)
    elders = read(OUT/"elders.csv")
    assert len(elders)==42 and sum(int(r["n"]) for r in elders)==5091
    for r in elders:
        assert int(r["tick"])==END and r["design"]==digest(LOCK)
        for k in FILES:
            assert digest(FOLDER/k/r["file"])==r[k]
        assert read_world(int(r["seed"]),r["arm"],FOLDER)[0].tick==END
    checks = [r for batch in run_jobs(audit_job,JOBS,4) for r in batch]
    assert len(checks)==len(JOBS)*len(CONDS)
    csvout(OUT/"audit.csv",checks)
    data = read(OUT/"people.csv")
    peek = {(r["condition"], r["file"], r["id"]):r for r in data}
    assert len(data)==len(peek)==len(CONDS)*1152
    for r in data:
        if not r["condition"].startswith("reverse") or r["eligible"]=="0":
            continue
        old = peek[r["condition"].replace("reverse","new"),r["file"],r["id"]]
        for k in ("offer","first_offer","first_touch","complete","old_order","opposite","same"):
            assert r[k]==old[k]
        assert r["direct"]==old["opposite"] and old["direct"]==r["old_order"]
    snapshot(OUT/"end.sha256",[LOCK,CODE,ROOT/"transfer_audit.py",*[
        OUT/(k+".csv") for k in ("archives","elders","audit","people","summary","contrasts","gates")]])
    check_snapshot(OUT/"end.sha256")
    print("archives",len(checks),len(elders),"world",END,"records",len(data))


if __name__=="__main__":
    audit()
