"""Prepare online 20-episode continuations of the main lives, without adding a day to the archive."""
from io import BytesIO
from echo import OUT, DAY, np, mem, w
from compact import COMPACT, tiny_load, tiny_save
from continuity import same_state
from reserve import upgrade

READY=OUT/'daily'


def check(source):
    full=tiny_load(source)
    p=upgrade(tiny_load(source))
    assert p.tick==282*DAY and p.film.shape==(1,20,3) and p.wire.shape==(1,2,11)
    assert sum(getattr(p,n).nbytes for n in mem.FIELDS)==114
    assert (p.film[:,16:]==mem.EMPTY).all()
    target=READY/source.name
    tiny_save(p,target)
    q=tiny_load(target)
    same_state(p,q)
    # Match the capacities and change only the representation of the learned counts.
    full.film=np.pad(full.film,((0,0),(0,4),(0,0)),constant_values=mem.EMPTY)
    start=q.wire.copy()
    for steps in (77,DAY-77):
        np.testing.assert_array_equal(full.run(steps),q.run(steps))
        np.testing.assert_array_equal(mem.reduce_counts(full.wire),q.wire)
        np.testing.assert_array_equal(full.film,q.film)
        if q.tick%DAY==77:
            buf=BytesIO()
            tiny_save(q,buf)
            buf.seek(0)
            restored=tiny_load(buf)
            same_state(q,restored)
            q=restored
    full.wire=mem.reduce_counts(full.wire)
    same_state(full,q)
    assert q.tick==283*DAY
    return dict(id=int(p.ids[0]),arm=p.arm,seed=p.seed,path=target.relative_to(OUT).as_posix(),
                bytes=target.stat().st_size,memory_bytes=114,matching_steps=DAY,
                reload_slot=77,changed_counters=(start!=q.wire).sum())


def main():
    READY.mkdir(exist_ok=True)
    saved=sorted((OUT/'people').glob('end282-*.npz'))
    assert len(saved)==9
    tests=[check(COMPACT/f.name) for f in saved]
    assert sum(r['changed_counters'] for r in tests)>0
    w.write_csv(OUT/'daily.csv',tests)
    print('9 online checkpoints',tests[0],sum(r['changed_counters'] for r in tests),flush=True)


if __name__=='__main__':
    main()
