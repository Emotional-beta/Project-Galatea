"""Quick checks on the shareable results. No external replay files required."""
import csv
import sys
from io import BytesIO
from time import perf_counter
import platform

from echo import DAY, OUT, SEEDS, CFG, w, mem, np
from compact import COMPACT, tiny_load, tiny_save
from continuity import same_state
from moment import Moment
from reserve import upgrade, check_rules, STORAGE


def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def pick(rows, **fields):
    row, = [r for r in rows if all(r[k]==str(v) for k,v in fields.items())]
    return row


def timed_run():
    """Run copies only, preserving the archived life and research continuation."""
    bench = []
    for day,folder in ((282,COMPACT),(296,COMPACT),(310,STORAGE)):
        path=folder/f'end{day}-stable-12301.npz'
        p=tiny_load(path)
        # Warm the map cache before timing; restore the exact checkpoint.
        p.step()
        p=tiny_load(path)
        start=perf_counter()
        z=p.run(30*DAY)
        elapsed=perf_counter()-start
        assert p.alive.all() and z.shape==(1,30*DAY,16)
        n=sum(getattr(p,f).nbytes for f in mem.FIELDS)+int(isinstance(p,Moment))
        bench.append(dict(day=day,id=609,steps=30*DAY,memory_bytes=n,
                          archive_bytes=path.stat().st_size,elapsed_seconds=elapsed,
                          python=platform.python_version(),numpy=np.__version__,device='CPU'))
        print(bench[-1],flush=True)
    w.write_csv(OUT/'runtime.csv',bench)


def verify():
    check_rules()
    counts=read('views')
    control=read('controls')
    raw=read('timing')
    late=read('later')
    reserve=read('reserve')
    all_stats=read('motion')
    cases=read('local')
    capacity=read('space')
    for g in ('main','all',str(CFG['new'])):
        base=pick(counts,group=g,condition='own')
        c=pick(control,group=g,mode='hit')
        a=pick(raw,group=g,condition='own')
        b=pick(late,group=g)
        f=pick(reserve,group=g)
        assert c['correct']==base['exact'] and base['views']==c['eligible']
        assert a['views']==b['views'] and a['actual_correct']==b['now']
        assert a['defer_correct']==b['late'] and int(b['late_next'])<=int(b['stay'])
        assert int(f['hit20'])-int(f['hit16'])==int(f['gained'])-int(f['lost'])
        assert pick(capacity,group=g,branch='moment',slots=16)['correct']==b['now']
        assert pick(capacity,group=g,branch='main',slots=16)['correct']==base['exact']
        route=pick(all_stats,group=g,event='life',metric='inputs')
        event=pick(cases,group=g,control='off',kind='all',hand='all',metric='action')
        assert int(event['eligible'])==round(float(route['estimate'])*int(route['paths']))
    total=0
    for s in SEEDS:
        for a in w.CFG['arms']:
            people=None
            for day,folder,size in [(282,COMPACT,118),(296,COMPACT,119),(310,STORAGE,115)]:
                p=tiny_load(folder/f'end{day}-{w.key(s,a)}')
                assert p.seed==s and p.arm==a and p.tick==day*DAY and p.alive.all()
                assert p.burn==.5 and p.width==93 and (p.y.at==p.startAt+p.tick*600).all()
                if people is not None:
                    np.testing.assert_array_equal(p.ids,people)
                people=p.ids
                n=sum(getattr(p,f).nbytes for f in mem.FIELDS)
                if day>282:
                    n+=p.last_image.nbytes
                assert n==size*len(people)
                if day==282:
                    upgrade(p)
                    assert (p.film[:,16:]==mem.EMPTY).all()
            if s!=w.CFG['example']:
                total+=len(people)
    assert total==4800
    p=tiny_load(STORAGE/'end310-stable-12301.npz')
    assert p.ids.tolist()==[609]
    p.run(77)
    b=BytesIO()
    tiny_save(p,b)
    b.seek(0)
    q=tiny_load(b)
    same_state(p,q)
    np.testing.assert_array_equal(p.run(DAY),q.run(DAY))
    same_state(p,q)
    page=(OUT/'伊甸园-002H.html').read_text(encoding='utf-8')
    assert '__DATA__' not in page and '第 290 天' in page
    print('OK: 117 batch checkpoints, 4800 matched paths + 3 examples, tables and mid-day reload.')


if __name__=='__main__':
    verify()
    if '--time' in sys.argv:
        timed_run()
