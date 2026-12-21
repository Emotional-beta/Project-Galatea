"""Diagnostic only: keep the selected key but borrow the random trial's settings."""
from visits import read, write
from evidence03 import diff_by_history, uncertainty, select
from probe_study import ROOT, jobs, test_pair
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser


def probe(job):
    return test_pair(*job,retune=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--summarize',action='store_true')
    args=p.parse_args()
    rows=[]
    signals=[]
    if args.summarize:
        rows=read(ROOT/'dials.csv')
        signals=read(ROOT/'dial_signals.csv')
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            for i,(trials,exam) in enumerate(pool.map(probe,jobs(False)),1):
                rows.extend(exam)
                signals.extend(trials)
                if i%16==0:
                    print(i,flush=True)
    questions=read(ROOT/'signals.csv')
    for a,r,d in zip(select(questions,method='active'),select(questions,method='random_probe'),signals,strict=True):
        assert all(a[k]==r[k]==str(d[k]) for k in ('a','b','key','seed'))
        assert a['button']==str(d['button'])
        assert all(r[k]==str(d[k]) for k in ('offset','power'))
    if not args.summarize:
        write(ROOT/'dials.csv',rows)
        write(ROOT/'dial_signals.csv',signals)
    table=read(ROOT/'exam.csv')
    lines=[]
    for use in ('firm','soft'):
        main=select(table,method='active',use=use)
        random=select(table,method='random_probe',use=use)
        dials=select(rows,use=use)
        assert len(dials)==len(main)==512
        assert all(x['seed']==str(y['seed']) and x['has_precedent']==str(y['has_precedent'])
                   for x,y in zip(main,dials))
        lines.append(f'{use} same key with random settings {sum(int(r["hit"]) for r in dials)}/512')
        for a,b,label in ((main,dials,'active - same button'),(dials,random,'same button - random')):
            d=uncertainty(diff_by_history(a,b,'hit'))
            lines.append(f"{label} {d['difference']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}]")
    note='\n'.join(lines)+'\n'
    print(note)
    (ROOT/'dials.txt').write_text(note,encoding='utf8')
