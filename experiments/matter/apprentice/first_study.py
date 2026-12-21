"""Try a result never experienced, including self-proposed targets with no named use."""
from visits import OUT, stream, read, write, observe
from freeplay import decode
from aims import make_plan, attempt
from effects import readings, questions
from collections import defaultdict
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import json

BASE=OUT/'aim'
FIRM=(0,1,3)
BUDGET=36


def run(item):
    key,book,tests,kind=item
    known=readings(book)
    log=[]
    trials=[]
    for (a,b),stock in sorted(tests.items()):
        pair=observe(16,6,a,b,'shift',key)[2:4]
        assert any(ep[0].before[:2]==pair for ep in book)
        data=dict(subject=key,visits=len(book),a=a,b=b,first=pair[0],second=pair[1],
                  kind=kind,firm_seen=int(FIRM in known),options=len(questions(book)))
        if kind=='assigned':
            assert FIRM not in known
        for task in (['firm'] if kind=='assigned' else ['firm','own']):
            request=FIRM if task=='firm' else None
            plan=make_plan(key,book,pair,requested=request)
            target=plan['target']
            desc=dict(**data,task=task,target=''.join(map(str,target)) if target else '',
                      forecast=plan['forecast'],prior=int(target in known))
            log.append(desc)
            if target is None:
                continue
            if task=='own':
                assert target in questions(book) and target not in known
            for j,cut,seed in stock:
                path,result=attempt(key,plan,16,cut,a,b,seed,'shift')
                if target not in known:
                    assert result['literal']==result['chance']
                assert result['hit']==int(path[-1].after[3:]==target)
                trials.append(dict(**desc,card=j,cut=cut,seed=seed,**result,length=len(path),
                                   steps=json.dumps(path,separators=(',',':'))))
    return log,trials


def batches():
    books=defaultdict(list)
    for row in read(OUT/'panel/controlled/practice.csv'):
        books[int(row['key'])].append(decode(row))
    cases=defaultdict(lambda:defaultdict(list))
    for row in read(OUT/'panel/controlled/exam.csv'):
        if (row['stock'],row['use'],row['method'])!=('shift','firm','route'):
            continue
        key=int(row['key'])
        if FIRM not in readings(books[key]):
            spec=tuple(int(row[k]) for k in ('card','cut','seed'))
            cases[key][int(row['a']),int(row['b'])].append(spec)
    assert len(cases)==3
    for key,tests in cases.items():
        yield key,books[key],tests,'assigned'
    fresh=defaultdict(list)
    for r in read(OUT/'probe'/'practice.csv'):
        key=int(r['key'])
        if len(fresh[key])<BUDGET:
            fresh[key].append(r)
    assert len(fresh)==64
    for key,rows in fresh.items():
        assert len(rows)==BUDGET
        seen=sorted(set((int(r['a']),int(r['b'])) for r in rows))
        assert len(seen)==3
        tests=defaultdict(list)
        for i,pair in enumerate(seen):
            for j,cut in enumerate((4,6,10,12)):
                seed=int(stream(91,key,*pair,j).integers(1,2**31))
                tests[pair].append((4*i+j,cut,seed))
        yield key,[decode(r) for r in rows],tests,'early'


def main():
    p=ArgumentParser()
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    start=perf_counter()
    proposals=[]
    trials=[]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for i,(log,exam) in enumerate(workers.map(run,batches()),1):
            proposals.extend(log)
            trials.extend(exam)
            if i==3 or i%8==0:
                print(i,'of 67',round(perf_counter()-start,1),flush=True)
    write(BASE/'proposals.csv',proposals)
    write(BASE/'exam.csv',trials)


if __name__=='__main__':
    main()
