"""Collect experiences before specifying any use for the finished pieces."""
from visits import OUT, read, train, write
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import argparse

KEYS=range(1000,1064)
COUNT=160
BASE=OUT/'controlled'


def part(key):
    for policy in ('play','random'):
        p=OUT/'work'/'practice'/f'{key}-{policy}.csv'
        if not p.exists():
            _,rows=train(key,COUNT,policy)
            staging=p.with_suffix('.part')
            write(staging,rows)
            staging.replace(p)
        rows=read(p)
        assert len(rows)==COUNT
        assert all(int(r['i'])==j and int(r['key'])==key and r['policy']==policy
                   and int(r['residual'])==0 for j,r in enumerate(rows))
    return key


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n,key in enumerate(pool.map(part,KEYS),1):
            if n%4==0 or n==1:
                print(n,'of',len(KEYS),'notebook pairs',round(perf_counter()-start,1),flush=True)
    for policy in ('play','random'):
        rows=[r for key in KEYS for r in read(OUT/'work'/'practice'/f'{key}-{policy}.csv')]
        write(BASE/f'{policy}.csv',rows)


if __name__=='__main__':
    main()
