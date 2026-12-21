"""Independent panel practice with one stock pair held out per resident."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import count

from visits import OUT, observe, read, stream, write
from freeplay import LIMIT, decode, enter
from sequence import Explorer

KEYS=range(3000,3064)
EPISODES=160
PROBE=OUT/'probe'
CACHE=OUT/'work'/'probe'


def heldout(key):
    return divmod(int(stream(80,key).integers(4)),2)


def supplies(key):
    # Replay just the stock draw before allowing any contact with the panel.
    excluded=heldout(key)
    for index in count():
        stock=stream(42,key,index,0)
        cut=int(stock.choice((3,5,7,9)))
        a,b=map(int,stock.integers(2,size=2))
        if (a,b)!=excluded:
            yield index,cut,a,b,int(stock.integers(1,2**31))


def collect(key,resume):
    path=CACHE/f'{key}.csv'
    cached=resume and path.exists()
    if cached:
        rows=read(path)
        if len(rows)!=EPISODES:
            raise ValueError(f'Incomplete cache for {key}')
    else:
        explorer=Explorer()
        rows=[]
    presses=0
    seen=set()
    for j,draw in zip(range(EPISODES),supplies(key)):
        index,cut,a,b,seed=draw
        if cached:
            row=rows[j]
            episode=decode(row)
        else:
            episode,row=enter(key,index,explorer)
            rows.append(row)
        actual=tuple(int(row[k]) for k in ('key','i','tick','site','n','cut','a','b','seed'))
        if actual!=(key,index,-1,-1,12,cut,a,b,seed) or int(row['residual'])!=0:
            raise ValueError(f'Invalid stock or heat balance at {key}/{index}')
        if not 1<=len(episode)<=LIMIT or len(episode)!=int(row['count']):
            raise ValueError(f'Invalid episode at {key}/{index}')
        presses+=len(episode)
        seen.add((a,b))
    if len(seen)!=3:
        raise ValueError(f'Incomplete stock coverage for {key}')
    if not cached:
        temp=path.with_suffix('.tmp')
        write(temp,rows)
        temp.replace(path)
    a,b=heldout(key)
    view=observe(12,6,a,b,'rows',key)
    return dict(key=key,a=a,b=b,first=view.first,second=view.second,
                episodes=len(rows),presses=presses,skipped=index+1-len(rows))


def main():
    parser=ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        cohort=list(pool.map(partial(collect,resume=args.resume),KEYS))
    write(PROBE/'practice.csv',[row for key in KEYS for row in read(CACHE/f'{key}.csv')])
    write(PROBE/'cohort.csv',cohort)
    print(len(cohort),'residents',sum(r['presses'] for r in cohort),'presses')


if __name__=='__main__':
    main()
