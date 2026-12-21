"""Boundary between what a resident experiences and what the researcher records."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import csv
import numpy as np
from mind import Event, Sight, Move, Feel, play, draw_move
from bench import run

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
SEED=203217
ROWS=12


def stream(*key):
    return np.random.default_rng([SEED,*map(int,key)])


def write(path,rows):
    if not rows:
        raise ValueError('empty data')
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def palette(key):
    return tuple(map(int,stream(10,key).integers(2,size=3)))


def observe(n,cut,a,b,grain,key):
    u,v,t=palette(key)
    return Sight(n,cut,a^u,b^v,int(grain=='band')^t)


def marks(s):
    return dict(size=s.size,line=s.line,first=s.first,second=s.second,texture=s.texture)


def event(row):
    return Event(Sight(*(int(row[k]) for k in Sight._fields)),
                 Move(*(int(row[k]) for k in Move._fields)),
                 Feel(*(int(row[k]) for k in Feel._fields)))


def new_trial(key,index,events,policy='play',tick=-1,site=-1):
    supply=stream(11,key,index if tick<0 else tick,site+1)
    n=ROWS
    cut=int(supply.choice((3,5,7,9)))
    a,b=map(int,supply.integers(2,size=2))
    grain='rows' if supply.random()<.72 else 'band'
    seed=int(supply.integers(1,2**31))
    view=observe(n,cut,a,b,grain,key)
    exploration=stream(12,key,index if tick<0 else tick,site+1)
    if policy=='play':
        action=play(events,view,exploration)
    elif policy=='random':
        action=draw_move(view,exploration)
    else:
        raise ValueError(policy)
    result=run(n,cut,a,b,action,seed,grain=grain)
    feel=Feel(result.lamp,result.touch)
    memory=Event(view,action,feel)
    audit=dict(key=key,i=index,tick=tick,site=site,policy=policy,**marks(view),
               **action._asdict(),**feel._asdict(),a=a,b=b,grain=grain,seed=seed,
               k=result.k,links=result.links,residual=result.residual)
    return memory,audit


def train(key,count,policy='play'):
    book=[]
    rows=[]
    for index in range(count):
        memory,row=new_trial(key,index,book,policy)
        book.append(memory)
        rows.append(row)
    return book, rows
