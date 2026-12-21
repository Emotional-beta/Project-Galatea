"""Frozen one-shot tests. The chooser is never given the evaluator or world state."""
from visits import OUT, run, event, read, write, stream, observe, marks
from practice import KEYS
from mind import Model, Feel, Move, replay, choose, unseen, scramble, signature
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from functools import lru_cache
import numpy as np

USES={
    'firm':np.array([[0,0,0,0],[0,0,0,1]],bool),
    'soft':np.array([[0,0,0,0],[1,1,0,0]],bool),
}
DAYS=(254,282,310,338)
FILES=('choices','properties','predictions')


def swap_outcomes(events,rng):
    """Keep both colour marks, visible texture and mirror choice fixed."""
    out=list(events)
    groups=defaultdict(list)
    for i,e in enumerate(events):
        groups[e.sight[2:],e.move.turn].append(i)
    for ii in groups.values():
        for i,j in zip(ii,rng.permutation(ii)):
            out[i]=events[i]._replace(feel=events[j].feel)
    return out


def cards(key):
    # Each block contains all four colour pairs. No training seam is reused.
    for block in range(4):
        rng=stream(20,key,block)
        n=12 if block==0 else 16
        cuts=(4,6,8,6) if block==0 else (4,6,10,12)
        stock=('move','grow','shift','shift')[block]
        for j,c in enumerate(rng.permutation(cuts)):
            a,b=divmod(j,2)
            yield dict(card=4*block+j,stock=stock,n=n,cut=int(c),a=a,b=b,
                       grain='shift' if stock=='shift' else 'rows',
                       seed=int(rng.integers(1,2**31)))


def model_set(book,key,uniform):
    models={'memory':Model(book),
            'within':Model(swap_outcomes(book,stream(21,key))),
            'erase':Model(scramble(book,stream(22,key))),
            'absolute':Model(book,relative=False)}
    if uniform is not None:
        models['uniform']=Model(uniform)
    return models


def as_move(m):
    return Move(*map(int,m))


def test_card(key,card,subject,book,uniform,models,stages):
    n,c,a,b,grain,seed,j=(card[k] for k in ('n','cut','a','b','grain','seed','card'))
    sight=observe(n,c,a,b,grain,key)
    header={**subject,**card,**marks(sight)}
    # A common test draw excludes replays of either training history. Only
    # the resident's own events are used in constructing their predictor.
    excluded=book+uniform if uniform is not None else book
    moves=unseen(sight,excluded,stream(23,key,j))
    novel_abs={e.move for e in book}
    novel_rel={signature(e.sight,e.move) for e in book}
    pred={name:model.predict(sight,moves) for name,model in models.items()}
    proposals={}
    for i,(use,want) in enumerate(USES.items()):
        for name,p in pred.items():
            k=choose(p,want)
            proposals[use,name]=(as_move(moves[k]),float(p[k][want].sum()))
        proposals[use,'copy']=(replay(book,sight,want,stream(24,key,j,i)),None)
        proposals[use,'chance']=(as_move(moves[0]),None)
    # Record all ex ante predictions before running the physical tests.
    forecast={age:model.predict(sight,moves[:1])[0] for age,model in stages.items()}
    firm_move=proposals['firm','memory'][0]
    def predicted_hand(v):
        p=models['memory'].predict(v,firm_move)[0]
        return float(p.sum(axis=0)@np.arange(4))
    f1=predicted_hand(sight)
    f2=predicted_hand(sight._replace(texture=1-sight.texture))
    pref=int(f1>f2) if abs(f1-f2)>1e-12 else int(stream(25,key,j).integers(2))

    @lru_cache(None)
    def trial(action,kind):
        return run(n,c,a,b,action,seed,grain=kind,detailed=action==firm_move)

    choices=[]
    for (use,name),(action,expect) in proposals.items():
        out=trial(action,grain)
        new=int(action not in novel_abs and signature(sight,action) not in novel_rel)
        assert new or name=='copy'
        matching=sum(e.sight[2:]==sight[2:] and USES[use][e.feel] for e in book)
        choices.append(dict(**header,use=use,method=name,**action._asdict(),
                            expected=expect,novel=new,matching=matching,
                            power_total=action.power+action.power2,
                            nearest=min(abs(action.row+.5-c),abs(action.row2+.5-c)),
                            lamp=out.lamp,touch=out.touch,k=out.k,links=out.links,
                            hit=int(USES[use][out.lamp,out.touch]),residual=out.residual))
    x=trial(firm_move,grain)
    y=trial(firm_move,'band')
    assert (x.lamp,x.links)==(y.lamp,y.links) and abs(x.g-y.g)<1e-10
    props=[dict(**header,**firm_move._asdict(),forecast_first=f1,forecast_other=f2,
                chose_first=pref,lamp=x.lamp,links=x.links,g=x.g,first_touch=x.touch,
                other_touch=y.touch,first_k=x.k,other_k=y.k,distinguishable=int(x.touch!=y.touch),
                right=int(x.touch!=y.touch and pref==int(x.touch>y.touch)),
                first_residual=x.residual,other_residual=y.residual)]
    response=trial(as_move(moves[0]),grain)
    forecasts=[]
    for age,p in forecast.items():
        true=np.zeros((2,4))
        true[response.lamp,response.touch]=1
        forecasts.append(dict(**header,age=age,**as_move(moves[0])._asdict(),
                              lamp=response.lamp,touch=response.touch,
                              p_light=float(p[1].sum()),p_felt=float(p[response.lamp,response.touch]),
                              brier=float(np.square(p-true).sum()),
                              correct=int(int(p[1].sum()>.5)==response.lamp),
                              residual=response.residual))
    return choices,props,forecasts


def exam(book,key,who,day=0,uniform=None):
    subject=dict(subject=who,key=key,day=day,visits=len(book))
    models=model_set(book,key,uniform)
    ages=sorted({0,len(book),*(v for v in (16,48,96) if v<len(book) and not day)})
    stages={age:Model(book[:age]) if age!=len(book) else models['memory'] for age in ages}
    result=[[],[],[]]
    for card in cards(key):
        for allrows,rows in zip(result,test_card(key,card,subject,book,uniform,models,stages)):
            allrows.extend(rows)
    return result


@lru_cache(None)
def get_books(policy):
    books=defaultdict(list)
    for row in read(OUT/'controlled'/f'{policy}.csv'):
        key=int(row['key'])
        assert int(row['i'])==len(books[key])
        books[key].append(event(row))
    return books


def evaluate(job):
    study,who,day=job
    if study=='controlled':
        key=who
        book=get_books('play')[key]
        uniform=get_books('random')[key]
    else:
        base=OUT/'lives'/str(who)
        key=int(read(base/'summary.csv')[0]['key'])
        book=[event(r) for t in DAYS if t<=day for r in read(base/f'day{t}.csv')]
        uniform=None
    return exam(book,key,who,day,uniform)


def main():
    parser=ArgumentParser()
    parser.add_argument('study',choices=('controlled','lives'))
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.study=='controlled':
        jobs=[('controlled',key,0) for key in KEYS]
    else:
        jobs=[('lives',who,day) for who in range(8) for day in DAYS]
    data=[[],[],[]]
    t=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,tables in enumerate(pool.map(evaluate,jobs),1):
            for scope,rows in zip(data,tables):
                scope.extend(rows)
            if i==1 or i%4==0:
                print(args.study,i,len(jobs),round(perf_counter()-t,1),flush=True)
    for name,rows in zip(FILES,data):
        write(OUT/args.study/(name+'.csv'),rows)


if __name__=='__main__':
    main()
