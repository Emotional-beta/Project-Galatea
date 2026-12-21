"""Learn a sequence from unnamed button/sensor transitions. See PANEL.md."""
from visits import OUT, read, write, observe, stream
from freeplay import enter, decode, LIMIT, Explorer, sight, wiring
from sequence import Edge, Routes, mispair, fit_row, next_move, random_press
from panel import Panel
from exam import cards, USES
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from argparse import ArgumentParser
import json

ROOT=OUT/'panel'
INDICES=range(2000,2032)
METHODS=('route','mispair','random','rewire','copy','order','last')


def objective(use):
    acceptable=USES[use]
    return lambda v: not v.warm and bool(acceptable[v.light,v.hand])


def collect(key):
    explorer=Explorer()
    return [enter(key,i,explorer)[1] for i in range(160)]


def evidence(episodes):
    moves=set()
    buttons=set()
    for episode in episodes:
        sequence=tuple(e.move for e in episode)
        for i in range(len(sequence)):
            for j in range(i+1,len(sequence)+1):
                part=sequence[i:j]
                moves.add(part)
                buttons.add(tuple(m.button for m in part))
    return moves,buttons


def past_successes(episodes,start,goal):
    result=[]
    for ep in episodes:
        if ep[0].before!=start:
            continue
        for i,e in enumerate(ep):
            if goal(e.after):
                result.append([x.move for x in ep[:i+1]])
                break
    return result


def evaluate(key,who,day,instances):
    episodes=[decode(r) for r in instances]
    moves,buttons=evidence(episodes)
    actual=Routes(episodes)
    control=Routes(mispair(episodes,stream(44,key)))
    current=wiring(key)
    shift=int(stream(45,key).integers(1,4))
    invalid=current[shift:]+current[:shift]
    assert all(x!=y for x,y in zip(current,invalid))
    out=[]
    plans={}
    for use in USES:
        goal=objective(use)
        plans[use]=actual.plan(goal,LIMIT),control.plan(goal,LIMIT)
    for card in cards(key):
        n,cut,a,b,j=(card[k] for k in ('n','cut','a','b','card'))
        # Independent physical stream from the previous machine.
        seed=int(stream(46,key,j).integers(1,2**31))
        view=observe(n,cut,a,b,card['grain'],key)
        for u,use in enumerate(USES):
            goal=objective(use)
            main,wrong=plans[use]
            original=[]
            for mi,method in enumerate(METHODS):
                rng=stream(47,key,j,u)
                intervention=stream(48,key,j,u,mi)
                mapping=invalid if method=='rewire' else current
                station=Panel(n,cut,a,b,seed,mapping,card['grain'])
                state=sight(station,view.first,view.second)
                policy=wrong if method=='mispair' else main
                forced=None
                path=[]
                successes=[]
                fallback=0
                if method=='copy':
                    options=past_successes(episodes,state,goal)
                    if options:
                        forced=options[int(intervention.integers(len(options)))]
                if method in ('order','last'):
                    last=int(method=='last')
                    perm=intervention.permutation(len(original)-last)
                    forced=[original[ix] for ix in perm]
                    if last:
                        forced.append(original[-1])
                limit=LIMIT if forced is None else len(forced)
                for step in range(limit):
                    if forced is not None:
                        action=fit_row(forced[step],n,cut)
                    elif method in ('copy','random'):
                        fallback+=1
                        action=random_press(n,cut,rng)
                    else:
                        left=limit-step
                        fallback+=int((state,left) not in policy)
                        action=next_move(policy,state,left,n,cut,rng)
                    station.press(action.button,cut+action.offset,action.power)
                    new=sight(station,view.first,view.second)
                    path.append(Edge(state,action,new))
                    state=new
                    successes.append(int(goal(state)))
                    if successes[-1] and method not in ('order','last'):
                        break
                route=tuple(e.move for e in path)
                if method=='route':
                    original=route
                if method in ('order','last'):
                    assert sorted(route)==sorted(original)
                codes=tuple(m.button for m in route)
                raw=''.join(str(mapping[c]) for c in codes)
                out.append(dict(subject=who,key=key,day=day,visits=len(episodes),
                                card=j,n=n,cut=cut,a=a,b=b,grain=card['grain'],
                                stock=card['stock'],seed=seed,first=view.first,second=view.second,
                                use=use,method=method,hit=successes[-1],ever=max(successes),
                                fallback=fallback,length=len(path),novel=int(route not in moves),
                                new_buttons=int(codes not in buttons),altered=int(original!=route),
                                action_codes=raw,wiring=''.join(map(str,mapping)),
                                warm=state.warm,lamp=state.light,touch=state.hand,
                                residual=station.w.residual(),steps=json.dumps(path,separators=(',',':'))))
    return out


def run(job):
    study,who=job
    folder=ROOT/study
    if study=='controlled':
        history=collect(who)
        return history,evaluate(who,who,0,history)
    home=folder/str(who)
    key=int(read(home/'summary.csv')[0]['key'])
    rows=[]
    cases=[]
    for day in (394,450):
        rows.extend(read(home/f'day{day}.csv'))
        cases.extend(evaluate(key,who,day,rows))
    return [],cases


def main():
    parser=ArgumentParser()
    parser.add_argument('study',choices=('controlled','lives'))
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    group=INDICES if args.study=='controlled' else range(8)
    train=[]
    tests=[]
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(h,x) in enumerate(pool.map(run,[(args.study,who) for who in group]),1):
            train.extend(h)
            tests.extend(x)
            print(args.study,i,'of',len(group),round(perf_counter()-start,1),flush=True)
    if train:
        write(ROOT/args.study/'practice.csv',train)
    write(ROOT/args.study/'exam.csv',tests)


if __name__=='__main__':
    main()
