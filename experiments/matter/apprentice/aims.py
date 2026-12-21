"""Decide a goal and three policies before seeing a new workpiece."""
from visits import stream, observe
from freeplay import wiring, sight, LIMIT
from panel import Panel
from sequence import mispair, next_move, Edge
from effects import questions, Effects, strongest


def make_plan(key,episodes,pair,*,requested=None,coupled=False):
    candidates=questions(episodes) if requested is None else [requested]
    dependency=strongest(episodes) if coupled else ()
    code=''.join(map(str,dependency))
    target,estimate,policy=Effects(episodes,pair,bond=dependency).plan(candidates,LIMIT)
    if requested is None and estimate<=0:
        return dict(target=None,forecast=0.,policies={},pair=pair,bond=code)
    altered=mispair(episodes,stream(92,key,*pair))
    _,_,shuffled=Effects(altered,pair,bond=dependency).plan([target],LIMIT)
    _,_,literal=Effects(episodes,pair,literal=True).plan([target],LIMIT)
    return dict(target=target,forecast=estimate,pair=pair,bond=code,
                policies=dict(hit=policy,shuffled=shuffled,literal=literal,chance={}))


def attempt(key,plan,n,cut,a,b,seed,grain='rows'):
    matrix=wiring(key)
    v=observe(n,cut,a,b,grain,key)
    assert plan['target'] is not None and plan['pair']==v[2:4]
    rows={}
    trace=None
    cache={}
    for group,policy in plan['policies'].items():
        if not policy and 'empty' in cache:
            path,fallback=cache['empty']
        else:
            station=Panel(n,cut,a,b,seed,matrix,grain)
            state=sight(station,v.first,v.second)
            path=[]
            fallback=0
            rng=stream(93,key,seed)
            for left in range(LIMIT,0,-1):
                fallback+=int((state,left) not in policy)
                move=next_move(policy,state,left,n,cut,rng)
                station.press(move.button,cut+move.offset,move.power)
                after=sight(station,v.first,v.second)
                path.append(Edge(state,move,after))
                state=after
                if state[3:]==plan['target']:
                    break
            assert station.w.residual()==0
            if not policy:
                cache['empty']=path,fallback
        rows[group]=int(path[-1].after[3:]==plan['target'])
        if group=='hit':
            rows['fallback']=fallback
            trace=path
    rows['residual']=0
    return trace,rows
