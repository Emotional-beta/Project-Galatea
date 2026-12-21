"""Replay the first personal CBD result. Compare fixed paths on shared worlds."""
import json
from itertools import permutations
from visits import OUT, read, write, stream
from panel import Panel
from freeplay import decode, wiring
from panel_study import evidence
from effects import readings
from aims import make_plan, attempt

FOLDER=OUT/'aim'
BRANCH=3


def main():
    old=[decode(r) for r in read(OUT/'panel/lives'/str(BRANCH)/'day394.csv')]
    visits=read(FOLDER/'lives'/str(BRANCH)/'day450.csv')
    seen=readings(old)
    first=next(r for r in visits if r['hit']=='1')
    key=int(first['key'])
    n,cut,a,b,origin=[int(first[k]) for k in ('n','cut','a','b','seed')]
    target=tuple(json.loads(first['target']))
    assert target not in seen and target==(0,1,3)
    trained=list(old)
    for r in visits:
        if r==first:
            break
        trained.append(decode(r))
        assert target not in readings(trained)
    assert first['novel']=='1' and first['fallback']=='0'
    pair=int(first['first']),int(first['second'])
    plan=make_plan(key,old,pair)
    assert plan['target']==target
    path,result=attempt(key,plan,n,cut,a,b,origin)
    assert path==decode(first) and result['hit']==1
    original=tuple(e.move for e in path)
    assert len(original)==3
    moves,keys=evidence(trained)
    prior_buttons=int(tuple(m.button for m in original) in keys)
    lines=[f'Old visits {len(old)}, before this visit {len(trained)}, '
           f'full procedure seen {int(original in moves)}, buttons alone seen {prior_buttons}']
    presses=[]
    for i,e in enumerate(path):
        hits=[(k+1,j+1,p) for k,ep in enumerate(old) for j,p in enumerate(ep) if p.move==e.move]
        assert hits
        for k,j,p in hits:
            presses.append(dict(position=i+1,visit=k,step=j,before=json.dumps(p.before),
                                move=json.dumps(p.move),after=json.dumps(p.after)))
        lines.append(f'step {i+1}: {len(hits)} previous uses of this exact mapped gesture')
    write(FOLDER/'prior_gestures.csv',presses)
    alternatives=list(permutations(original))+[original[:i]+original[i+1:] for i in range(3)]
    rows=[]
    for rep in range(-1,96):
        seed=origin if rep<0 else int(stream(95,key,rep).integers(1,2**31))
        for commands in alternatives:
            station=Panel(n,cut,a,b,seed,wiring(key))
            trace=[]
            for m in commands:
                station.press(m.button,cut+m.offset,m.power)
                trace.append(station.sense())
            if rep<0 and commands==original:
                assert [e.after[2:] for e in path]==trace
            rows.append(dict(rep=rep,seed=seed,buttons=''.join('ABCD'[m.button] for m in commands),
                             hit=int(trace[-1][1:]==target),ever=int(any(t[1:]==target for t in trace)),
                             residual=station.w.residual(),signals=json.dumps(trace)))
    write(FOLDER/'day398.csv',rows)
    for r in rows[:len(alternatives)]:
        subset=[t for t in rows if t['rep']>=0 and t['buttons']==r['buttons']]
        lines.append(f"{r['buttons']} original {r['hit']}, new {sum(t['hit'] for t in subset)}/96, "
                     f"ever {sum(t['ever'] for t in subset)}/96")
    msg='\n'.join(lines)+'\n'
    print(msg)
    (FOLDER/'day398.txt').write_text(msg,encoding='utf8')


if __name__=='__main__':
    main()
