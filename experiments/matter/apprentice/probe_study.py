"""One blind experiment per unfamiliar mark pair, followed by frozen transfer."""
from visits import OUT, read, write, stream, observe
from freeplay import decode, sight, wiring, LIMIT
from panel import Panel
from panel_study import objective, past_successes
from sequence import Routes, anonymous, next_move, random_press, fit_row, Edge
from inquiry import Inquiry
from exam import USES
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import json

ROOT=OUT/'probe'
METHODS=('active','random_probe','pooled','copy','chance')


def diagnose(key,pair,episodes,*,retune=False):
    """No goal or test card enters this step."""
    n,cut=12,6
    first=observe(n,cut,*pair,'rows',key)
    learner=Inquiry(episodes,n,cut)
    assert len(learner.labels)==3 and first[2:4] not in learner.labels
    seed=int(stream(81,key,*pair).integers(1,2**31))
    guesses={'pooled':learner.weights()}
    probes=[]
    question=learner.propose()
    random=random_press(n,cut,stream(82,key,*pair))
    actions=(('active',question),('random_probe',random))
    if retune:
        actions=(('same_button',random._replace(button=question.button)),)
    for name,move in actions:
        panel=Panel(n,cut,*pair,seed,wiring(key))
        panel.press(move.button,move.offset+cut,move.power)
        z=panel.sense()
        relevance=learner.weights(move,tuple(z))
        guesses[name]=relevance
        note=dict(key=key,a=pair[0],b=pair[1],seed=seed,first=first.first,second=first.second,
                  method=name,**move._asdict(),gain=learner.expected_gain(move),
                  **z._asdict(),operation=wiring(key)[move.button],residual=panel.w.residual())
        for i,(ref,weight) in enumerate(relevance.items()):
            note['pair'+str(i)]=''.join(map(str,ref))
            note['weight'+str(i)]=weight
        probes.append(note)
    return guesses,probes


def nearest_success(episodes,relevance,goal):
    starts={p[0].before for p in episodes}
    options={s:past_successes(episodes,s,goal) for s in sorted(starts)}
    valid=[s for s in options if options[s]]
    if not valid:
        return []
    highest=max(relevance[s[:2]] for s in valid)
    return [m for s in valid if relevance[s[:2]]==highest for m in options[s]]


def test_pair(key,pair,episodes,cards,uses,*,retune=False):
    weights,observations=diagnose(key,pair,episodes,retune=retune)
    if retune:
        del weights['pooled']
    models={name:Routes(episodes,relevance=w) for name,w in weights.items()}
    out=[]
    for ui,use in enumerate(uses):
        goal=objective(use)
        policies={name:model.plan(goal,LIMIT) for name,model in models.items()}
        old=[] if retune else nearest_success(episodes,weights['active'],goal)
        for j,n,cut,seed in cards:
            v=observe(n,cut,*pair,'shift',key)
            for method in (('same_button',) if retune else METHODS):
                rng=stream(84,key,*pair,j,ui)
                station=Panel(n,cut,*pair,seed,wiring(key),'shift')
                state=sight(station,v.first,v.second)
                plan=policies.get(method,{})
                forced=None
                if method=='copy' and old:
                    forced=old[int(stream(85,key,*pair,j,ui).integers(len(old)))]
                path=[]
                fallback=0
                for step in range(LIMIT if forced is None else len(forced)):
                    if forced is None:
                        here=anonymous(state)
                        fallback+=int((here,LIMIT-step) not in plan)
                        chosen=next_move(plan,here,LIMIT-step,n,cut,rng)
                    else:
                        chosen=fit_row(forced[step],n,cut)
                    station.press(chosen.button,cut+chosen.offset,chosen.power)
                    after=sight(station,v.first,v.second)
                    path.append(Edge(state,chosen,after))
                    state=after
                    if goal(state):
                        break
                out.append(dict(subject=key,card=j,use=use,method=method,n=n,cut=cut,a=pair[0],
                                b=pair[1],seed=seed,first=v.first,second=v.second,
                                history=len(episodes),has_precedent=(int(bool(old)) if not retune else
                                int(any(goal(e.after) for ep in episodes for e in ep))),
                                length=len(path),fallback=fallback,hit=int(goal(state)),
                                warm=state.warm,lamp=state.light,touch=state.hand,
                                residual=station.w.residual(),steps=json.dumps(path,separators=(',',':'))))
    return observations,out


def jobs(natural):
    books=defaultdict(list)
    if natural:
        base=OUT/'panel'/'controlled'
        for row in read(base/'practice.csv'):
            books[int(row['key'])].append(decode(row))
        # The original cold starts, including branches with no successful precedent.
        tests=defaultdict(list)
        for r in read(base/'exam.csv'):
            if (r['method'],r['stock'],r['use'])!=('route','shift','firm'):
                continue
            tests[int(r['key']),int(r['a']),int(r['b'])].append(tuple(int(r[k])
                for k in ('card','n','cut','seed')))
        assert len(tests)==32*4
        for (key,a,b),cards in tests.items():
            held=observe(12,6,a,b,'rows',key)[2:4]
            records=[p for p in books[key] if p[0].before[:2]!=held]
            yield key,(a,b),records,cards,('firm',)
    else:
        for r in read(ROOT/'practice.csv'):
            books[int(r['key'])].append(decode(r))
        assert set(books)==set(range(3000,3064))
        people=read(ROOT/'cohort.csv')
        assert len(people)==len(books)
        for r in people:
            key=int(r['key'])
            pair=int(r['a']),int(r['b'])
            assert pair==divmod(int(stream(80,key).integers(4)),2)
            assert len(books[key])==160
            gen=stream(83,key)
            cards=[(j,16,int(c),int(gen.integers(1,2**31))) for j,c in
                   enumerate(gen.permutation([4,6,10,12]*2))]
            yield key,pair,books[key],cards,tuple(USES)


def process(job):
    return test_pair(*job)


def main():
    parser=ArgumentParser()
    parser.add_argument('--natural',action='store_true')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    trials=[]
    tests=[]
    inputs=list(jobs(args.natural))
    folder=ROOT/'natural' if args.natural else ROOT
    start=perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,(probes,exam) in enumerate(pool.map(process,inputs),1):
            trials+=probes
            tests+=exam
            if i==1 or i%8==0:
                print('group',i,'of',len(inputs),round(perf_counter()-start,1),flush=True)
    assert len(tests)==len(METHODS)*(256 if args.natural else 1024)
    assert all(r['residual']==0 for r in trials+tests)
    write(folder/'signals.csv',trials)
    write(folder/'exam.csv',tests)


if __name__=='__main__':
    main()
