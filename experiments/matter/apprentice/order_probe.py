"""Retrospective fixed-path tests of selected panel successes, single process."""
from itertools import permutations
import json

from panel_study import ROOT, USES, objective
from freeplay import decode, sight, wiring
from panel import Panel
from visits import observe, read, stream, write


def pairs(study):
    rows = read(ROOT/study/'exam.csv')
    def identity(r):
        return r['subject'], r['card'], r['use'], r['day']
    controls = {identity(r): r for r in rows if r['method']=='last'}
    for r in rows:
        if r['method']!='route':
            continue
        last = controls[identity(r)]
        if study=='controlled':
            if (r['stock'],r['hit'],r['new_buttons'],r['fallback'],last['ever']) != (
                    'shift','1','1','0','0'):
                continue
        elif identity(r)!=('1','10','firm','450'):
            continue
        for k in ('key','n','cut','a','b','grain','seed','wiring','first','second'):
            assert r[k]==last[k], (identity(r),k)
        yield r,last


def replay(r, moves, seed):
    key,n,cut,a,b = (int(r[k]) for k in ('key','n','cut','a','b'))
    v = observe(n,cut,a,b,r['grain'],key)
    panel = Panel(n,cut,a,b,seed,wiring(key),r['grain'])
    trace = [sight(panel,v.first,v.second)]
    for m in moves:
        panel.press(m.button,cut+m.offset,m.power)
        trace.append(sight(panel,v.first,v.second))
    return trace


def ever(r,trace):
    return int(any(map(objective(r['use']),trace[1:])))


def verified(r):
    edges = decode(r)
    moves = tuple(e.move for e in edges)
    trace = replay(r,moves,int(r['seed']))
    assert len(edges)==int(r['length'])
    assert all((e.before,e.after)==(trace[i],trace[i+1]) for i,e in enumerate(edges)), r
    assert ''.join(map(str,wiring(int(r['key']))))==r['wiring']
    assert ''.join(r['wiring'][m.button] for m in moves)==r['action_codes']
    assert ever(r,trace)==int(r['ever'])
    assert objective(r['use'])(trace[-1])==int(r['hit'])
    return moves


def check_pair(r,last):
    a,b = verified(r),verified(last)
    assert a[-1]==b[-1] and sorted(a)==sorted(b)
    return a,b


def seeds(r,count):
    key,card = int(r['key']),int(r['card'])
    u = list(USES).index(r['use'])
    values = [int(stream(72,key,card,u,i).integers(1,2**31)) for i in range(count)]
    assert len(set(values+[int(r['seed'])]))==count+1
    return values


def orders(moves):
    return [p+moves[-1:] for p in sorted(set(permutations(moves[:-1])))]


def buttons(moves):
    return ''.join('ABCD'[m.button] for m in moves)


def controlled():
    samples, trials, perms = [],[],[]
    for r,last in pairs('controlled'):
        a,b = check_pair(r,last)
        info = {k:r[k] for k in ('subject','key','card','use','seed','length')}
        paired = []
        for rep,seed in enumerate(seeds(r,24)):
            x,y = (ever(r,replay(r,m,seed)) for m in (a,b))
            paired.append((x,y))
            trials.append(dict(**info,rep=rep,new_seed=seed,route=x,last=y))
        hits = []
        if len(a)<=5:
            for m in orders(a):
                hit = ever(r,replay(r,m,int(r['seed'])))
                hits.append(hit)
                perms.append(dict(**info,route=int(m==a),last=int(m==b),
                                  buttons=buttons(m),moves=json.dumps(m),ever=hit))
        samples.append(dict(**info,route=buttons(a),last=buttons(b),
                            route_hits=sum(x for x,y in paired),last_hits=sum(y for x,y in paired),
                            route_only=paired.count((1,0)),last_only=paired.count((0,1)),
                            n_orders=len(hits),orders_hit=sum(hits) if hits else '',
                            fraction=sum(hits)/len(hits) if hits else ''))
    write(ROOT/'order_probe.csv',samples)
    write(ROOT/'order_probe_pairs.csv',trials)
    write(ROOT/'order_probe_orders.csv',perms)
    return samples,trials,perms


def example():
    (r,last), = pairs('lives')
    a,b = check_pair(r,last)
    assert r['wiring'][0]=='0' and r['wiring'][a[-1].button]=='2'
    wait = r['wiring'].index('3')
    alt = tuple(m._replace(button=wait) if m.button==0 else m for m in a)
    data = []
    for rep,seed in enumerate([int(r['seed'])]+seeds(r,64),-1):
        base = replay(r,a,seed)
        for m in orders(a)+[alt]:
            trace = base if m==a else replay(r,m,seed)
            data.append(dict(subject=r['subject'],day=r['day'],key=r['key'],card=r['card'],
                             use=r['use'],rep=rep,seed=seed,buttons=buttons(m),
                             route=int(m==a),last=int(m==b),wait=int(m==alt),moves=json.dumps(m),
                             ever=ever(r,trace),same_trace=int(trace==base),
                             turns=sum(x.turned!=y.turned for x,y in zip(trace,trace[1:])),
                             views=json.dumps(trace)))
    write(ROOT/'order_probe_case.csv',data)
    return data


def main():
    samples,trials,perms = controlled()
    case = example()
    short = [s for s in samples if s['n_orders']]
    lines = [
        'Post-selected shift successes against failed last controls. Fixed paths, ever after any press.',
        f"{len(samples)} samples from {len(set(s['subject'] for s in samples))} subjects. Original route and last traces verified.",
        f"24 paired new seeds per sample. route {sum(t['route'] for t in trials)}/{len(trials)}, last {sum(t['last'] for t in trials)}/{len(trials)}.",
        f"route only {sum(s['route_only'] for s in samples)}, last only {sum(s['last_only'] for s in samples)}.",
        'Samples with higher/equal/lower route hits '+str([sum((s['route_hits']-s['last_hits'])*k>0 for s in samples) if k else sum(s['route_hits']==s['last_hits'] for s in samples) for k in (1,0,-1)]),
        f"Length <=5, original seed, all distinct prefix orders including route. {len(short)} samples, {sum(p['ever'] for p in perms)}/{len(perms)} orders hit.",
        f"Mean within-sample fraction {sum(s['fraction'] for s in short)/len(short):.6f}. Only route hits in {sum(s['orders_hit']==1 for s in short)} samples.",
        'Life 1 day 450 card 10 firm. rep -1 is original. B waits. D cools.',
    ]
    for name in sorted(set(t['buttons'] for t in case)):
        original,*fresh = [t for t in case if t['buttons']==name]
        lines.append(f"{name} original {original['ever']}, new {sum(t['ever'] for t in fresh)}/64, identical to route {sum(t['same_trace'] for t in fresh)}/64 traces, {sum(t['turns'] for t in fresh)} turns. Original trace matches route {original['same_trace']}, turns {original['turns']}.")
    report = '\n'.join(lines)+'\n'
    (ROOT/'order_probe.txt').write_text(report,encoding='utf-8')
    print(report)


if __name__=='__main__':
    main()
