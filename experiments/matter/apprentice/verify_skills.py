"""Reconstruct each memory from preceding visits and compare choices off-line."""
from collections import Counter
import json

from remember_life import ROOT, DAYS, MODES, SOURCES, life, acquire, operate, pick
from freeplay import decode
from visits import read, write, stream


def day(tick):
    return tick//life.DAY + 1


def audit(branch):
    person = life.identity(branch)
    key = person['key']
    folder = ROOT/str(branch)
    book = list(map(decode,read(SOURCES[branch].with_suffix('.csv'))))
    success = {p:[] for p in ('00','01','10','11')}
    attempts, skills, trials = Counter(), {}, []
    for end in DAYS:
        for r in read(folder/f'day{end}.csv'):
            i,tick,cut,a,b,seed = (int(r[k]) for k in ('i','tick','cut','a','b','seed'))
            pair = r['first']+r['second']
            path = decode(r)
            assert i == len(book) and int(r['key']) == key and int(r['residual']) == 0
            assert tuple(map(int,pair)) == path[0].before[:2]
            assert all(x.after == y.before for x,y in zip(path,path[1:]))
            book.append(path)
            if r['use'] in MODES:
                skill = skills[pair]
                assert skill['when'] < tick and max(skill['demos']) < i
                n = sum(map(sum,skill['records'].values()))
                method, draws = pick(skill,stream(121,key,*map(int,pair),n))
                assert method == r['use'] and draws == json.loads(r['samples'])
                assert skill['target'] == json.loads(r['target'])
                data = dict(branch=branch,person=person['id'],pair=pair,i=i,day=day(tick),tick=tick,
                            after_reload=int(day(tick)>DAYS[0]),site=r['site'],cut=cut,seed=seed,
                            use=method,hit=int(r['hit']))
                for mode in MODES:
                    other,hit = operate(key,skill,mode,cut,a,b,seed)
                    if method==mode:
                        assert path==other and hit==data['hit']
                    data[mode] = hit
                    data[mode+'_steps'] = json.dumps(other,separators=(',',':'))
                skill['records'][method][1-data['hit']] += 1
                trials.append(data)
            else:
                assert pair not in skills
                if r['use']=='search':
                    attempts[pair]+=1
                    assert int(r['attempt']) == attempts[pair] <= 8
                    target = tuple(json.loads(r['target']))
                    assert int(r['hit']) == int(path[-1].after[3:]==target)
                    if r['hit']=='1':
                        success[pair].append(i)
                    ready = bool(success[pair]) and (len(success[pair])==3 or attempts[pair]==8)
                    assert ready==(r['formed']=='1')
                    if ready:
                        skills[pair] = acquire(book,success[pair],target,tick)
                else:
                    assert r['use']=='explore' and not r['formed']
        memory = json.loads((folder/f'memory{end}.json').read_text(encoding='utf8'))
        assert memory['count']==len(book) and memory['key']==key
        assert memory['examples']==success and memory['tries']=={k:attempts[k] for k in success}
        assert memory['skills']==json.loads(json.dumps(skills))
    records = []
    for pair, skill in sorted(skills.items()):
        uses = [r for r in trials if r['pair']==pair]
        winners = [r for r in uses if r['rule'] and not r['first']]
        row = dict(branch=branch,person=person['id'],pair=pair,target=''.join(map(str,skill['target'])),
                   day=day(skill['when']),tick=skill['when'],examples=json.dumps(skill['demos']),
                   trials=len(uses),made=sum(r['hit'] for r in uses),
                   after_reload=sum(r['after_reload'] for r in uses),
                   made_after=sum(r['after_reload']*r['hit'] for r in uses),
                   rule_only=len(winners),first_only=sum(r['first'] and not r['rule'] for r in uses))
        for mode in MODES:
            used = [r for r in uses if r['use']==mode]
            row[mode+'_used']=len(used)
            row[mode+'_made']=sum(r['hit'] for r in used)
            row[mode+'_on_all']=sum(r[mode] for r in uses)
            row[mode+'_after']=sum(r['after_reload'] for r in used)
        records.append(row)
    return records,trials


if __name__ == '__main__':
    records,trials = [],[]
    for branch in range(len(SOURCES)):
        a,b = audit(branch)
        records.extend(a)
        trials.extend(b)
    summary = read(ROOT/'summary.csv')
    assert len(records) == sum(int(r['skills']) for r in summary)
    assert len(trials) == sum(int(r['uses']) for r in summary)
    assert sum(r['hit'] for r in trials) == sum(int(r['hits']) for r in summary)
    write(ROOT/'skills.csv',records)
    write(ROOT/'uses.csv',trials)
    print('skills',len(records),'reuse visits',len(trials),'matched')
    print({k:sum(r[k] for r in records) for k in list(records[0])[7:]})
