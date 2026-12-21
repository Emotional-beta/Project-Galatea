"""Keep personally induced instructions and use them on later visits, across a save."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json

from self_life import SelfWorkshop, SOURCES, START, life
from visits import OUT, stream, observe, read
from freeplay import PanelWorkshop, LIMIT, sight, wiring
from panel import Panel
from effects import readings
from sequence import fit_row, Edge, Command
from craft_rules import act, infer

ROOT = OUT/'remember'
DAYS = (450,506)
MODES = ('first','rule')
COLUMNS = ('key','i','tick','site','n','cut','a','b','seed','count','steps','hit','residual',
           'first','second','target','attempt','novel','fallback','use','formed','samples')


def mark(pair):
    return ''.join(map(str,pair))


def acquire(book, ids, target, tick):
    episodes = [book[i] for i in ids]
    assert all(ep[-1].after[3:] == target and ep[0].before[:2] == episodes[0][0].before[:2]
               for ep in episodes)
    return dict(when=tick, target=list(target), demos=list(ids), tree=infer(episodes),
                first=[list(e.move) for e in episodes[0]], records={name:[0,0] for name in MODES})


def pick(skill, rng):
    draws = {name:float(rng.beta(1+w,1+loss)) for name,(w,loss) in skill['records'].items()}
    return max(draws,key=draws.get), draws


def operate(key, skill, method, cut, a, b, seed):
    """Apply just the chosen personal memory to one incoming workpiece."""
    v = observe(12,cut,a,b,'rows',key)
    panel = Panel(12,cut,a,b,seed,wiring(key))
    before = sight(panel,v.first,v.second)
    path = []
    assert method in MODES
    length = LIMIT if method=='rule' else len(skill['first'])
    for j in range(length):
        command = act(skill['tree'],before) if method=='rule' else Command(*skill['first'][j])
        move = fit_row(command,12,cut)
        panel.press(move.button,cut+move.offset,move.power)
        after = sight(panel,v.first,v.second)
        path.append(Edge(before,move,after))
        before = after
        if list(after[3:]) == skill['target']:
            break
    assert panel.w.residual()==0
    return path,int(list(before[3:])==skill['target'])


class LearningWorkshop(SelfWorkshop):
    def __init__(self,key,initial,previous=(),memory=None):
        super().__init__(key,initial,coupled=True)
        for plan in self.plans.values():
            if plan['target'] is not None:
                plan['policies'] = {'hit':plan['policies']['hit']}
        self.examples = {mark(pair):[] for pair in self.plans}
        self.skills = {}
        if memory is not None:
            PanelWorkshop.__init__(self,key,initial+list(previous))
            self.seen = readings(self.book)
            self.intended = set(map(tuple,memory['intended']))
            self.examples = memory['examples']
            self.skills = memory['skills']
            for pair,plan in self.plans.items():
                name = mark(pair)
                self.tries[pair] = memory['tries'][name]
                self.hits[pair] = len(self.examples[name])
                if name in self.skills:
                    assert tuple(self.skills[name]['target']) == plan['target']
            assert self.snapshot() == memory
        else:
            assert not previous

    def snapshot(self):
        return dict(key=self.key, count=len(self.book), intended=sorted(map(list,self.intended)),
                    tries={mark(pair):self.tries[pair] for pair in self.plans},
                    examples=self.examples, skills=self.skills)

    def __call__(self,tick,site):
        stock = stream(42,self.key,tick,site+1)
        cut = int(stock.choice((3,5,7,9)))
        a,b = map(int,stock.integers(2,size=2))
        seed = int(stock.integers(1,2**31))
        pair = observe(12,cut,a,b,'rows',self.key)[2:4]
        name = mark(pair)
        skill = self.skills.get(name)
        if skill is None:
            changed = super().__call__(tick,site)
            row = self.audit[-1]
            assert (row['cut'],row['a'],row['b'],row['seed']) == (cut,a,b,seed)
            row['use'] = 'explore' if not row['attempt'] else 'search'
            if row['attempt'] and row['hit']:
                self.examples[name].append(row['i'])
            if self.examples[name] and (self.tries[pair]==8 or self.hits[pair]==3):
                self.skills[name] = acquire(self.book,self.examples[name],self.plans[pair]['target'],tick)
                row['formed'] = 1
        else:
            use = sum(map(sum,skill['records'].values()))
            method, samples = pick(skill,stream(121,self.key,*pair,use))
            path,hit = operate(self.key,skill,method,cut,a,b,seed)
            skill['records'][method][1-hit] += 1
            row = dict(key=self.key,i=len(self.book),tick=tick,site=site,n=12,cut=cut,a=a,b=b,
                       seed=seed,count=len(path),steps=json.dumps(path,separators=(',',':')),
                       hit=hit,residual=0,first=pair[0],second=pair[1],
                       target=json.dumps(skill['target']),use=method,samples=json.dumps(samples))
            for e in path:
                self.explorer.see(e)
            self.book.append(path)
            self.seen.update(readings([path]))
            self.audit.append(row)
            effect = path[-1].after[3:]
            changed = effect != self.last[site]
            self.last[site] = effect
        self.audit[-1] = {k:row.get(k,'') for k in COLUMNS}
        return bool(changed)


def run(branch,resume):
    person = life.identity(branch)
    source = SOURCES[branch]
    initial = read(source.with_suffix('.csv'))
    folder = ROOT/str(branch)
    folder.mkdir(exist_ok=True,parents=True)
    memory, previous, start = None, [], START
    for end in DAYS:
        final = folder/f'day{end}.npz'
        diary = folder/f'day{end}.csv'
        saved = folder/f'memory{end}.json'
        daily = folder/f'daily{end}.csv'
        if final.exists() and not resume:
            raise FileExistsError(f'{final} already exists. Use --resume.')
        if not final.exists():
            shop = LearningWorkshop(person['key'],initial,previous,memory)
            p = life.restore_person(source,shop)
            assert p.tick == start*life.DAY
            assert (p.seed,p.ids[0],p.arm)==(person['seed'],person['id'],person['arm'])
            days = [life.day_record(p,shop,person) for _ in range(end-start)]
            life.save_rows(diary,shop.audit)
            life.save_rows(daily,days)
            saved.write_text(json.dumps(shop.snapshot(),indent=2),encoding='utf8')
            temp = final.with_suffix('.tmp.npz')
            p.save(temp)
            temp.replace(final)
        memory = json.loads(saved.read_text(encoding='utf8'))
        rows = read(diary)
        visits = read(daily)
        assert (int(visits[-1]['day']),len(visits),life.totals(visits)['visits']) == (end,end-start,len(rows))
        previous.extend(rows)
        assert len(initial)+len(previous) == memory['count']
        start, source = end, final
        print('branch',branch,'day',end,'skills',len(memory['skills']),flush=True)
    routines = [r for r in previous if r['use'] in MODES]
    return dict(**person,visits=len(previous),skills=len(memory['skills']),
                searches=sum(r['use']=='search' for r in previous),
                uses=len(routines),hits=sum(int(r['hit']) for r in routines),
                after_reload=sum(int(r['tick'])>=DAYS[0]*life.DAY for r in routines))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        summaries = list(pool.map(partial(run,resume=args.resume),range(len(SOURCES))))
    life.save_rows(ROOT/'summary.csv',summaries)
    print(*summaries,sep='\n')
