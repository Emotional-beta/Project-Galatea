"""Feed only tick and site to the original workshop, with or without a reload."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

from remember_life import ROOT, DAYS, SOURCES, LearningWorkshop, life
from visits import read


def drive(shop, visits):
    for row in visits:
        shop(int(row['tick']),int(row['site']))
        produced = shop.audit[-1]
        assert {k:str(v) for k,v in produced.items()} == row, (shop.key,row['i'])


def check(branch):
    key = life.identity(branch)['key']
    folder = ROOT/str(branch)
    past = read(SOURCES[branch].with_suffix('.csv'))
    early, later = [read(folder/f'day{day}.csv') for day in DAYS]
    saved, final = [json.loads((folder/f'memory{day}.json').read_text(encoding='utf8')) for day in DAYS]
    continuous = LearningWorkshop(key,past)
    drive(continuous,early)
    assert json.loads(json.dumps(continuous.snapshot())) == saved
    resumed = LearningWorkshop(key,past,early,saved)
    drive(continuous,later)
    drive(resumed,later)
    assert json.loads(json.dumps(continuous.snapshot())) == final
    assert json.loads(json.dumps(resumed.snapshot())) == final
    assert resumed.last == continuous.last and resumed.book == continuous.book
    for state,counts in continuous.explorer.counts.items():
        assert (counts==resumed.explorer.counts[state]).all()
    return dict(branch=branch,visits=len(early)+len(later),post=len(later),
                reuse=sum(r['use'] in ('first','rule') for r in later))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=2)
    with ProcessPoolExecutor(max_workers=parser.parse_args().workers) as pool:
        cases = list(pool.map(check,range(len(SOURCES))))
    life.save_rows(ROOT/'reload.csv',cases)
    print('Visits matched uninterrupted and saved runs', {k:sum(r[k] for r in cases)
                                                           for k in ('visits','post','reuse')})
