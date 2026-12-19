"""Summarise main lives by path. Swap weeks only test repeated unique leaders."""
import csv
from counts import NAMES
from meadow import CFG, GROUPS, OUT, SEEDS, np, write_csv


def read_weeks():
    phases = [('early',1), ('early',2), ('keep',3), ('keep',4), ('swap',3), ('swap',4)]
    paths = {}
    with (OUT/'weeks.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            path = (int(row['seed']), int(row['id']), row['arm'])
            slot = phases.index((row['phase'], int(row['week'])))
            weeks = paths.setdefault(path, [None]*6)
            assert weeks[slot] is None
            weeks[slot] = row
    assert all(all(weeks) for weeks in paths.values())
    return paths


def summarize(group, paths):
    def field(name, dtype=int):
        return np.array([[row[name] for row in weeks] for weeks in paths], dtype=dtype)

    counts = np.stack([field(k) for k in NAMES], axis=-1)
    hands = field('hands')
    np.testing.assert_array_equal(counts.sum(2), hands)
    winners = counts == counts.max(2,keepdims=True)
    unique = winners & (winners.sum(2,keepdims=True)==1)
    repeated = unique[:,:4].all(1).any(1)
    persistent = unique.all(1).any(1)
    before, after = hands[:,:2].sum(1), hands[:,2:4].sum(1)
    corr = np.corrcoef(before,after)[0,1] if before.std() and after.std() else ''
    columns = [*NAMES, *('offer_'+k for k in NAMES), 'pairs', 'far_touch', 'far_near',
               'beyond45', 'beyond53', 'meals', 'sleep', 'food', 'alive']
    main = {k: field(k)[:,:4] for k in columns}
    main.update({k: field(k,float)[:,:4] for k in ('cells','entropy','radius','floor')})

    def stats(s):
        d = {k:v[:,s] for k,v in main.items()}
        n, weeks = d['alive'].shape
        days = 7*weeks
        touches = hands[:,s].sum(1)
        return dict(group=group, paths=n, alive=d['alive'].all(1).sum(),
                    all_four=(counts[:,s].sum(1)>0).all(1).sum(),
                    hands=touches.sum(), hands_mean=touches.mean(),
                    hands_minutes_day=touches.mean()*10/days,
                    **{k:d[k].sum() for k in columns[:11]},
                    **{k+'_paths':(d[k]>0).any(1).sum()
                       for k in ('far_touch','far_near','beyond45','beyond53')},
                    meals_day=d['meals'].mean()/7, food_minutes_day=d['food'].mean()/7,
                    sleep_minutes_day=d['sleep'].mean()/7, energy_min=d['floor'].min(),
                    cells_week=d['cells'].mean(), entropy_bits_week=d['entropy'].mean(),
                    radius_week=d['radius'].mean())

    summary = dict(**stats(slice(4)), hands_correlation=corr,
                   unique_leader_4_weeks=repeated.sum(), also_both_swap_weeks=persistent.sum())
    assert summary['hands']==sum(summary[k] for k in NAMES)
    return summary, [dict(week=i+1, **stats(slice(i,i+1))) for i in range(4)]


if __name__=='__main__':
    paths = read_weeks()
    groups = {'all':[s for s in SEEDS if s!=CFG['example']], **GROUPS}
    summary, weekly = [], []
    for group, seeds in groups.items():
        total, rows = summarize(group, [v for k,v in paths.items() if k[0] in seeds])
        summary.append(total)
        weekly.extend(rows)
    write_csv(OUT/'overview.csv', summary)
    write_csv(OUT/'weekly.csv', weekly)
