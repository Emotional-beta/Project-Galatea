"""A reader can choose an orientation from the same evidence as a learner."""
from collections import Counter
import json
from visits import HERE, OUT, event, read, stream
from shortcut_fixed import BASE, balance, fit, shortcut, by_key


def scores(book, pair):
    by_mark = sorted(set(e.sight[2:4] for e in book))
    assert pair not in by_mark
    totals = Counter((e.sight[2:4],e.move.turn) for e in book)
    lights = Counter((e.sight[2:4],e.move.turn) for e in book if e.feel.light)
    def count(p, t):
        return [lights[p,t],totals[p,t]]
    rows = [dict(pair=''.join(map(str,p)),a=count(p,0),b=count(p,1)) for p in by_mark]
    model = fit(book)
    predictions = [[float(model.dist((*pair,texture,t))[1]) for t in (0,1)] for texture in (0,1)]
    directions = {-1 if abs(a-b) <= 1e-12 else int(b>a) for a,b in predictions}
    chosen, = directions
    alternative = shortcut(book,'direction',{})
    data = dict(n=len(book), rows=rows, chosen=chosen,
                shortcut=-1 if alternative=='tie' else alternative,
                lamps=[(a+b)/2 for a,b in zip(*predictions)])
    return data, predictions


def extract():
    pieces = by_key('cards.csv')
    training = by_key('training.csv')
    short = {(int(r['key']),int(r['card'])):r for r in read(BASE/'cards.csv')}
    people = []
    for key, rows in sorted(pieces.items()):
        pair, = {(int(r['first']),int(r['second'])) for r in rows}
        book = list(map(event, training[key]))
        subset = balance(book,pair,stream(119,key))
        reduced = [e for e in book if e.sight.first != pair[0]]
        full, p1 = scores(book,pair)
        balanced, p2 = scores(subset,pair)
        missing, p3 = scores(reduced,pair)
        assert len(full['rows']) == len(balanced['rows']) == 3 and len(missing['rows']) == 2
        cards = []
        for j, row in enumerate(rows):
            assert int(row['card']) == j
            ref = short[key,j]
            v = {a:int(b) for a,b in row.items() if a in
                 'size line row row2 power power2 lamp0 lamp1 hand0 hand1 texture turn'.split()}
            for code,summary,p in [('raw',full,p1),('balanced',balanced,p2),('missing',missing,p3)]:
                for t in (0,1):
                    actual = float(row[f'group_p{t}'] if code=='raw' else ref[f'{code}_group_p{t}'])
                    assert abs(actual-p[v['texture']][t]) < 1e-12
                for mode,field in [('group','chosen'), ('shortcut','shortcut')]:
                    if code == 'missing' and mode == 'shortcut':
                        continue
                    chosen = summary[field] if summary[field] != -1 else v['turn']
                    assert chosen == int(ref[f'{code}_{mode}_turn'])
                    assert v[f'lamp{chosen}'] == int(ref[f'{code}_{mode}_success'])
            cards.append(dict(n=v['size'],cut=v['line'],texture=v['texture'],turn=v['turn'],
                              row=v['row']+1,q=v['power'],row2=v['row2']+1,q2=v['power2'],
                              lit=[v['lamp0'],v['lamp1']],hand=[v['hand0'],v['hand1']]))
        assert len(cards)==16
        people.append(dict(key=key,pair=''.join(map(str,pair)),full=full,balanced=balanced,
                           missing=missing,cards=cards))
    assert len(people)==64
    return people


if __name__=='__main__':
    data = json.dumps(extract(), separators=(',',':'))
    page = (HERE/'fourth.template.html').read_text(encoding='utf8')
    assert page.count('__DATA__') == 1
    dest = OUT/'第四种搭配.html'
    dest.write_text(page.replace('__DATA__',data),encoding='utf8')
    print(dest.name,dest.stat().st_size)
