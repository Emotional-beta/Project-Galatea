"""Extract doorway scenes from the archived F rotation without advancing either world."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

from workshop import D, mix, sample
from room import BASE, DAY
from f_attribution import exchange

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'window'))
from late_scenes import physical

OUT = ROOT/'results'


def events(seed, arm='stable'):
    with np.load(OUT/f'extended/events/texture/{arm}-{seed}.npz') as archive:
        return dict(archive)


def positions(e, seed, part, arm='stable'):
    source = f'extended/texture/{part}/physical/{arm}-{seed}.npz'
    with np.load(OUT/source) as archive:
        z = dict(archive)
    np.testing.assert_array_equal(e['ids'], z['ids'])
    assert int(z['begin']) % DAY == 0
    pos = z['pos']
    z.update(slot=np.where(pos >= BASE, (pos-BASE)%6, -1), act=z['action'],
             picture=z['pattern'], source=source, table_side=e['table_side'],
             marks=e['marks'], questions={})
    return z


def doorway(e, z, row, tick, person, partner, action):
    a = int(e['i'][row])
    assert e['tick'][row] == tick and e['ids'][a] == person
    t = tick - int(z['begin'])
    assert 2 <= t < z['pos'].shape[1]-3
    pair = [e['home'][a], e['guest'][a]]
    condition = int(e['condition'][row])
    b, other = pair[condition], pair[1-condition]
    assert e['ids'][b] == partner
    assert e['marks'][b] != e['marks'][other]
    assert not e['switched'][row] and e['stowed'][row] == z['stowed'][a,t]
    assert z['slot'][a,t] == 1 and z['seen'][a,t]
    assert z['slot'][b,t]%3-1 == e['table_side'][b]
    assert e['cue'][row] == 5-z['slot'][b,t]

    for j in range(t-2, t+3):
        assert z['stowed'][a,j] == z['stowed'][b,j]
        for q, opp in ((a,b), (b,a)):
            assert z['partner'][q,j//DAY] == opp
            visible = z['slot'][q,j] >= 0 and z['slot'][opp,j] >= 0 and z['act'][q,j] != 13
            assert z['seen'][q,j] == visible
            assert z['shape'][q,j] == (e['marks'][opp] if visible else -1)
            move, pos = z['intent'][q,j], z['pos'][q,j]
            if move >= 0:
                assert z['act'][q,j] == 22+move
                assert z['pos'][q,j+1] == (D[pos,move] if move < 4 else pos)

    assert action == e['action'][row] == z['intent'][a,t]
    assert e['next_inside'][row] == (z['slot'][a,t+1] >= 0) == (action != 2)
    return dict(z, mate=z['partner'][:,t//DAY]), a, t, other


def scene(e, z, row, tick, partner, replacement, alternative):
    view, a, t, other = doorway(e, z, row, tick, 811, partner, 1)
    assert e['ids'][other] == replacement and e['stowed'][row]
    condition = int(e['condition'][row])
    # Both distributions use the recorded pre-action state and one common draw.
    pos = z['pos'][a,t]
    legal = np.r_[D[pos] != pos, False]
    counts = e['raw_counts'][row, [condition, 1-condition]]
    prob = np.stack([e['p'][row], e['swapped'][row]])
    np.testing.assert_allclose(mix(e['base'][row], legal, counts), prob)
    actual, changed = sample(prob, np.repeat(e['u'][row], 2))
    assert actual == e['action'][row] == z['intent'][a,t] == 1 and changed == alternative
    assert e['next_inside'][row] and z['slot'][a,t+1] == 2

    result = '会出门' if changed == 2 else '仍会向右走'
    note = (f'轮换副本里，811 号看见 {partner} 号。受控干预只把这一刻看到的外观换成 {replacement} 号的，'
            f'沿用同一个随机数，811 号{result}。')
    return physical(view, a, t-2, t+2, f'看见 {partner} 号，811 号向右走',
                    {t:note, t+1:'按轮换副本的日常走法，811 号已经走到门右边。'},
                    '12908 批 · 稳定童年 · F 延长轮换副本。画面沿用两人的日常走法。受控干预只比较门口这一步。')


def attribution():
    with (OUT/'f-attribution-events-all.csv').open(encoding='utf-8-sig', newline='') as stream:
        record, = [r for r in csv.DictReader(stream) if
                   (r['seed'], r['arm'], r['identity'], r['subset']) == ('26606','stable','39','yesterday')
                   and r['tick'] == '133403']
    e = events(26606)
    rows = []
    for key, tick in zip(('home_tick','guest_tick','tick'), (131210,133212,133403)):
        assert int(record[key]) == tick
        row, = np.flatnonzero((e['tick'] == tick) & (e['ids'][e['i']] == 39))
        rows.append(row)
    old, recent, now = rows
    assert now == int(record['event']) and e['u'][now] == float(record['draw'])
    assert e['stowed'][now] and e['condition'][now] == 1
    p, q, actual, changed = exchange(e, np.array([[now, old, recent]]))
    assert actual[0] == int(record['actual']) == 2 and changed[0] == int(record['exchanged']) == 1
    stay, alt = 1-p[0,2], 1-q[0,2]
    np.testing.assert_allclose([stay, alt], [float(record['stay']), float(record['alt_stay'])], atol=1e-12, rtol=0)
    assert (f'{stay:.2%}', f'{alt:.2%}') == ('85.22%', '90.22%')

    second, third = positions(e,26606,2), positions(e,26606,3)
    start = int(third['begin'])
    assert (third['act'][e['i'][now],133212-start+1:133403-start] == 13).any()
    source = '26606 批 · 稳定童年 · F 延长轮换副本。'
    history = source + '这是第 927 天门口比较用到的两段过去之一。'
    cases = [
        (second,old,131210,38,1,'第 912 天，39 号向右走',history,
         '38 号在桌边。39 号从门口向右走，留在屋里。'),
        (third,recent,133212,37,2,'第 926 天，39 号出门',history,
         '37 号在桌边。39 号出门。若从过去两次动作之前就换纹理，她在这一刻已经会改为往里走。'),
        (third,now,133403,37,2,'第 927 天，39 号又看见 37 号',
         source + '画面沿用日常走法。这里只在今天改动作记忆。若在两次见面时就动手，昨天已经分岔了。',
         f'盘已收好。眼前的 37 号保持原样，只对调两次旧动作的归属，39 号留在屋里的概率从 {stay:.2%} 升至 {alt:.2%}。沿用同一次抽签，她会向右走。')]
    scenes = []
    for z, row, tick, partner, action, title, description, note in cases:
        view, a, t, _ = doorway(e,z,row,tick,39,partner,action)
        scenes.append(physical(view,a,t-2,t+2,title,{t:note},description))
    return scenes


def more_history():
    # These are observed trajectories. The caption identifies a separate intervention.
    with (OUT/'f-history-events-all.csv').open(encoding='utf-8-sig',newline='') as stream:
        history = {(int(r['seed']),r['arm'],int(r['identity']),int(r['tick'])):r
                   for r in csv.DictReader(stream) if r['subset']=='last'}
    for key,tick,action in [((26606,'stable',39,133403),133212,3),
                            ((12908,'stable',811,133500),133500,2),
                            ((26918,'replay',30,120170),120170,1)]:
        r = history[key]
        assert int(r['stop_tick'])==tick and int(r['stop_alternative'])==action
    scenes = []
    e = events(12908)
    for part,k,tick,partner,action,title,note in [
        (1,755,122390,807,2,'811 号的过去 · 一次出门',
         '807 号在桌边睡着了。811 号看见这幅轮廓，从门口出去了。'),
        (3,1825,132368,809,1,'811 号的过去 · 一次右转',
         '同样的位置，桌边是 809 号。811 号这一次往右走。')]:
        z = positions(e,12908,part)
        view,a,t,_ = doorway(e,z,k,tick,811,partner,action)
        if partner==807:
            assert z['act'][view['mate'][a],t]==13
        scenes.append(physical(view,a,t-2,t+2,title,{t:note},
                    '12908 批 · 稳定童年 · 轮换副本。取两位桌伴各自在这种位置上一次被她看见且她能自由选择的时刻。'))
    z = positions(e,12908,3)
    today = scene(e,z,1940,133500,809,807,2)
    today['title'] = '第 928 天 · 改变过去后，第一次改选'
    today['description'] = '12908 批 · 稳定童年 · 轮换副本。画面显示当日走法。另在前两段的关键时刻互换她看见的纹理，让所有人重新选择。'
    today['frames'][2]['caption'] = '盘已收好。811 号看见 809 号后向右走。换过那两幅旧画面，所有人此前的动作相同，直到此刻她才改为出门。'
    scenes.extend([today,scene(e,z,2298,136800,807,809,1)])
    e = events(26918,'replay')
    z = positions(e,26918,1,'replay')
    view,a,t,_ = doorway(e,z,214,120170,30,29,2)
    assert e['table_side'][a]==-1 and z['stowed'][a,t]
    scenes.append(physical(view,a,t-2,t+2,'30 号的反例 · 留屋也可以是走侧廊',
                 {t:'30 号原来出了门。只换两次旧画面再走到这里，她会往右。桌子在左边，她选择了侧廊。'},
                 '26918 批 · replay 童年 · 轮换副本。图中保留原来的动作。旧画面分别发生在第 802 和 833 天。'))
    return scenes


def main():
    scenes = more_history()+attribution()
    data = json.dumps(scenes, ensure_ascii=False, indent=2, allow_nan=False)
    (OUT/'long-scenes.json').write_text(data+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
