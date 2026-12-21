"""Show two eligible releases of the same shared disc. Read only D's archive."""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent/'results'
SOURCE = 'raw/shared/stable-12307.npz'


def clock(tick):
    minutes = (480+tick*10) % 1440
    return f'第 {tick//144+1} 天 {minutes//60:02d}:{minutes%60:02d}'


def extract(z, t, changed):
    a, = np.flatnonzero(z['ids'] == 495)
    b = z['mate'][a]
    assert z['ids'][b] == 489
    assert z['release_other'][a,t] and z['seen'][a,t] and z['near'][a,t]
    assert z['intent'][a,t] >= 0 and z['free'][a,t] and z['remaining'][a,t] == 0
    assert z['won'][b,t-3] and z['intent'][b,t-3] == 4
    np.testing.assert_array_equal(z['remaining'][a,t-3:t+1], [0,2,1,0])
    actual, hidden, device = (int(z[k][a,t]) for k in ('intent','hidden','device'))
    assert actual == device and (actual == 4) == changed and hidden == 5
    assert z['won'][a,t] == changed
    desk = int(z['table_side'][a])
    assert desk == -z['table_side'][b]
    result = ('甲看见轮廓时伸手，遮住轮廓时停留。换成同位置的装置，甲也伸手。'
              if changed else '无论看见轮廓、遮住轮廓，还是换成同位置的装置，甲都停留。')
    contrast = result + f'可见与遮挡时的伸手概率分别为 {z["p_turn"][a,t]:.1%} 和 {z["p_hidden"][a,t]:.1%}。'
    frames = []
    for k in range(t-3, t+2):
        picture, remaining = int(z['picture'][a,k]), int(z['remaining'][a,k])
        assert picture == z['picture'][b,k] and remaining == z['remaining'][b,k]
        if k > t-3:
            turned = z['won'][a,k-1] or z['won'][b,k-1]
            assert picture == (frames[-1]['picture']+int(turned)) % 8
        frame = dict(time=clock(int(z['begin'])+k), picture=picture, remaining=remaining)
        for label, r, other in (('A', a, b), ('B', b, a)):
            slot = int(z['slot'][r,k])
            assert slot >= 0 and z['seen'][r,k] and z['shape'][r,k] == z['marks'][other]
            assert z['cue'][r,k] == 5-z['slot'][other,k]
            world = slot if r == a else 5-slot
            frame[label.lower()] = [world%3-1, world//3]
            frame['see'+label] = bool(z['seen'][r,k])
            frame['mark'+label] = int(z['marks'][r])
            frame['awake'+label] = bool(z['act'][r,k] != 13)
            move = int(z['intent'][r,k])
            assert move >= 0
            if move < 4 and r == b:
                move ^= 1  # The displayed room is fixed in A's coordinates.
            frame['act'+label] = ('向左走','向右走','向上走','向下走','伸手转盘','停留')[move]
            frame['sense'+label] = '看见屋内的轮廓。'+('石盘仍在冷却。' if remaining else
                ('石盘就在手边，可以转动。' if z['near'][r,k] else '石盘可以转动，但还够不到。'))
        frame['caption'] = {
            t-3: '乙转动了卵石盘。下一刻图案前进一格。',
            t-2: '石盘进入冷却，两人都要等两刻才能再转。',
            t-1: '冷却还剩一刻。',
            t: '石盘恢复可用。'+contrast,
            t+1: '甲转动成功，石盘再次冷却。' if changed else '两人都没有转盘，图案停在原处。',
        }[k]
        frames.append(frame)
    return dict(type='room', desk=desk, title='遮挡后，甲没有伸手' if changed else '遮挡前后，甲都停留',
                description='12307 批 · stable 童年 · 乙转盘后的第三刻，用同一次抽样比较甲的动作。',
                nameA='甲 · 495', nameB='乙 · 489', source=SOURCE, slot=t, frames=frames)


if __name__ == '__main__':
    with np.load(OUT/SOURCE, allow_pickle=False) as data:
        z = dict(data)
    scenes = [extract(z, 1181, True), extract(z, 1189, False)]
    (OUT/'scenes.json').write_text(json.dumps(scenes, ensure_ascii=False, indent=2), encoding='utf8')
