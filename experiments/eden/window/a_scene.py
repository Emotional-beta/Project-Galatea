"""003-A natural encounters, sampled at the start of each recorded slot."""
import json

from common import OUT, np
from frames import X, Z, action

ACT = {0:'向左走', 1:'向右走', 2:'向上走', 3:'向下走', 10:'停留',
       11:'进食', 12:'进食', 13:'睡眠', 14:'去找食物', 15:'去找食物',
       16:'操作花具', 17:'操作花具', 18:'操作花具', 19:'操作花具'}


def clock(tick):
    minute = (8*60+tick*10) % 1440
    return f'第 {tick//144+1} 天 {minute//60:02d}:{minute%60:02d}'


def scene(seed, ids, start, captions, title, description):
    source = f'raw/stable-{seed}.npz'
    with np.load(OUT/source, allow_pickle=False) as z:
        rows = [int(np.flatnonzero(z['ids'] == i).item()) for i in ids]
        np.testing.assert_array_equal(z['mate'][rows], rows[::-1])
        np.testing.assert_array_equal(z['side'][rows], [1,1])
        pos = z['before_position'][rows]
        acts = action(z['trace'][rows], z['note'][rows])
        view, free = z['view'][rows], z['free'][rows]
        marks = z['marks'][rows]
        begin = int(z['begin'])
    mutual = (view[...,2] >= 0).all(0)
    if seed == 26606:
        np.testing.assert_array_equal(np.flatnonzero(mutual), np.arange(1088,1092))
        assert (mutual & free.all(0)).sum() == 2
    else:
        assert mutual.reshape(14,144).any(1).all()
        assert (mutual & free.all(0))[80:83].all()
        np.testing.assert_array_equal(acts[:,80:83], [[1,10,10],[10,1,0]])
    np.testing.assert_array_equal(mutual[start:start+len(captions)],
                                  [False]+[True]*(len(captions)-2)+[False])
    frames = []
    for t, caption in enumerate(captions, start):
        frame = dict(time=clock(begin+t), caption=caption)
        for i, tag in enumerate('AB'):
            here, other = pos[i,t], pos[1-i,t]
            v = view[i,t]
            seen = v[2] >= 0
            if seen:
                np.testing.assert_array_equal(v, [X[1,here], Z[1,here], marks[1-i],
                    -X[1,here]-X[1,other], Z[1,here]+Z[1,other]+1])
            frame[tag.lower()] = [int(X[1,here]), int(Z[1,here])-1]
            frame['act'+tag] = ACT[acts[i,t]]
            frame['awake'+tag] = bool(acts[i,t] != 13)
            frame['mark'+tag] = int(marks[i])
            frame['see'+tag] = bool(seen)
            frame['sense'+tag] = ('窗内有轮廓。' if seen else '没看见轮廓。') + frame['act'+tag]+'。'
        frames.append(frame)
    return dict(title=title, description=f'{seed} 批 · 稳定童年 · 东南窗。'+description,
                source=source, slot=start, nameA=f'甲 · {ids[0]}', nameB=f'乙 · {ids[1]}', frames=frames)


if __name__ == '__main__':
    examples = [
        scene(12908, (1013,1016), 78, [
            '乙还在赶往果树，甲向上走。', '两人开始互见。甲向左走，乙进食。',
            '甲向右走一格，乙停留。', '甲停下，乙向右走一格。', '乙往回走，甲仍停留。',
            '第五刻互见。甲向下走，乙停留。', '乙睡着了。甲还能看到窗内的轮廓。'],
            '两人交替停走', '十四天里每天互见。这段动作来自各自原有的生活选择。'),
        scene(26606, (4,5), 1087, [
            '甲还在去果树的路上，乙已经进食。', '两人开始互见。甲进食，乙向上走。',
            '甲向右走，乙操作花具。', '两人都在操作花具。', '甲开始赶往另一棵树，乙停留。',
            '甲已经走出窗边，乙睡着了。'],
            '十四天里只遇见这一回', '互见持续四刻，第二、三刻两人都能自由选择。'),
    ]
    (OUT/'scenes.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding='utf8')
