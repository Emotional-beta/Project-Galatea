"""Read the three saved 534/540 branches and one matched non-return probe."""
import json

from motion import OUT, SITE, KEY, G, X, Z, np, action

MOVE = {0:'向左走', 1:'向右走', 2:'向上走', 3:'向下走', 10:'停留'}
LIVE = 'raw/live/stable-12908.npz'
PROBES = 'probes/stable-12908.npz'


def clock(tick):
    minute = (480+tick*10) % 1440
    return f'第 {tick//144+1} 天 {minute//60:02d}:{minute%60:02d}'


def local(pos):
    side = SITE[pos]
    assert side >= 0
    return [int(X[side,pos]), int(Z[side,pos])-1]


def scene(tick, pos, act, view, title, description, captions, source, projected=None):
    frames = []
    for t, caption in enumerate(captions):
        frame = dict(time=clock(tick+t), caption=caption, a=local(pos[0,t]), b=local(pos[1,t]))
        if t == 2 and projected is not None:
            frame['projectionA'] = local(projected)
            assert frame['projectionA'] != frame['b']
        for i, tag in enumerate('AB'):
            v = view[i,t]
            own = frame[tag.lower()]
            other = frame.get('projectionA', frame['b']) if i == 0 else frame['a']
            assert v[2] >= 0
            np.testing.assert_array_equal(v, [own[0], own[1]+1, 4, -own[0]-other[0],
                                              own[1]+other[1]+3])
            frame['see'+tag] = True
            frame['mark'+tag] = int(view[1-i,t,2])
            frame['awake'+tag] = bool(act[i,t] != 13)
            frame['act'+tag] = MOVE[act[i,t]]
            frame['sense'+tag] = '窗内有轮廓。'+MOVE[act[i,t]]+'。'
            if t < 2 and act[i,t] < 4:
                assert G.D[pos[i,t], act[i,t]] == pos[i,t+1]
        frames.append(frame)
    return dict(title=title, description='12908 批 · 稳定童年。'+description,
                nameA='甲 · 534', nameB='乙 · 540', source=source, tick=tick, frames=frames)


def branches():
    with np.load(OUT/'534-540.npz', allow_pickle=False) as archive:
        z = dict(archive)
    np.testing.assert_array_equal(z['ids'], [534,540])
    for key in ('before_position', 'unif'):
        np.testing.assert_array_equal(z['original_'+key], z['swap_'+key])
    np.testing.assert_array_equal(z['original_trace'][:,:2], z['swap_trace'][:,:2])
    np.testing.assert_array_equal(z['original_trace'][1], z['swap_trace'][1])
    np.testing.assert_array_equal(z['original_view'][:,:2], z['swap_view'][:,:2])
    examples = []
    for branch, expected, title, description, captions in (
        ('original', [[1,0,1],[10,3,3]], '原走法，甲向右起步',
         '原起点的完整分支。每帧先显示动作前位置，再列出这一刻的动作。', [
             '甲向右走一格，乙停留。', '乙看到甲的新位置，向下走。甲向左走。',
             '甲看见乙在下排，向右走。']),
        ('alternate', [[2,0,2],[10,2,3]], '改起步，乙改了方向',
         '只指定甲第一步向上，其余动作取自改起步后的完整分支。', [
             '甲改为向上走，乙仍停留。', '乙这次向上走，甲仍向左走。',
             '两人的位置都与原来不同。甲向上走。']),
        ('swap', [[1,0,2],[10,3,3]], '只换回传画面，甲改了方向',
         '保持原走法至第三刻。地图显示身体位置，甲的窗内显示替换后的投影。', [
             '保持原起步，甲向右走。', '乙向下走，甲向左走。前两刻与原来一致。',
             '乙身体在下排。只把甲眼前的轮廓换到上排，同一抽值下甲由向右改为向上。']),
    ):
        act = action(z[branch+'_trace'], z[branch+'_note'])
        np.testing.assert_array_equal(act, expected)
        examples.append(scene(int(z['tick']), z[branch+'_before_position'], act,
                              z[branch+'_view'], title, description, captions,
                              '534-540.npz · '+branch,
                              z['alternate_before_position'][1,2] if branch == 'swap' else None))
    return examples


def unchanged():
    with np.load(OUT/PROBES, allow_pickle=False) as probe:
        i, = np.flatnonzero((probe['time'] == 3677) & (probe['row'] == 11))
        x = {k: v[i] for k,v in probe.items()}
    assert x['changed'] and x['returned'] and not x['strict'] and not x['broad']
    assert (x['initial'],x['alternative'],x['b0'],x['b1'],x['a0'],x['a1']) == (2,3,2,1,3,3)
    rows = [x['row'], x['partner']]
    t = int(x['time'])
    with np.load(OUT/LIVE, allow_pickle=False) as z:
        np.testing.assert_array_equal(z['ids'][rows], [534,540])
        tick = int(z['begin'])+t
        pos, act, view = (z[k][rows,t:t+3] for k in ('pos','act','view'))
    np.testing.assert_array_equal(act, [[2,10,3],[10,2,10]])
    projected = G.D[pos[1,1], x['b1']]
    assert KEY[projected] == x['y1'] and KEY[pos[1,2]] == x['y0']
    # Only A's final sensory input is replaced. No alternate physical path
    # was stored for this probe, so both bodies follow the live recording.
    ox, oy = local(projected)
    ax, ay = local(pos[0,2])
    view[0,2,3:] = (-ax-ox, ay+oy+3)
    return scene(tick, pos, act, view, '回传画面变了，甲仍向下走',
                 '地图保留实时轨迹，第三刻只换甲的窗景。替代动作取自同起点的干预记录。', [
                     '甲原来向上走，干预另试向下走。乙停留。',
                     '乙原来向上走。若甲改起步，乙会向右走。',
                     '甲看见乙原位置和替代位置时都向下走。乙改变了动作，甲的动作没变。'],
                 PROBES+' · '+str(i)+' + '+LIVE, projected)


if __name__ == '__main__':
    scenes = branches()+[unchanged()]
    (OUT/'scenes.json').write_text(json.dumps(scenes, ensure_ascii=False, indent=2), encoding='utf8')
