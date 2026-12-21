"""Extract two five-slot observations of one lamp from saved C records."""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent/'results'
SOURCE = 'raw/stable-12908.npz'
MOVES = {0:'向左走', 1:'向右走', 2:'向上走', 3:'向下走', 10:'停留', 20:'拨动把手',
         17:'操作花具', 18:'操作花具'}


def clock(tick):
    minutes = (480+int(tick)*10) % 1440
    return f'第 {tick//144+1} 天 {minutes//60:02d}:{minutes%60:02d}'


def extract(z, t, far):
    a, = np.flatnonzero(z['ids'] == 326)
    b = z['mate'][a]
    assert z['ids'][b] == 321 and z['site'][a,t] == 0
    j, = np.flatnonzero((z['row'] == a) & (z['col'] == t))
    assert z['models'][1:3].tolist() == ['full', 'no_far']
    full, masked = z['predicted'][j, 1:3]
    assert z['cues'][a,t] == (2 if far else 4)
    assert z['outcome'][a,t] == z['beam'][a,0,t] == 1
    assert z['site'][a,t+1] == 0 and z['outcome'][a,t-1] == 0
    # Recount both posterior means strictly before the focal question.
    old = z['cues'][a,:t]
    y = z['outcome'][a,:t]
    for mask, prob in ((7, full), (5, masked)):
        use = ((z['site'][a,:t] == 0) & (y >= 0) &
               ((old & mask) == (z['cues'][a,t] & mask)))
        np.testing.assert_allclose(prob, (1+y[use].sum())/(2+use.sum()))
    trigger = '只有乙拨动了把手' if far else '只有风叶转动'
    contrast = f'甲预测下刻亮灯的概率为 {full:.1%}，遮去对侧把手线索时为 {masked:.1%}。'
    frames = []
    for k in range(t-2, t+3):
        frame = dict(time=clock(int(z['begin'])+k))
        for label, r, other in (('A', a, b), ('B', b, a)):
            own = z['view'][r,k]
            opposite = z['view'][other,k]
            assert own[2] == z['marks'][other] and z['site'][r,k] == 0
            # The viewer performs the reflection when rendering the far side.
            assert own[3] == -own[0]-opposite[0] and own[4] == own[1]+opposite[1]+1
            frame[label.lower()] = [int(own[0]), int(own[1])-1]
            frame['see'+label] = bool(own[2] >= 0)
            frame['awake'+label] = bool(z['act'][r,k] != 13)
            frame['mark'+label] = int(z['marks'][r])
            frame['act'+label] = MOVES[z['specific'][r,k]]
            bits = z['cues'][r,k]
            assert bool(bits & 2) == z['hit'][other,k]
            assert bool(bits & 1) == z['hit'][r,k]
            assert bool(bits & 4) == z['wind'][r,0,k]
            moved = [s for bit, s in ((1,'本侧把手'),(2,'对侧把手'),(4,'风叶')) if bits & bit]
            lamp = {0:'灯灭着', 1:'灯亮着', -1:'上刻没有连续读数'}[z['outcome'][r,k-1]]
            frame['sense'+label] = lamp+'。'+('、'.join(moved)+'动了。' if moved else '把手和风叶都没动。')
        frame['caption'] = {
            t: trigger+'。'+contrast,
            t+1: '十分钟后，甲仍在同一扇窗前，看见灯亮了。',
        }.get(k, frame['senseA'])
        frames.append(frame)
    return dict(title='对侧把手改变了亮灯预测' if far else '风叶转动，两种预测一致',
                description='12908 批 · stable 童年 · 西北窗。'+trigger+'。'+contrast,
                nameA='甲 · 326', nameB='乙 · 321', source=SOURCE, slot=t, frames=frames)


if __name__ == '__main__':
    with np.load(OUT/SOURCE, allow_pickle=False) as data:
        z = dict(data)
    scenes = [extract(z, 4027, True), extract(z, 2060, False)]
    (OUT/'scenes.json').write_text(json.dumps(scenes, ensure_ascii=False, indent=2), encoding='utf8')
