"""Pack recorded scenes, representative counterfactuals and results into one offline page."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUTPUT = HERE/'results'/'伊甸园-003复盘.html'
F = BASE/'afterwork'/'results'


def load_assay(folder):
    with np.load(BASE/folder/'results'/'assay'/'stable-12908.npz') as z:
        return dict(z)


def person(z, who):
    i, = np.flatnonzero(z['ids'] == who)
    return i


def one(filename, **filters):
    with (F/filename).open(encoding='utf-8-sig', newline='') as f:
        row, = [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]
    return row


def series(name, values):
    a = np.array(values, dtype=float)
    assert a.ndim == 1 and np.all((0 <= a) & (a <= 1))
    return dict(label=name, values=a.tolist())


def pair(label, note, ticks, p, caption):
    assert np.shape(p) == (2, 2)
    return dict(label=label, note=note, ticks=ticks, caption=caption,
                series=[series('原来的经历', p[0]), series('互换过去的归属', p[1])])


def expectation():
    z = load_assay('recognize')
    i, collision = person(z,534), person(z,88)
    assert z['test'][i]//144 == 476
    assert list(z['partners'][i]) == [540,528] and list(z['partners'][collision]) == [100,99]
    assert list(z['textures'][collision]) == [12,12]
    choices = [pair(label, note, ['540 号','528 号'], z['prob'][i,:,:,col], caption)
        for label, note, col, caption in [
        ('记录与网络各半','第 477 天醒来后，534 号在新地点预判这一次谁会及时伸手。',8,
          '重逢时看到的两幅纹理保持不变。只改变两个人早先分别做过什么，预期就跟着交换。'),
        ('只读个人记录','按同一种纹理取回以往的见闻。对及时和延后各加一次平滑。',4,
          '九次及时和三次及时，分别得到 10/14 与 4/14。'),
        ('只用小网络','小网络逐次更新。两人共用场景和偏置，各有一项纹理输入。',6,
          '两种经历在参数里也留下了方向相反的差别。'),
        ('只看上一次','两人最后一次都迟了一刻。只用眼前这幅纹理上一次的结果。',1,
          '末次记录给双方相同的答案。')]]
    choices.append(pair('外观恰好相同','换看 88 号的副本。两位搭档都是第 12 种纹理。',
                        ['100 号','99 号'], z['prob'][collision,:,:,8],
                        '她看到的线索一样，两份历史和两种重逢给出完全相同的概率。'))
    return dict(title='若把过去做过的事对调', intro='受控副本 · 12908 批稳定童年。每位搭档出现十二回，最近两回的顺序和结果完全相同。柱长表示动作发生前的伸手预期。', choices=choices)


def decisions(seed, arm, who, tick, label, note, caption):
    if str(F.parent) not in sys.path:
        sys.path.insert(0, str(F.parent))
    from f_attribution import exchange
    event = one('f-attribution-events-all.csv', seed=seed, arm=arm, identity=who,
                subset='last', tick=tick)
    with np.load(F/'extended'/'events'/'texture'/f'{arm}-{seed}.npz') as f:
        w = dict(f)
    i = person(w,who)
    def find(key):
        j, = np.flatnonzero((w['i']==i) & (w['tick']==int(event[key])))
        return j
    triple = np.array([[find(k) for k in ('tick','home_tick','guest_tick')]])
    p, q, a, b = exchange(w,triple)
    assert a[0] == int(event['actual']) and b[0] == int(event['exchanged'])
    assert np.isclose(1-p[0,2],float(event['stay'])) and np.isclose(1-q[0,2],float(event['alt_stay']))
    assert w['table_side'][i] == (-1 if seed==26918 else 1)
    return dict(label=label,note=note,caption=caption,draw=float(event['draw']),
                ticks=['向左','向右','出门','向里','转盘','停下'],
                series=[series('原来的经历',p[0]), series('只对调两次归属',q[0])])


def after_work():
    z = load_assay('afterwork')
    i = person(z,534)
    assert not z['desk_left'][i] and z['body_free_tick'][i] == 544*144
    assert z['partners'][i].tolist() == [540,528]
    assert z['memory'][i,0].tolist() == [[0,10],[9,1]]
    with np.load(F/'time/stable-12908.npz') as w:
        a = person(w,534)
        assert w['tick'][a] == z['body_free_tick'][i] and w['original'][a] == 2
        np.testing.assert_array_equal(w['choice'][a], z['stay_picked'][i])
    choices = [
        decisions(12908,'stable',811,133500,'811 号的两次旧选择',
                  '第 928 天 10:00，眼前一直是 809 号。把第 850 天出门和第 920 天右转时看见的纹理对调。',
                  '811 号原来走向了右边的桌子。对调两幅旧画面，让所有人重走，直到此刻她才改为出门。'),
        decisions(26918,'replay',30,120170,'30 号的侧廊',
                  '第 835 天 20:20，眼前是 29 号。调换第 802、833 天两个时刻的外观，其他人此前的行动仍然相同。',
                  '原来 30 号出了门，互换后向右走。桌子在左边。她留在屋里，走的却是远离桌子的侧廊。'),
        decisions(26606,'stable',39,133403,'39 号的昨天',
                  '第 927 天 17:50，眼前一直是 37 号。只在今天的动作记忆里互换第 912 天的右转和第 926 天的出门分别跟谁在一起。',
                  '只改今天的记录，39 号会从出门改为向右。若在两次见面前就换画面，昨天的动作已经改变，今天不再有相同的起点。'),
        decisions(12307,'change',22,135980,'22 号的反例',
                  '第 945 天 15:20，12307 批变化童年的 22 号看见 24 号。互换先前一次右转和一次停下的归属。',
                  '原抽签从向右变成了出门。红色区间只是向左平移，出门的概率完全没变。仅凭一次改选，容易把差别说大。')]
    choices += [pair(label,note,['540 号','528 号'],z[key][i],caption)
        for label,key,note,caption in [
        ('534 号的右侧桌','stay_p','第 545 天 08:00，受控岔路。曾见到 540 号时，534 号十次全往右。见到 528 号时，九次往左。',
         '桌在右边。看见 540 号，她这次花了十分钟留在桌旁。互换练习的归属，她会立刻离开，照常向上走。'),
        ('把桌搬到左边','mirror_p','保持同样的两段相处和今天的抽签，把桌子从右边搬到左边。',
         '差异随桌子换边完全反向。她延续的是自己原来常走的方向。'),
        ('去掉方向习惯','no_habit_p','同样的自由时刻，盘已收好，拿掉按纹理记录的动作次数。',
         '两路各一半。曾经的伸手预期还在，已不能给任一路线节约时间。'),
        ('还需要搭档','direct_p','回到还没有练习走路时，预测及时伸手能否帮助更早到达下一餐。柱长是选双把手路的概率。',
         '及时只需一步，错过共三步，独行要两步。这里两条路必选一条。'),
        ('只剩两条等长路','direct_done_p','还没有练习走路，工作完成，两条路都需要两步。',
         '接手再及时也省不了时间，两种纹理的影响相同。')]]
    return dict(title='固定今天，换掉过去',intro='前四个比较来自各自自由行动的轮换副本。余下的岔路比较来自安排了及时与延后经历的受控副本。',choices=choices)


def unmet():
    z = load_assay('unmet')
    def row(who,phase):
        j, = np.flatnonzero((z['r']==person(z,who)) & (z['kind']==0) &
                            (z['phase']==phase) & (z['h']==0))
        return j
    i, j = row(534,1), row(470,2)
    assert z['mark'][i] == 4 and z['other'][i] == 13
    assert z['choice4'][j,:3].tolist() == [1.,0.,1.]
    ticks = ['落空前','刚落空']+[f'及时 {k} 次后' for k in range(1,9)]
    def view(label,note,idx,items,caption):
        return dict(label=label,note=note,ticks=ticks,
                    series=[series(name,z[key][idx]) for name,key in items],caption=caption)
    risks = [('错过共三步','k3'),('错过共四步','k4'),('错过共五步','k5')]
    return dict(title='这一次没等到，下一次还走这条路吗',intro='受控副本 · 12908 批稳定童年。先经历过一段集中落空。所有读数固定在同一餐值与同样的旧习惯上。拖动下方滑块，逐次看一次意外及其后的八次及时接手。',choices=[
        view('534 号的预测','这回只有 540 号没有按时伸手。每一步也问一句，如果来的是 528 号，她会怎么猜？',
             i,[('540 号会伸手','pred'),('528 号会伸手','second')],
             '她对 528 号的预期也降低了。两幅纹理的网络会共用一部分参数。'),
        view('534 号的选择','三条曲线给出她选择双把手路线的概率。独自走固定两步，搭档及时只要一步。',i,risks,
             '错过只要三步时，她几乎总走双把手路线。把绕路代价提高，预测的变化才明显传到选择。'),
        view('470 号真的改了路','另一位观察者，同一份个人抽签。曲线为各种绕路代价下的双把手路线选择概率。',j,risks,
             '错过共四步时，470 号从走双把手改为独行。下一次及时接手后，她又选回双把手。')])


def chapter(code, folder, title, lead, stats, findings, headers, rows, comparison=None):
    path = BASE/folder/'results'
    def load(k):
        return json.loads((path/k).read_text(encoding='utf-8'))
    scenes = load('scenes.json')
    if code == 'F':
        scenes = load('long-scenes.json') + scenes
    assert all(len(r) == len(headers) for r in rows)
    assert all(s['frames'] for s in scenes)
    source = '../README.md' if folder=='window' else f'../../{folder}/README.md'
    assert (OUTPUT.parent/source).is_file()
    return dict(id='003-'+code,title=title,lead=lead,stats=[dict(value=a,label=b) for a,b in stats],
                findings=findings,source=source,table=dict(headers=headers,rows=rows),
                scenes=scenes,comparison=comparison)


def pack():
    x = one('f-attribution-summary-all.csv', group='all', subset='last',
            weight='question', metric='stay_changed')
    draws = one('f-draw-summary.csv', group='all', subset='last')
    assert int(draws['stay_action']) == float(x['total']) and int(draws['n']) == int(x['n'])
    history = one('f-history-summary-all.csv',group='all',subset='last',
                  weight='question',metric='both')
    assert history['n']==x['n'] and int(draws['both'])==30
    count = int(float(history['total']))
    chapters = [
        chapter('A','window','窗的另一边',
          '第 367 天，两座旧院各开一扇固定的窗。两个人先看见这一刻的景象，各自选好动作，一起走过十分钟。',
          [('211 / 848','跨日重逢的出生配对'),('14 天','第 367 至 380 天'),('41 段','1013 和 1016 号的相遇'),('0 次','遮窗后行动改变')],
          ['第一个片段中两人轮流走、轮流停。这时窗景只进入个人记录，遮住窗仍会走出这段路。',
           '按每种童年分别统计，共 2,544 条配对历史。重逢的 633 条，窗都正对两人的高补给果园。第二段是三种童年都只遇见一回的那一对。'],
          ['原窗位置','配对历史','至少两日有效','互见时刻'],
          [['双端都靠高补给树','633','633','202,635'],['仅一端靠近','1,278','0','12'],['双端都远','633','0','0']]),
        chapter('B','response','我动了以后',
          '第 381 至 408 天。多开一扇窗后，窗里看见的位置能唤起本人以往常走的方向。选择前三个场景，分别看原路、改起步和只换最后一眼。',
          [('361 次','两次影响都改变了选择'),('186,346','合格的日常起点'),('11,412','对方换了下一步'),('5,098','两种回应都能传回来')],
          ['固定 534 号原来的第一步和第二步，只换第三刻窗里 540 号的位置，534 号由向右改为向上。用甲的视角可见换入的投影。第四段里回传未能改变动作。',
           '这些数字来自同一起点的干预。只会跟一步的装置更容易形成回传。小网络从实时经历中利用本人上一步预测对方的收益，也没有超过等量录像。'],
          ['同一批起点','严格回传次数','占比'],
          [['双向实时','361','0.194%'],['切断任一方向','0','0'],['固定的旧轨迹','0','0'],['机械跟随装置','7,646','4.10%']]),
        chapter('C','relay','谁拨动了它',
          '第 409 至 436 天。自己和对面各有一只把手，风也能拨动风叶。三条线有一条断着。下个十分钟，灯会亮吗？',
          [('0.009955','看对面把手减少的误差'),('2,296,432','留下观察结果的题'),('38,846','对面把手动过的题'),('0 次','同样输入换装置的差别')],
          ['第一段里只有对面动手。第二段风叶也在动。多条线路都能亮灯时，拿走其中一条可能什么也不改变。',
           '计数能学到见过的组合。手、风和灯的变化相同，换成自动机构也会得到完全相同的预测。'],
          ['测试期间的预测依据','Brier 误差，越低越好'],
          [['同样组合的上次结果','0.000281'],['三种线索的组合计数','0.000918'],['其中遮去对面把手','0.010873'],['加性小网络','0.036279']]),
        chapter('D','table','长桌上只剩一件',
          '第 437 至 464 天。两人从各自的院子走进同一间小屋。转动卵石盘后，它会连续两个十分钟不能动。',
          [('1,813 / 2,544','至少两天互见且都能选择'),('57,559','转盘次数'),('1,351','盘刚空时的合格机会'),('120 次','遮住对方后伸手与否改变')],
          ['第 445 天 12:50，495 号看见 489 号才伸手。当天下午，仍是这两人，看到与遮住时她都没动手。两次相同位置换成装置，动作也一样。',
           '盘被占用时有 33,664 次空闲停手。临时解除占用，2,395 次会立即伸手。'],
          ['刚空出的盘','时刻数'],[['看见才伸手','72'],['遮住才伸手','48'],['伸手与否一致','1,231']]),
        chapter('E','recognize','隔天又见到你',
          '第 465 至 520 天。先看 534 号怎样猜 540 号的下一步。下方另有一组受控的隔夜重逢，可以交换两人分别有过的经历。',
          [('4,646 / 5,088','轮换 336 天后可比较的历史'),('91,550','等量测试题'),('26.10 个百分点','安排早晚差异后的预期差'),('0 次','旧位置规则因此改选')],
          ['在自由生活的轮换副本里，56 天能比较的只有 262 条历史。延长到第 800 天，机会大幅增加。正确外观对预测的帮助仍未超过取两人平均。',
           '同一张脸可能对应不同的人。可以学到纹理关联，能否识别换装后的同一人仍是开放的问题。'],
          ['第 465 至 800 天轮换副本','Brier 误差，越低越好'],
          [['网络使用眼前纹理','0.188910'],['同一网络换另一人的纹理','0.189118'],['两种预测平均','0.188684'],['本人对所有来者合并计数','0.175448']],expectation()),
        chapter('F','afterwork','事情做完以后',
          '在第 521 至 576 天的主线和另行延长的轮换生活中，盘子每转完一圈便收起。本人可以立即出门、转身走进屋里或原地停下。',
          [(f'{count:,} / {int(x["n"]):,}','互换旧画面，直到今天才同时改变留屋概率和去留'),('1,451 / 5,088','受控岔路改选这十分钟'),('1,009','挤掉原先会做的动作'),('−28.57 个百分点','桌子换边后的差异')],
          ['前八段来自第 801 至 968 天的轮换副本。只换今天的两票旧动作，74 次去留翻转中有 30 次概率也变了。若在两次见面时先换画面，有 11 次更早就改走了。最后两段是主线的 705 号。',
           '岔路的经历由实验安排。把桌子搬到另一边，偏向也翻转。熟悉外观唤起了旧方向。'],
          ['主线的收盘机会','时刻数','熟悉外观减新外观的留屋概率'],
          [['所有机会','3,178','+0.532 个百分点'],['每次入室的第一次','1,744','+0.182 个百分点'],['只取先前入室的动作记忆','3,170','−0.089 个百分点']],after_work()),
        chapter('G','unmet','这次没有等到',
          '第 577 至 632 天。299 号在四十分钟内先猜中了 300 号会伸手，接下来更有把握，却接连猜错。',
          [('429 / 543','预期超过一半却没伸手'),('43,162','所有可见问题'),('8,402','亲眼看见伸手'),('218','伸手却没转成')],
          ['高预期时的平均估计是 54.7%，实际有 21.0% 伸手。429 次落空后，在同样线索下预期平均减 5.31 个百分点。',
           '只看门没开，猜不出手有没有伸过去。看见伸手却受阻，对伸手的预期会升高。看不清手势时保留原值。'],
          ['受控岔路错过时的总路程','此前集中落空后的选择降幅','此前分散落空后的选择降幅'],
          [['三步','0.196 个百分点','0.196 个百分点'],['四步','9.87 个百分点','9.93 个百分点'],['五步','15.15 个百分点','15.23 个百分点']],unmet())]
    return dict(title='两个人的生活',subtitle='伊甸园 003　·　每一帧是十分钟。切换视角看她当时能知道什么。在 E 和 F 交换过去，在 G 追踪预期落空后的选择。',chapters=chapters)


def main():
    data = pack()
    content = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    template = (HERE/'view.template.html').read_text(encoding='utf-8')
    assert template.count('__DATA__') == 1
    page = template.replace('__DATA__', content.replace('<', r'\u003c'))
    OUTPUT.write_text(page, encoding='utf-8')
    print(OUTPUT.name, len(data['chapters']), sum(len(c['scenes']) for c in data['chapters']),
          'scenes', OUTPUT.stat().st_size, 'bytes')


if __name__ == '__main__':
    main()
