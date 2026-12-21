# 004-F　复现与第 1014 天入口

[研究结果](REACH-RESULTS.md) · [逐刻对照](results/reach/004-F.html) · [事先方案与原论文](REACH.md) · [第 917 天末入口](VISITS-REPRODUCE.md)

## 从第 1013 天末继续

下一世界刻为 **145872**。接续 [period-4/natural](results/reach/period-4/natural) 下的长辈 42 批共 5,091 条历史和孩子 linked、short、split 各 9 批，每支 1,152 条历史。主线为 linked。目录里的 loose、neutral 是诊断副本，文件名里的 stable、change、replay 区分童年。末段关窗四天后，桌盘已收起。未消化的食物、工具篮、未完的操作和记忆按个人末档保留。

在 experiments/eden/hands 中只读载入一对长辈和孩子，同时取出他们的原搭档、走路习惯、桌盘记录和分开保存的同伴观察。

~~~python
from reach_base import (OUT, END, BLOCKS, roster, read, token, folder, seniors,
                        digest, readnp, check_snapshot, np, NATURAL)
from reach_house import read_world, verify_files
from reach_life import check_kid
from neighbor_life import COMMON, Days, restore, LagTape
from neighbor_eye import unpack, grid

for key in ("design","implementation","observations","scores","end","supplement"):
    check_snapshot(OUT/(key+".sha256"))
job,ident,c = (46502,"replay"),87,"linked"
assert c in NATURAL
b = BLOCKS-1
match, = [r for r in roster() if (r["seed"],r["arm"],r["id"])==(*job,ident)]
person = match["elder_seed"],match["elder_arm"]
adult_name = token(*person)
er, = [r for r in read(OUT/"elders.csv") if r["file"]==adult_name]
verify_files(er)
elder = read_world(*person,seniors(b))
i, = np.flatnonzero(elder[0].ids==match["elder_id"])
assert elder[2]["mate"][i]>=0
counter = readnp(seniors(b)/"counter"/adult_name)
assert np.array_equal(counter["ids"],elder[0].ids)
assert counter["body_hash"]==er["body"] and counter["tick"]==END
wheel = counter["wheel"].copy()
assert wheel[i].shape==(6,7,4,2) and wheel[i].nbytes==1344
name = token(*job)
root = folder(c,b)
r, = [r for r in read(OUT/"archives.csv") if r["file"]==name and r["condition"]==c]
check_kid(r)
p = Days.load(root/"body"/name)
t,s,w = (readnp(root/k/name) for k in ("tool","social","window"))
eyes = readnp(COMMON/c/name)
assert digest(COMMON/c/name)==t["observation_hash"]==r["sight_hash"]
assert t["body_hash"]==r["body_hash"]
assert elder[0].tick==t["tick"]==s["tick"]==p.tick+94320==END==145872
assert p.tick==51552 and (p.y.at==31027200).all() and p.alive.all()
m = restore(p,t,eyes,c)
tape = LagTape(p,t,END,END)
fruit,move = unpack(s,"fruit"),unpack(s,"move")
assert grid(fruit).shape==grid(move).shape==(128,16,4,9)
habit = w["h"].copy()
assert habit.shape==(128,9,4)
~~~

LagTape 在例子里只读回已留的记录。正式继续时按新的结束刻留出空间。长辈的旧桌记录在 room，来访桌盘单独保存在 counter。长辈的方向记录在 eyes，孩子的方向记录在 window。用下一段接续时，两代各读自己的末值。保留未参加会面的其他自然支。孩子旧有的工具旁观从 COMMON 下对应分支读取，同伴观察在 social。

[长辈末档](results/reach/elders.csv) · [孩子末档](results/reach/archives.csv) · [两代与日程](results/reach/roster.csv) · [长辈逐段](results/reach/elder_periods.csv) · [孩子逐段](results/reach/child_periods.csv) · [逐档核对](results/reach/audit.csv) · [会面起点](results/reach/starts.csv)

**会面起点。** 168 份长辈分段档和 180 份孩子分段档均接到预定时刻。1,152 条主线经历与两种诊断副本的会面起点，身体、选择使用的个人记录和方向习惯逐人一致。先来访的同龄人也会被看见，后到孩子的同伴观察记录在主线与 loose 间有 113 条不同，与 neutral 间有 1 条不同。动作没有读取这部分预测。

和[上一轮的起点检查](VISITS-REPRODUCE.md)一样，感受记录 sensory 中还有批量写入造成的缺值位置差异。与 loose 比较涉及 28 条经历的 78 个数，与 neutral 比较涉及 1 条经历的 2 个数。逐处核对过，都是本人没有自由活动、动作序列已结束后的两项待消化估计。延伸段实际读取的体力和睡眠压力一致。以后改变预测的输入时要保留这两类差异。

## 从第 917 天末重建

Windows、Python 3.13.5、NumPy 2.3.4、Numba 0.62.1。在保留前期档案和文件换行的独立工程副本中重建。副本的 results/reach 起初为空。进入 experiments/eden/hands 后依次执行以下命令，保留断言。已封存的阶段会先验摘要，分批运行遇到中断可接续已完成的批次。

~~~powershell
python -B reach_base.py
python -B -m unittest -v test_reach
python -B reach_experiment.py plan
python -B reach_experiment.py run --workers 10
python -B reach_audit.py
python -B reach_paths.py
python -B reach_retrace.py
python -B reach_examples.py
python -B reach_seal.py
~~~

- [日程与原档检查](reach_base.py)生成[方案摘要](results/reach/design.sha256)。[实现摘要](results/reach/implementation.sha256)在第一次会面前固定两代接续、对照和计分代码。[六项测试](test_reach.py)涵盖正反方向、选择和接档。
- [运行入口](reach_experiment.py)的 run 等同于依次执行 live 和 score。[生活程序](reach_life.py)每段先接起长辈及会面的孩子，随后按完整孩子批次重走，与即时运行逐刻比较。[四段封存](results/reach/observations.sha256)包含分段摘要和两代索引。每份档案的摘要在索引内。
- [主计分](reach_score.py)生成[主结果摘要](results/reach/scores.sha256)，包含 36 份逐周期问题和五张结果表。[接档核对](reach_audit.py)另查四段身体、能量、食物、旧习惯与新记录，把[核查表及主结果](results/reach/end.sha256)一起封存。[补充摘要](results/reach/supplement.sha256)包括展示和机理拆解，另存于主比较之后。

## 各段时钟

| 目录 | 世界刻起点 | 可见面日 | 独立生活日 | 下一刻 |
|---|---:|---|---|---:|
| period-1 | 132048 | 918 至 937 | 938 至 941 | 135504 |
| period-2 | 135504 | 942 至 961 | 962 至 965 | 138960 |
| period-3 | 138960 | 966 至 985 | 986 至 989 | 142416 |
| period-4 | 142416 | 990 至 1009 | 1010 至 1013 | 145872 |

每个生活日从 08:00 开始，144 刻，每刻十分钟。block 从 0 开始。roster 中 seed、arm、id 定位一条成长经历。cluster 是整组重抽所用的原邻里。original 为 1 时，见到的长辈与 004-A 的配对记录在童年支上也一致。每个孩子本轮只参加一段会面，同一位长辈依次见四个孩子。每段比较一个孩子自己的 24 天。

## 逐刻记录

**两代人的习惯。** [长辈](reach_house.py)的 raw/main 里仍把 view 留给原搭档。来访时的投影保存在 windows 的 elder_gaze，取值小于 9 时覆盖同刻空白的旧视野。table_turn 标识她实际转动把手，普通动作列中的 10 也包括其他停留，不能据此单列转动。无来访长辈的批次沿用旧格式。counter 的 wheel 按自己的桌前格、对方格、两处坐标、是否转动累计。前三个维度分别为 6、7、4，最后为不转与转。每人 336 个 32 位整数，共 1,344 字节。[孩子](reach_child.py)的 body、tool、predict、window、raw、view、social 见[上一轮](VISITS-REPRODUCE.md)。[同伴观察](reach_peers.py)只将树上取下的果子计入树位观察。

**果子。** raw 的 pos、full 为刻初位置和工具篮，eat、table_eat 分别为吃篮果和桌果。trace 的 0、5、6、7、8 至 9、10 至 11、12 列依次为刻末位置、动作、体力、睡眠压力乘 100、总库存、树位、消化补给。两类取食动作编码 11 和 12。[桌盘](reach_plate.py)在 plate 存 scheduled、kind、fertile、picture、command、loaded、access。kind 为盘中种类，fertile 为对本人有 28 单位补给的种类。loaded 是取食前是否有果，access 是物理上能否透过开口取得，孩子还得在桌前。装盘刻只记 command，不开放。四刻一轮。picture 的商和余数分别给出开口与果子在左 0 或右 1。open_read 和 closed_read 是松开锁扣后第一刻的两种选择，−2 表示不满足读取条件，−1 表示进入自由活动。

**选择。** windows 按长辈批次命名。ids、seed、child 分别给出长辈编号、孩子批次、孩子编号。elder_sky 为长辈向孩子一侧的投影，elder_gaze 为长辈实际看见的孩子位置。allowed 表示此刻可以转，other 的 0 至 5 表示孩子在桌前，6 将更远的位置与缺席合并。q 和 hide 是在场与遮住孩子的四种转动概率，按左左、左右、右左、右右排序。roll 为原抽值，chosen 与 control 分别是自然选择与去掉摆放差别后的传动指令。wheel0 和 wheel 为期初、期末记录。probes 按孩子批次命名，ids 用于对齐。visible 是双方同在桌前的机会，swap_opening 与 swap_plate 为替换位置后的选择，dp、hidden、db 依次为错位减对准的概率差、遮住孩子后的差、同抽值的实选差。would 为若对准在第一刻就会吃，possible 为开放三刻中出现过清醒、站在桌前且盘中有果，got 为在这三刻里吃到了桌果。

## 结果表与补充分析

- [逐人记录](results/reach/people.csv)含每次会面累计的机会和各路线身体读数。first_loose、first_neutral 是与两种对照第一次实际动作不同的世界刻，−1 表示没有。live 为共同生活，loose 为把手与盘子脱开，neutral 为去掉摆放差别。两条对照都固定亲历中的长辈路线。
- [次数](results/reach/opportunities.csv)与[逐人平均](results/reach/responses.csv)分开计算。all 收入全部经历，window 限于有共同机会者，original 限于原童年支，rich 和 light 按本人从桌果所得的 28 与 4 分组。visit1 至 visit4 是按长辈接待顺序分段的补充读数。
- [效果](results/reach/effects.csv)中，open、after、all 分别为前 20 天、末 4 天、整段。table、tree、basket、meals 分别为桌果、树果、篮果与总餐数。cost 是平均每刻不适，deficit 和 pressure 为体力与睡眠两部分，low 为低于 34 的分钟数。对不适及低体力时间，diff 为对照减共同生活，对餐数为共同生活减对照。positive、equal、negative 为各方向的经历数。[计算与抽样](reach_health.py)每批按邻里整组重抽 5,000 次，lo 和 hi 为 95% 百分位界。[判据](results/reach/gates.csv)中 pooled 要求两批同时达到条件。
- [补充拆解](reach_paths.py)沿原轨迹重走，扩展到每次可转后开放的全部三刻。在孩子会做出不同动作前，逐刻读出有果和没果时的完整取食选择，核对两种决定在此前连走向都一致。第一次分歧必须是吃桌果，此后停止该周期的比较。first_bites 的 first 为第 1 至 3 刻，0 表示未找到或本轮不可转。shut 为那一刻取不到时的选择。[逐人](results/reach/path_details.csv)和[合计](results/reach/paths.csv)中 helped、hindered 分别为本轮转动带来和错过的桌果。near 限于装盘时孩子就在桌前。changed 只数去掉摆放差别后转与不转的分歧。最后四列按两种整段对照中首次分歧的方向计数。
- [原身体重走](reach_retrace.py)在初测与复测中各取三类最短前缀，逐次核对[同刻选择](results/reach/retrace.csv)。每次重载整个家庭和来访者，只翻装盘刻的开口。[片段取数](reach_examples.py)从原轨迹选出可逐刻对读的取食、错过和开口对照。取食比较优先用装盘时孩子在桌前、第一刻分歧、28 单位补给的早期例子。[离线页](reach_view.py)直接嵌入[片段数据](results/reach/examples.json)。
- [收尾程序](reach_seal.py)核对[首次分歧与下一餐](results/reach/forks.csv)和[按先后分组的合计](results/reach/meals.csv)。minutes_earlier 为对照与共同生活两边下一餐相差的分钟数，正值表示共同生活较早。less_low 和 less_cost 为从分歧起 144 刻内低体力分钟数和平均不适的减少量，visit 为 24 天的平均不适减少量。早晚按结果分组，只用于解释这次取食之后的变化。
- 阅读页开头并排放的是同一对长辈与孩子的两个生活日，世界刻 132944 和 133672。两次的当前身体各自取自原档。随后是两种把手脱开的例子、三个只换开口的读数和去掉摆放差别时实际影响孩子行动的全部四条经历。
