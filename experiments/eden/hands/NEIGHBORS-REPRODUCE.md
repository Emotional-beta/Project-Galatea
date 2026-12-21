# 004-D　复现与第 822 天入口

[研究结果](NEIGHBORS-RESULTS.md) · [预先方案及原论文](NEIGHBORS.md) · [片段对读](results/neighbors/004-D.html) · [上轮入口](TRANSFER-REPRODUCE.md)

## 从第 821 天末接续

当前自然档的下一世界刻为 **118224**。长辈在 natural/elders，仍是 42 批、5,091 条历史。子代在 natural/children，linked、short、split 各 9 批，每支 1,152 条历史，各用自己这 40 天的身体与记忆。三种童年及不同观察支之间共享出生身份。主分析接 linked。测试副本 mirror_x、mirror_y 只在 diagnostic 下。

在 experiments/eden/hands 目录使用以下只读入口。例子载入 46502 批 replay 童年的孩子，87 号的两位同伴是 20 和 37 号。切换观察支时改变 c。第 805 天末的封存答案用于核对实验，继续生活用第 821 天末的 social。

~~~python
from neighbor_life import (OUT, END, COMMON, target, token, Days, readnp, read,
                           check_snapshot, digest, restore, LagTape)
from neighbor_eye import unpack, grid
from elder import read_world

for key in ("design","implementation","frozen","observations","scores","end","supplement"):
    check_snapshot(OUT/(key+".sha256"))
elder = read_world(12908,"stable",OUT/"natural"/"elders")
c = "linked"
name = token(46502,"replay")
folder = target(c,"test")
r, = [r for r in read(OUT/"archives.csv") if r["file"]==name and r["condition"]==c]
for key in ("body","tool","raw","predict","view","social"):
    assert digest(folder/key/name)==r[key+"_hash"]
p = Days.load(folder/"body"/name)
t = readnp(folder/"tool"/name)
s = readnp(folder/"social"/name)
eyes = readnp(COMMON/c/name)
assert digest(COMMON/c/name)==t["observation_hash"]
assert t["body_hash"]==r["body_hash"]
assert elder[0].tick==t["tick"]==s["tick"]==p.tick+94320==END==118224
assert p.tick==23904 and (p.y.at==14438400).all()
m = restore(p,t,eyes,c)
tape = LagTape(p,t,END,END)
fruit = unpack(s,"fruit")
move = unpack(s,"move")
assert grid(fruit).shape==grid(move).shape==(128,16,4,9)
~~~

这里的 LagTape 只检查接档。继续生活时按新结束刻给感受记录留空间。保留个人时钟、pending 消化、工具状态、旧亲历与旁观、过去的感受预测和新增的两份观察记录。每个孩子自己的 s 里有两名同伴对应的行号 pairs、四日轮班起始相位 phase 和全批可见纹理 marks。排班和行号只用于连接两端视野。第 806 至 821 天的轮班相位相对于最初 24 天反转。移步观察在每个日界处断开。

[长辈索引](results/neighbors/elders.csv) · [子代第 805 天索引](results/neighbors/learning.csv) · [子代第 821 天索引](results/neighbors/archives.csv) · [批次核对](results/neighbors/audit.csv) · [邻里与外观](results/neighbors/roster.csv)

## 从第 781 天末重建

原环境为 Windows、Python 3.13.5、NumPy 2.3.4、Numba 0.62.1。使用带原档的独立工程副本，保留文件路径与换行，重建副本的 results/neighbors 起初为空。在 experiments/eden/hands 中按顺序运行，保留断言。每步核对成功再执行下一步。

~~~powershell
python -B -c "from elders_neighbors import *;from meeting import snapshot,ASSIGN;check_snapshot(B/'end.sha256');check_snapshot(B/'implementation.sha256');check_snapshot(B/'supplement.sha256');assert not LOCK.exists();snapshot(LOCK,[ROOT/'NEIGHBORS.md',ROOT/'elders_neighbors.py',B/'end.sha256',B/'implementation.sha256',B/'archives.csv',B/'elders.csv',B/'supplement.sha256',ASSIGN,ROOT/'young.json',ROOT/'elder.json',ROOT/'../window/config.json',ROOT/'../recognize/cues.py',ROOT/'../window/common.py']);check_snapshot(LOCK);print(BEGIN,END)"
python -B elders_neighbors.py --workers 6
python -B -m unittest -v test_neighbors
python -B neighbors.py plan
python -B neighbors.py learn --workers 9
python -B neighbors.py test --workers 9
python -B neighbor_score.py
python -B neighbor_audit.py
python -B neighbor_patterns.py
python -B neighbor_examples.py
python -B neighbor_view.py
python -B -c "from neighbors import *; snapshot(OUT/'supplement.sha256',[OUT/'end.sha256',*(ROOT/f for f in ('neighbor_patterns.py','neighbor_examples.py','neighbor_view.py')),*(OUT/f for f in ('stages.csv','stability.csv','spread.csv','examples.json','004-D.html'))]); check_snapshot(OUT/'supplement.sha256')"
~~~

- [设计摘要](results/neighbors/design.sha256)覆盖预先方案、长辈实现、旧档索引与旧感知实现。长辈的生活不依赖孩子的测试结果。其后[实现摘要](results/neighbors/implementation.sha256)固定子代模拟、轮班、预测和计分实现。
- [封存摘要](results/neighbors/frozen.sha256)在任何孩子进入第 806 天前写入，含 27 份学习期 social、27 份 forecast 与逐批档案索引。生活层没有读取此次社会预测的接口，因此可以先记录同一段生活，再按时序让双方观察、读页和更新。看不见的时刻既不回答也不更新。取食题的预测早于到树下，移步题在下一帧可以确认位移时更新。
- [测试摘要](results/neighbors/observations.sha256)固定 45 份自然和诊断档的索引。[计分摘要](results/neighbors/scores.sha256)保留九份逐题记录和主要比较。核查脚本从身体轨迹独立重建视野、两树余量、可见果种及起步条件，按第 805 天末的页和权重重算两问的主读数，核对运动起点、续接时钟、工具、消化、观察账和同纹理对照。[结果摘要](results/neighbors/end.sha256)覆盖这些索引与核查脚本。逐批文件的哈希在对应索引中。
- [补充摘要](results/neighbors/supplement.sha256)单列阶段差、行为频率、误差拆解及看过结果后选取的七组片段。片段均来自已计分记录，便于查看同一出发格、同一时段的两位同伴。已有结果可用上方入口核对。重新运行主程序遇到已封存的阶段会先检查摘要。

## 文件和字段

**个人档。** [生活程序](neighbor_life.py)接续 body、tool、raw、predict。旧的工具旁观帧仍在 results/sequence/playback，和个人亲历分开。raw 按人和世界刻连续存储，pos、holding、full 是行动前位置、持物和篮中有果，eat 专指吃篮中果。trace 的第 0、5、6、8 至 9、10 至 11、12 列分别为行动后位置、行动、体力、总库存、树位和营养到账。编号从 0 开始。每个世界日 144 刻，自 08:00 起算，每刻 10 分钟。个人日常刻比世界刻少 94,320。

**社会观察。** [观察程序](neighbor_eye.py)按个人分开保存 fruit 和 move。social 每套包含 pages、head、last_any、last、scenes、counts、weights、blind。主预测取 96 页近期记录的平滑频率和 21 个可塑参数的小网络的平均。主读取需要 673 字节的页与指针和 168 字节的权重，每题 841 字节。两题含其他读法和时段网络共 2,116 字节，按数组有效内容计。分组、世界日志、压缩文件开销另计。

view 的 mark 为可见纹理，不可见为 −1。scene 为从 08:00 起每六小时一个时段。actor 记录看见的格子，both 表示连续两帧可核对。fruit 为本刻看清从树上拿走的果种，move 为从本刻至下一刻是否移步。缺失均为 −1。fruit_live 与 move_live 是读取当时可用个人记录得到的分数，recall 后缀给出最近一次同纹理页的时刻。slot、swap、eligible、fruit_test、own_fruit、own_move 用于排班、对照或计分。两份个人记忆均按真实可见纹理写入。

**封存答案。** learning 下 forecast 中 fruit 与 move 数组按人、相处天数索引、纹理、时段、模型排列。天数取 0、4、12、24。模型顺序见 models。后缀 swap 是交换过去纹理后重新学习的原预测，merged 是两人从头合并后的原预测。合并项没有纹理轴。两人平均在计分时先平均概率再平方。每道新题的答案都来自同一个封存时点，不能拿测试期的 live 替代。

**逐题。** questions 的九个文件按出生批次和童年命名。fruit_old、fruit_mirror_x、fruit_mirror_y 与相应的 move 数组保存题目。id 是观察者，peer 是同伴，slot 区分两人，tick 是行动前世界刻。start 和 finish 是本刻和下一刻的刻初位置。果种题的 y 在下一刻内观察，0 为甲、1 为乙。移步题的 y 在下一刻开始时可见，0 为留在原格、1 为移动。p 的两轴对应 ages、models。以下例子取 87 号第 815 天晚上的一道题。

~~~python
q = readnp(OUT/"questions"/name)
a = q["fruit_mirror_x"]
one, = a[(a["id"]==87)&(a["tick"]==117297)]
assert (one["peer"],one["start"],one["finish"],one["y"])==(20,17,9,0)
print(q["ages"],one["p"][:,list(q["models"]).index("actual")])
~~~

## 计分与补充数据

[计分实现](neighbor_score.py) · [整组区间](neighbor_stats.py) · [核查](neighbor_audit.py) · [阶段差与行为频率](neighbor_patterns.py) · [片段取数](neighbor_examples.py) · [离线页](neighbor_view.py)

- [coverage](results/neighbors/coverage.csv) 对每条成长经历和每个问题保留一行。train0、train1 是相处期亲眼看清两人的次数，yes0、yes1 为其中结果为 1 的次数。布局前缀后接 visible、possible、tracked、test、yes，依次是看得见、起点满足条件、下一帧仍能核对、可计分、答案为 1。果种题从 tracked 到 test 还需对方实际从树上取食。trained、qualified 和 old_qualified 分开保留相处、新院和旧院资格。[opportunities](results/neighbors/opportunities.csv) 中 on_main 是在新院资格人群中观察的题数。
- [people](results/neighbors/people.csv) 保存符合相应比较条件的逐人误差。[summary](results/neighbors/summary.csv) 按成长经历等权汇总，births 为出生身份数，clusters 为邻里数。n0、n1 是两位同伴贡献的题数。layout 为 both 时先给两个新布局等权。variant 为 main 时取相处 24 天的预期，day0、day4、day12 使用相同未来问题。first、balanced 分别取每人第一题、同等数量的最早题。matched 在每种布局取同一出发格和时段都有两位同伴出现过的组合，每个组合等权。common 要求旧院和两套新院都有资格。unlike_self 只保留常吃种类与观察者相反的同伴。
- actual 是原预测。swap、mean、merged 是三个主要对照。last_any 与 last 分别读所有来者的最近一次、同纹理最近一次。scene 与 count 按时段和纹理分别长期计数。book 与 exact 使用最近 96 页，后者同时匹配时段。net 用纹理和时段，blind 仅用时段。own 在果种题按本人常吃果种作答，在移步题为本人的移步频率。所有作答只读相应相处时点前的经历。
- [contrasts](results/neighbors/contrasts.csv) 的 diff 是对照误差减原预测，lo、hi 为配对整组重抽的百分位界。[gates](results/neighbors/gates.csv) 的 pooled 通过要求初测和复测都通过。资格人数、两组区间下限和各布局方向分别列出。
- [stages](results/neighbors/stages.csv) 在同一批题目上计算早期误差减晚期误差，沿用原邻里重抽。 [stability](results/neighbors/stability.csv) 的 consistent_both 统计相处和测试中始终只出现同一种结果的观察者与同伴配对数。same_direction 比较两人在相处期与测试期哪个更常出现结果 1，测试期两个新布局先等权。
- [spread](results/neighbors/spread.csv) 只拆解既有误差。令原预测为 m+h，互换为 m−h，结果为 y。原预测相对平均 m 的改善等于 2h(y−m)−h²。alignment 是前项的均值，等于相对互换改善的一半。squared_half_gap 是 h² 的均值。两项相减为 gain。各项沿用主分析的权重。
