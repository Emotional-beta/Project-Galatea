# 004-E　复现与第 918 天入口

[研究结果](VISITS-RESULTS.md) · [隔窗相见](results/visits/004-E.html) · [预先方案与原论文](VISITS.md) · [上轮入口](NEIGHBORS-REPRODUCE.md)

## 从第 917 天末继续

下一世界刻为 **132048**。沿用 [period-4/natural](results/visits/period-4/natural) 下的个人档。长辈 42 批共 5,091 条历史，子代 linked、short、split 各 9 批，各有 1,152 条历史。主线为 linked。诊断用的 blind 与 replay 放在各期 diagnostic 目录。文件名里的 replay 表示童年条件，和目录里的固定回放是两个变量。

在 experiments/eden/hands 中使用以下只读例子，同时载入一个孩子和本轮见过的长辈。保留原搭档和所有未完事项。切换子代批次可改 job，切换自然观察支可改 c。

~~~python
from visit_base import (OUT, END, BLOCKS, roster, read, token, folder, seniors,
                        digest, readnp, check_snapshot, np)
from visit_world import read_world, verify_files
from visit_baseline import check_files
from neighbor_life import COMMON, Days, restore, LagTape
from neighbor_eye import unpack, grid

for key in ("design","implementation","baseline","visitors","observations","scores","end","supplement"):
    check_snapshot(OUT/(key+".sha256"))
job,ident,c = (46502,"replay"),87,"linked"
b = BLOCKS-1
match, = [r for r in roster() if (r["seed"],r["arm"],r["id"])==(*job,ident)]
person = match["elder_seed"],match["elder_arm"]
er, = [r for r in read(OUT/"elders.csv") if r["file"]==token(*person)]
verify_files(er)
elder = read_world(*person,seniors(b))
i, = np.flatnonzero(elder[0].ids==match["elder_id"])
assert elder[2]["mate"][i]>=0
name = token(*job)
root = folder(c,b)
r, = [r for r in read(OUT/"archives.csv") if r["file"]==name and r["condition"]==c]
check_files(r)
p = Days.load(root/"body"/name)
t,s,w = (readnp(root/k/name) for k in ("tool","social","window"))
eyes = readnp(COMMON/c/name)
assert digest(COMMON/c/name)==t["observation_hash"]==r["sight_hash"]
assert t["body_hash"]==r["body_hash"]
assert elder[0].tick==t["tick"]==s["tick"]==p.tick+94320==END==132048
assert p.tick==37728 and (p.y.at==22732800).all() and p.alive.all()
m = restore(p,t,eyes,c)
tape = LagTape(p,t,END,END)
fruit,move = unpack(s,"fruit"),unpack(s,"move")
assert grid(fruit).shape==grid(move).shape==(128,16,4,9)
habit = w["h"].copy()
assert habit.shape==(128,9,4)
~~~

这里的 LagTape 只检查接档。实际继续时需要按新的结束刻留出空间。长辈的 eyes 里 h 已包含本轮见面时积累的方向习惯。孩子随身带走的是各自 window 的末值 h，每人 9 格 × 4 方向 × 4 字节，共 144 字节。表的输入是所见投影格。表中记的是自己在这种画面前走过的方向。保留原来的身体、消化队列、工具与进行中的动作、亲手获得的经验和独立的旁观记录。对同龄人两类行为的观察继续写入 social。

[长辈末档索引](results/visits/elders.csv) · [孩子末档索引](results/visits/archives.csv) · [两代配对](results/visits/roster.csv) · [长辈逐段索引](results/visits/elder_periods.csv) · [孩子逐段索引](results/visits/child_periods.csv) · [逐档核对](results/visits/audit.csv)

[会面前核对](results/visits/starts.csv)按来访孩子逐人比较身体和个人网络、工具与感受记录、方向表。首段三边读取同一份原档，后面三段分别比较上段末档。先见过长辈的孩子也会被同龄人看见，另列会面前同伴观察记忆已不同的人数。两题的同伴预测继续独立更新，动作选择没有读取这部分记忆。

**有两类差异要随档保留。** 同伴观察记录在双向与固定回放间有 583 条经历不同，与无长辈间有 723 条不同。另外，感受表 sensory 中，两项未来消化估计的缺值位置分别涉及 62 条经历的 314 个数、85 条经历的 422 个数。旧程序 [Feeling.choose](sensation.py) 在批内有人自由活动时就为全批写这两列。上述差异全部位于本人没在自由活动、已过动作序列末尾的延伸部分。核对时逐处查过时刻与批内动作。这两列在个人预测中只读序列起点或动作范围内的值，延伸部分用的是体力和睡眠压力。两者沿全段都一致。全部 1,152 条经历的动作输入相同。未来若让同伴预测或延伸部分的这两列参与行动，需要重新核对比较起点。

## 从第 821 天末重建

环境为 Windows、Python 3.13.5、NumPy 2.3.4、Numba 0.62.1。使用带原档的独立工程副本，保留路径和文件换行，重建副本的 results/visits 起初为空。在 experiments/eden/hands 中按顺序运行。保留 Python 断言，每一步通过再继续。已完成的运行阶段会先核对相应摘要或逐批索引。

~~~powershell
python -B visit_baseline.py plan
python -B -m unittest -v test_visit_start
python -B visit_baseline.py run --workers 8
python -B -m unittest -v test_visits
python -B visit_experiment.py plan
python -B visit_experiment.py run --workers 9
python -B visit_audit.py
python -B visit_paths.py
python -B visit_retrace.py
python -B visit_examples.py
python -B visit_view.py
python -B visit_seal.py
~~~

- [设计摘要](results/visits/design.sha256)包含上轮档案索引、日程、视野、方向选择、孩子的接档和身体读数。[基线摘要](results/visits/baseline.sha256)收录未见面时的三条支线。[实现摘要](results/visits/implementation.sha256)在双向相见前封存，覆盖长辈、孩子的回放、三刻比较、计分与统计。
- [长辈与会面](results/visits/visitors.sha256)封存四段长辈索引和两代见面的逐刻记录。[两代生活](results/visits/observations.sha256)增加完整子代索引。每批档案的摘要在索引里。重新计分前会比较双向当刻执行和随后完整接档重走的结果。
- [主结果](results/visits/scores.sha256)含 36 份逐刻比较和五张统计表。[接档核对](results/visits/end.sha256)包括各段核对与主结果摘要。[补充读数与回放](results/visits/supplement.sha256)另存分歧发生的位置、进食先后、原身体重走和画面取数。
- [基线](visit_baseline.py)和[会面](visit_experiment.py)分别从第 821 天末接起。会面程序可以分成 elders、children、score 顺序执行，和 run 相同。基线任务与未封存的双向代码互相独立。诊断分支没有写回自然档。

## 每段记录怎样读

| 文件夹 | 世界刻起点 | 互见起止日 | 独立生活日 | 下一刻 |
|---|---:|---|---|---:|
| period-1 | 118224 | 822 至 841 | 842 至 845 | 121680 |
| period-2 | 121680 | 846 至 865 | 866 至 869 | 125136 |
| period-3 | 125136 | 870 至 889 | 890 至 893 | 128592 |
| period-4 | 128592 | 894 至 913 | 914 至 917 | 132048 |

一天自 08:00 起，144 刻，每刻十分钟。代码和表里 block 为 0 至 3。roster 中 id、arm 和 seed 共同定位一条成长经历。cluster 是上轮四人邻里。original 为 1 时，长辈与 004-A 的配对记录连童年支也一致。每位长辈连续生活，依次见四位孩子。每位孩子只在分到的那一期参加会面。其余时间依旧在自己的院子中生活。各期比较的单位为从本人会面起点出发的 24 天。

**长辈。** [见面程序](visit_world.py)沿用[旧身体与工具](device.py)。raw/main 的 view 保留原搭档，来访孩子的画面另存于 windows。重复计算方向习惯时，先对齐档案内的出生编号。长辈看见孩子时用 live_gaze，其余时刻用原搭档投影 live_old。已选中可换向的一步由 raw_dir 大于等于零标识。原有动作概率与抽值分别见 p 和 u。

**孩子。** [逐刻生活](visit_child.py)接续 body、tool、raw、predict 和分开的工具旁观。raw 中 pos、holding、full 为当刻开始的位置、持物和篮中有果。trace 的 0、5、6、7、8 至 9、10 至 11、12 列为结束时位置、动作、体力、睡眠压力乘 100、总库存、树位和消化补给。op、phase、drop、eat 为操作、两步中的阶段、落果和吃篮中果。window 保留方向习惯初末值 h0 与 h、本人看到的 key、原方向 raw_dir、等价方向位集合 mask、细分抽值 u、选向概率 chance。孩子的方向抽值需按[方向规则](visit_kernel.py)与原方向在合法集合中的次序合成。左右上下的编码分别为 0 至 3。每个可见投影格编码 0 至 8，缺席为 9。原有[同伴观察](visit_peers.py)仍分成 view 和 social，字段见[上轮说明](NEIGHBORS-REPRODUCE.md)。

**会面。** windows 用长辈批次命名，ids 是长辈编号，seed、child 是来访孩子批次和编号。live 是自然见面的长辈，fixed 是观看孩子无长辈路线的长辈，child 是实时参与的孩子。两边都保留搭档的位置与轨迹。sky 是在长辈一侧可提供的投影，孩子还须清醒且站在窗前才能看见。gaze 是长辈实际看到的来访者。kid 是孩子的院中位置。固定输入一侧的 kid 取自 blind，孩子观看固定长辈后的自身行为在 diagnostic/replay 中。

**三刻问题。** [提问实现](visit_probe.py)以子代批次为单位写入 probes。先通过 ids 对齐孩子。front_row 指向该文件的行号，front_j 是当期偏移。第一刻取 initial、alternative 和 dest。第二刻取 child0、child1、child_alt_pos。第三刻取 elder0、elder1。严格回传见 strict。tv_child、tv_elder 为两个方向分布的总变差距离。mass_child、mass_elder 的四项依次为原画面和替换画面下原选方向的概率、原画面和替换画面下另一方向的概率。两方向自身概率都改变时可另查 both_mass。cut_to、cut_back 记录分别遮挡时会做的动作，replay_child、replay_elder 是将原画面固定后读到的动作。back 是孩子先迈步的另一组单向问题。

## 统计和核查

- [逐人结果](results/visits/people.csv)保存所有人的机会、先后顺序和身体后果。first_seen、first_child 是双向与无长辈比较，first_input、first_elder 是长辈看两条孩子路线的比较，first_reply、first_return 是孩子看双向与固定长辈的比较。每一对分别为首次画面不同和首次动作不同的世界刻，−1 表示未发生。now 与 feedback_now 记录在双向的个人历史上只换分歧当刻的画面，是否足以改变实际方向。
- [逐刻次数](results/visits/opportunities.csv)和[逐人比例](results/visits/rates.csv)分开计算。[效果](results/visits/effects.csv)中 live、control 为两边各自的均值。对不适、低体力时长等，diff 取对照减双向，对成功率等取双向减对照。positive、negative 按差值方向计数。进食次数、睡眠时间等只表示多少。lo 和 hi 为按原邻里整组重抽的 95% 百分位界。pooled 的[判据](results/visits/gates.csv)取两批是否同时通过。
- [计分](visit_score.py)通过[生理读数](visit_health.py)和[整组重抽](visit_stats.py)计算。时间前缀 all、open、after 分别指整段、前 20 天和其后 4 天。cost 为两项不适之和的每刻均值。low、sleep 按分钟给出。offer 表示有机会，tried 是新开始操作，pair 是第一次新开始后接上第二下，success 是这两下落果，completed 数新起操作的全部落果，repeated 表示至少两次，fresh 表示吃到本期新操作得到的果。old_bites 保留首次新开始前吃到的篮果。
- [核查程序](visit_audit.py)从每期身体和工具档重建时钟、视野、方向计数、同龄观察和续接信息。[补充拆解](visit_paths.py)读取原始记录，写出[逐人路径](results/visits/path_details.csv)和[分步次数](results/visits/paths.csv)。低体力条件取刻初体力小于 34。sensitive 指看得见长辈且走普通一步有等价方向可选，replaced 为实际方向与原方向不同。first_cost 从首次传回孩子的那一步算起，含 144 刻。早晚比较取分歧后的下一餐，已在消化的食物照常结算。
- [原身体重走](visit_retrace.py)从每批的已记问题选取短前缀，对两种画面重新运行完整决策过程，核对[所选片段](results/visits/retrace.csv)。孩子和长辈各自保留原路到被提问的时刻。抽值、前缀和落点分别核对。没有新增独立样本。[画面取数](visit_examples.py)另从整段记录选择不同后果的例子，[离线阅读页](visit_view.py)使用[片段数据](results/visits/examples.json)。
- [收尾核对](visit_seal.py)同时从逐人路径汇出[下一餐与不适](results/visits/meals.csv)。day、low、visit 分别表示从分歧起 24 小时的不适、同一时段低体力分钟和整个 24 天的不适。三类进食先后由结果决定，供事后分析。另有一条长辈在关窗后才首次改步的经历，保留 first_elder 原时刻。它在分解表里记为 late_elder，见面期 adjusted 仍为零。
