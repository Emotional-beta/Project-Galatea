# 004-G　复现与第 1110 天入口

[结果](CANOPY-RESULTS.md) · [误差与分工](CANOPY-DIAGNOSIS.md) · [两院逐刻对照](results/canopy/004-G.html) · [主方案](CANOPY.md) · [原始论文](../../../研究资料/004-G从别人的动作中能看出什么.md) · [上一轮](REACH-REPRODUCE.md)

## 从哪里继续

第 1109 天末的下一个世界刻是 **159696**。从 [period-4/natural](results/canopy/period-4/natural) 接续。长辈仍是同一批原院与搭档。孩子的主线为 linked，short 与 split 保留各自的生活。当初的三种童年在每个目录下按 stable、change、replay 命名。separate 和 screen 在 diagnostic 下，各自从第 1013 天的主线分出，仅供比较。

每个孩子的 body、tool、predict、window、raw、social、view 仍在，另有 net 和 light。孩子自己的旧工具观察从 COMMON 读。身体、消化队列、未完成的操作、篮子、手里拿着的物件都跟人走。长辈的旧转盘还在 room，上次来访盘的累计次数单存 counter。四段中来访窗关闭，长辈仍与原搭档生活。

| 段 | 世界日 | 起始刻 | 下一刻 | 子代个人下一刻 | 用途 |
|---|---|---:|---:|---:|---|
| 1 | 1014 至 1037 | 145872 | 149328 | 55008 | 连续生活 |
| 2 | 1038 至 1061 | 149328 | 152784 | 58464 | 累积线索，选定干扰单元 |
| 3 | 1062 至 1085 | 152784 | 156240 | 61920 | 后半程检验 |
| 4 | 1086 至 1109 | 156240 | 159696 | 65376 | 后半程检验 |

生活日从 08:00 开始，每天 144 刻。末档子代年龄为 39,321,600 秒。第 1110 天 08:00 正好轮到新一轮补货。身体里的 tree 是上轮最后位置，下一次分配前要保留它。若沿用 004-G 场地，新一轮的世界摆法按原办法独立抽取。她自己仍能保留之前的估计。net 中的近期感觉随人保留，不随换果清空。累计误差、单元名单仅供研究者读数。

## 只读一批末档

在 experiments/eden/hands 中执行下列 Python 片段。入口选一个遮挡侧的孩子，还原她所在的批次、个人记忆、原同伴和对应的长辈。

~~~python
from canopy_base import *
from canopy_life import check_kid
from canopy_elders import load
from canopy_seal import verify
from neighbor_life import restore, LagTape
from neighbor_eye import unpack, grid

verify()
b, c = BLOCKS-1, "linked"
x = next(r for r in roster() if r["dark"] and r["seed"] == 46502)
name = token(x["seed"], x["arm"])
rec, = [r for r in read(OUT/"archives.csv") if r["file"] == name and r["condition"] == c]
check_kid(rec)
root = folder(c, b)
p = Days.load(root/"body"/name)
t, s, w, n = (readnp(root/k/name) for k in ("tool","social","window","net"))
eyes = readnp(COMMON/c/name)
assert digest(COMMON/c/name) == rec["sight_hash"] == t["observation_hash"]
assert digest(root/"body"/name) == t["body_hash"]
assert p.tick == 65376 and p.tick+Y["days_start"] == END == 159696
assert n["tick"] == s["tick"] == t["tick"] == w["begin"]+SPAN == END
eq(p.y.at,39321600)
assert p.alive.all()
m = restore(p,t,eyes,c)
tape = LagTape(p,t,END,END)
habit = w["h"].copy()
social = {k:unpack(s,k) for k in ("fruit","move")}
assert grid(social["move"]).shape == (128,16,4,9)
state = {k:n[k].copy() for k in ("w","v","trace","count")}
assert state["w"].shape == (128,24,29) and state["v"].shape == (128,14,25)
i = x["id"]
eq(s["pairs"][:,i],[x["peer0"],x["peer1"]])
a = token(x["elder_seed"],x["arm"])
er, = [r for r in read(OUT/"elders.csv") if r["file"] == a]
world, wheel = load(x["elder_seed"],x["arm"],b,er)
r, = np.flatnonzero(world[0].ids == x["elder_id"])
assert world[0].tick == END and world[2]["mate"][r] >= 0
assert wheel[r].shape == (6,7,4,2)
~~~

以上 LagTape 只读到已保存的感受。继续时为新的生活时段分配空间。net 的 w、v 是个体的可塑参数，trace 是 14 个感觉量的近期活动，count 是各组可见时刻次数。rank、nobs、loss、penalty、lesion 分别是干扰名单、当段观察数、误差和、逐单元干扰增量和与整组干扰增量和。rank 只在诊断读数使用。

## 从第 1013 天末完整重建

Windows，Python 3.13.5，NumPy 2.3.4，Numba 0.62.1。保留前期存档、原实现和文件换行。在 results/canopy 尚为空的独立工程副本中，进入 experiments/eden/hands，保留断言运行。原目录已有结果时入口会查摘要、跳过已完成的部分，不能拿这一点当作独立重复运行。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B canopy_base.py
python -B -m unittest -v test_canopy test_canopy_net test_canopy_score
python -B canopy_experiment.py plan
python -B canopy_register.py
python -B -m unittest -v test_canopy_extra test_canopy_frozen test_canopy_order test_canopy_motor
python -B -m unittest -v test_canopy_witness test_canopy_readings test_canopy_trace
python -B canopy_extra.py plan
python -B canopy_order.py plan
python -B canopy_experiment.py run --workers 9
python -B canopy_extra.py run --workers 7
python -B canopy_order.py run --workers 6
python -B canopy_witness.py run
python -B canopy_readings.py
python -B canopy_trace.py --workers 6
python -B canopy_arrivals.py
python -B canopy_checks.py
python -X utf8 -B canopy_examples.py
python -B canopy_seal.py
~~~

主方案和实现分别在 [design.sha256](results/canopy/design.sha256) 和 [implementation.sha256](results/canopy/implementation.sha256)。运行分为 live、score、audit，run 依次执行三步。每段分批写完后校验摘要再写入下一段。若要核对本次实际执行时序，辅助方案分别在第 1 段和第 3 段期间单独记录，均在读取后半段成效前，详见[辅助方案](CANOPY-SUPPLEMENT.md)和[顺序分析](CANOPY-ORDER.md)。辅助计分校正过两处，下一餐追至轨迹结束，独立对照用自己的机会数。最终使用 [analysis-code-v2.sha256](results/canopy/analysis-code-v2.sha256)，本次的初版保留在 supplement-v1 供对读。

[亲见答案](CANOPY-WITNESS.md)在四段孩子生活完成、尚未读取主成效时另行记录。上面的 register 一次生成三份辅助方案的摘要，方便从头复现。[误差核对](CANOPY-READINGS.md)、[权重增量分解](CANOPY-TRACE.md)和落点来源均在读取主结果以后进行，属于事后解释。汇总入口为 [supplement.sha256](results/canopy/supplement.sha256)。已有结果只核对可运行 python -B canopy_seal.py。它逐项核对方案、代码、各段清单、计分、报告和辅助产物。整批底层档案的字节与身体连续性在主实验中核过，若需对现有底层文件再做全量核对，可执行 python -B canopy_seal.py --archives。

## 数据索引

- [名册](results/canopy/roster.csv)中的 seed、arm、id 唯一定位主线成长经历。cluster 为原邻里，dark 表示遮挡侧，mirror 表示两院朝向相反。peer0、peer1 为原轮班的两位邻居。每个 [calendar](results/canopy/calendar) 文件含 24 天相遇安排和每人 144 次供果朝向。训练输入看不到名册。
- [长辈末档](results/canopy/elders.csv)与[各段清单](results/canopy/elder_periods.csv)每段 42 批。[孩子末档](results/canopy/archives.csv)与[各段清单](results/canopy/child_periods.csv)每段 45 份，其中 27 份自然支、18 份对照。各档摘要在清单中。[逐批核对](results/canopy/audit.csv)和[完整性摘要](results/canopy/end.sha256)。
- [身体与生活](canopy_life.py)的 raw 记录里，pos 是刻初格，trace 的第 0、5、6、7、8–9、10–11、12、13–14 列按零起算，依次为终格、动作、终体力、睡眠压力乘 100、库存、各果种所在格、消化补给、行动时的两种果估值。11、12 进食，13 睡眠，14、15 寻食，其他为原有的活动。真实果种索引只在决定好目的地后用于世界移动。eat 表示工具篮果。不能把走到一端、拿到果和补给到账混为同一刻。
- [感官与记录](canopy_sense.py)的 light 中，awake 是刻初醒着，actor 和 mark 为可见格及纹理，−1 不可见。truth 为左端的果种，0 甲、1 乙。dim 为挡板未抬起。prob、blind、now 是本人神经网络对左端为乙的三种估计。醒着且开挡板时用真实果色决定行动。first 是这个周期首次极端估计至少一种会让她出发，主机会还要求 awake。opts 顺序为原读数、遮住同伴坐标、仅去掉坐标的历史、各半、左甲右乙、左乙右甲。−2 为已开挡板，−1 进入自由活动，0 左、1 右、2 睡觉、3 吃篮果。旧观察页仍在 social，view 里留另一个人可见的位移。
- [逐人统计](results/canopy/people.csv)中 early、late、all 为前 48 天、后 48 天与全部，p1 至 p4 为各 24 天。[机会数](results/canopy/opportunities.csv)、[配对差异](results/canopy/effects.csv)、[主判据](results/canopy/gates.csv)、[主机会明细](results/canopy/choices)。均值按经历等权，差异正值表示主线相对该对照更好。对照分别使用自己的机会和身体。按体力计的低能量时间单位为分钟。频次和差值的分母不同。
- [分工](results/canopy/specialization.csv)和[七组交叉干扰](results/canopy/specialization_matrix.csv)为遮一组后两项估计平均平方误差的变化。target 为被读出的量，removed 为选择干扰名单的依据。[固定隐层](results/canopy/frozen.csv)的 live-fixed 是正常学习减固定初始隐层。gap 越大表示相对分工越明显，loss 和 fruit_brier 越小越好。[逐人记录](results/canopy/frozen_people.csv)保留两边各自选出的单元。
- [线索分析](results/canopy/cues.csv)及[逐人](results/canopy/cue_people.csv)仅用后半段。arrival 要求当前供果轮次内连续两次看见同伴从别处移到取食点。all 含全部，其他子集只在本人有相应机会时纳入，paired 要求同一个人看见两位高营养端关系不同的同伴移到同一落点。direction 表示加回位置后向真相移动的平均量，aligned 减 spread 等于相对各半的误差改善。[顺序分析](results/canopy/order.csv)里 reverse 只颠倒最近看见的几个位置，past 只去掉当前坐标。两者保留纹理和眼前可见性。original 的既有权重没有改写。
- [下一餐](results/canopy/meals.csv)和[逐次](results/canopy/journeys)从决定刻向后看。ate_here 要求在下一次补货前于自己刚决定去的那一端吃到，next_tick 只取下一刻就吃的。不同机会的下一餐可以重合，不可把这些次数相加当作总餐数。补给到期仍按两刻。后面没有保存到下一餐时保留为缺测。[片段索引](results/canopy/examples.csv)与[逐刻画面数据](results/canopy/examples.json)。
- [亲见答案](results/canopy/witness.csv)里 diff 为对照误差减当前读法误差。merged 只区分落点，其他同时区分纹理。见[人次](results/canopy/witness_people.csv)、[汇总](results/canopy/witness_counts.csv)和[时距](results/canopy/witness_delays.csv)。decision 从全部等到答案的决定刻算，paired_decision 同时要求见过落点，landing 从对应落点算。单位为刻。
- [概率分档和前轮摆法](results/canopy/calibration.csv)中 prior 仅上一轮清醒见过果色，prior_alone 再限本轮未见同伴。band5 至 band9 是较可能的摆法从 50% 到 100% 分出的五档，左闭右开，最后含 100%。[上轮连接增量](results/canopy/contributions.csv)和[按次记录](results/canopy/contributions)中，delta 是未裁剪的初值、第一眼和其余更新的增量，prob 是三次累加后各自裁剪到 0 至 1 的概率。looks 为上轮累计亲见果色刻数。上一轮没见过果色时，prior 字段只用于核查世界。
- [改选](results/canopy/switches.csv)的 changed 包含从不走到走、从走到不走以及左右互换。reversed 只计左右互换。[选定方向后的下一餐](results/canopy/recovery.csv)中 next28_same_round_other_site 只计主动出发后在同轮另一端吃到的高补给果，排除篮子。[落点来源](results/canopy/arrivals.csv)和[按次记录](results/canopy/arrivals)沿本人看见同伴移动到取食点的前一刻查同伴动作。long 为两次所见位置的曼哈顿距离大于 1，one 为 1，seek 为寻食，other 为其他活动。probe 与 network 是两种读法猜中的比例，各半计半次。action、brier 和主方案一样比较本人和临时拿掉同伴位置。每个子集先在经历内平均，有相应记录的经历等权，邻里重抽种子 404521。
- [九段回放](results/canopy/004-G.html)用 [canopy_examples.py](canopy_examples.py) 按情形选取较早的复测记录，筛去切换日和展示时长不够的时刻。第一段为看到落点、去相反一侧且选对的例子，第二段在同一人、同一同伴、同一落点、同一出发方向里找相反结果。其余依次涵盖跟随、同伴离开、错选、只改估计、未见落点、取消出发、刚换果。各段按本批次内的个人编号显示，研究者视角才展示两院的果色和同伴动作。
- [事后敏感性核对](results/canopy/sensitivity.csv)仅读取已保存的逐人统计。all 包含三种童年，original 按 [004-F](REACH-REPRODUCE.md) 的 original 列只取与 004-A 长辈配对相同的一支。linked、separate 分别是该支保留位置相对在当下拿掉位置的改善。difference 为前两项之差，vs_separate 为两段生活各自原读数的比较。按原邻里重抽，种子 404522。[第二版](results/canopy/sensitivity-v2.sha256)分别列三支的机会数。初版仅列主线机会数，保存在 sensitivity-v1，逐项均值与区间相同。
