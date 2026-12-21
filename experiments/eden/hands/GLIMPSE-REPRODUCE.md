# 004-H　存档、核对和复现

[研究结果](GLIMPSE-RESULTS.md) · [逐刻回看](results/glimpse/004-H.html) · [主要方案](GLIMPSE.md) · [连接与记忆](GLIMPSE-READINGS.md) · [相邻三刻](GLIMPSE-BOUNDARY.md) · [论文笔记](../../../研究资料/004-H反复看见和独立经历.md) · [第 1109 天末](CANOPY-REPRODUCE.md)

## 第 1206 天从哪里开始

[第 1205 天末原档](results/glimpse/period-4/natural)保留长辈及原搭档和各自生活的孩子。世界下一刻 **173520**，第 1206 天 08:00。孩子个人钟为 **79200**，年龄 47,616,000 秒。世界与个人钟差 94,320 刻。两种果的分配保留到末刻。下一刻轮到补货和新回合的第一眼，上一回合结束时的近期记录和个人权重仍在。

| 段 | 世界日 | 起始刻 | 下一刻 | 子代个人下一刻 |
|---|---|---:|---:|---:|
| 1 | 1110 至 1133 | 159696 | 163152 | 68832 |
| 2 | 1134 至 1157 | 163152 | 166608 | 72288 |
| 3 | 1158 至 1181 | 166608 | 170064 | 75744 |
| 4 | 1182 至 1205 | 170064 | 173520 | 79200 |

[孩子末档索引](results/glimpse/archives.csv)列出此前每条自然经历和本轮另开的副本。沿用 linked 为主线，short、split 从各自档案接续。每条各有 stable、change、replay 三种童年。reverse、mixed 只供研究，分别从第 1109 天末的 linked 分出，见 [diagnostic](results/glimpse/period-4/diagnostic)。[长辈末档索引](results/glimpse/elders.csv)的 42 批仍各自与原同伴生活，来访盘累计记录在 counter。

在 `experiments/eden/hands` 运行 `python -B glimpse_resume.py` 可只读载入一批。要按人查找，用以下入口。

~~~python
from glimpse_base import roster
from glimpse_resume import family

x = next(r for r in roster() if r["dark"] and r["seed"] == 46502)
child, elder = family(x, c="linked")
i = child["index"]
p = child["body"]
assert p.ids[i] == x["id"] and p.tick == 79200
assert elder["world"][0].tick == 173520
w = child["shared"]["w"][i]
v = child["shared"]["v"][i]
assert w.shape == (24, 29) and v.shape == (14, 25)
~~~

[载入程序](glimpse_resume.py)保留身体、消化、手持物、工具篮、未完成动作、旧观察和个人记忆。shared 是此人各组感官共用的连接、计数和近期活动，不同人各持一份。social 分别保留原有的窗中移动页和果种页。recent 的结束刻等于起始刻，便于静态检查。继续生活时按新的区间分配可写空间。rank、loss、penalty、lesion 等是记录端读数。若沿用本轮环境，取 [roster.csv](results/glimpse/roster.csv) 中原来的邻里、遮挡侧、朝向和节奏对应，下一回合另抽偏向、节奏和五份潜在摆放。保留当前时钟和每个人的感觉迹。

## 按原方案复现

环境为 Windows，Python 3.13.5、NumPy 2.3.4、Numba 0.62.1。工作目录为 `experiments/eden/hands`，保留断言。复核已有结果可直接运行最后一条命令。独立重建时在单独的工程副本里保留 004-G 及以前的存档、代码和换行，令新副本的 results/glimpse 初始为空。原工程中的步骤识别已完成的文件并检查摘要。

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B glimpse_old.py
python -B glimpse_base.py
python -B -m unittest -v test_glimpse test_glimpse_old test_glimpse_elders test_glimpse_panel test_glimpse_replay test_glimpse_score test_glimpse_window
python -B glimpse_experiment.py plan
python -B glimpse_register.py
python -B -m unittest -v test_glimpse_layers test_glimpse_trace test_glimpse_triplets test_glimpse_boundary
python -B glimpse_readings.py plan
python -B glimpse_boundary.py plan
python -B -u glimpse_experiment.py run --workers 9
python -B -u glimpse_readings.py run --workers 6
python -B -u glimpse_boundary.py run --workers 7
python -X utf8 -B glimpse_examples.py
python -B glimpse_resume.py
python -B glimpse_seal.py --archives
python -B glimpse_seal.py --check-only --archives
~~~

本次先保存主设计、日程、执行和计分代码、连接与记忆读数方案，再开始唯一一次生活。第一段期间提出相邻时刻比较，第一段结束前后另存方案，那时已看过程序核算和一批可用机会数。补充程序都在主结果读出前固定。重建脚本把两个只读方案一起登记，原目录中只校验已有摘要。初测和复测各自按原出生与邻里归组。重建相同种子用于核对计算，复测证据来自预先划开的两批。

## 文件和计分约定

- [旧记录](results/glimpse/prior/record.sha256)、[主设计](results/glimpse/design.sha256)、[正式实现](results/glimpse/implementation.sha256)、[生活记录](results/glimpse/observations.sha256)、[逐段核算](results/glimpse/end.sha256)、[主要读数](results/glimpse/scores.sha256)、[记忆与连接](results/glimpse/readings.sha256)、[分界读数](results/glimpse/boundary.sha256)、[结题清单](results/glimpse/complete.sha256)。逐段结束时先核对完成记录，按原次序写入索引。出现中断时可按已有摘要继续。
- [孩子的各段](results/glimpse/child_periods.csv)每条都有来源和前一份 body、tool、social、net 摘要。[长辈的各段](results/glimpse/elder_periods.csv)含原有身体、房间、同伴、工具和记忆摘要。每段 3,456 刻。原始 light 保留 awake、dim、near、truth、actor、mark、prob、blind、now、peer_prediction、opts 等。看到自己的果色须同时清醒、没有遮挡。truth 是左边实际果色，甲为 0，乙为 1。prob 是更新前给左乙的估计，睡着时的占位数仅用于存储。
- [第 9 刻回合表](results/glimpse/choices)每支每批 64 人，每人 576 回合。tick 为目标世界刻，block 从 0 开始。rhythm 的 0 和 1 分别表示 A、B。renew 指该回合实际使用了四次独立抽取。four 是四个预定时刻的摆放，exact 才保证都看到且没有额外揭开，same 再限定四眼相同。seen_after 表示新摆法在这一回合结束前被她看清过。alt_prob、alt_choice 只在 same 成立时解释。opts 六列依次为原决定、遮去同伴位置和位置历史、只去位置历史、两端各半及两个相反极端。−2 是已揭开，−1 是自由活动，0 向左，1 向右，2 睡觉，3 取篮中果。
- [固定背景](results/glimpse/panel)中 order 为 A 左甲、A 左乙、B 左甲、B 左乙。prob、frozen 都是左乙估计。block 为 −1 的是第 1109 天末。两个果色各半求给原摆法的平均概率。对照计算见 [glimpse_panel.py](glimpse_panel.py) 和 [glimpse_layers.py](glimpse_layers.py)。
- [逐人计分](results/glimpse/events_people.csv)、[判据](results/glimpse/gates.csv)、[实际条件差](results/glimpse/conditional.csv)、[同背景检验](results/glimpse/background.csv)、[身体](results/glimpse/health.csv)和[窗中位置](results/glimpse/window_paired.csv)按原邻里处理依赖。n 是经历数，births 是出生数，clusters 是邻里数。空白表示相应条件没有分母。改善量为正表示前者更有利，身体对照的 vs 列是主线减相应副本的原始差。时间标签 early 为前 48 天，late 为后 48 天。用前期拟合的观察者只在 late 解释其预测表现。
- [逐眼拆分](results/glimpse/layers_paired.csv)的 fixed 是同一人两份相反安排 B 减 A 的半和，reversal 是半差按原安排校正方向，drift 是固定部分相对起点的改变。[感觉迹](results/glimpse/trace_summary.csv)、[研究者参照](results/glimpse/reference.csv)、[等待反馈](results/glimpse/feedback.csv)及[相邻三刻](results/glimpse/triples.csv)给出补充统计。[个案索引](results/glimpse/examples.csv)保留选择说明、具体刻数、对照及个人标识。
