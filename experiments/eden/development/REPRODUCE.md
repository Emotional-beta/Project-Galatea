# 从同一处开始 001-D

[报告](README.md) · [先导前的主要方案](PROTOCOL.md) · [起点配置](baseline-001d-v1.json) · [文献](../../../研究资料/成长环境与学习迁移.md)

使用 Windows、Python 3.13.5、NumPy 2.3.4。以下脚本在 `experiments/eden/development` 目录执行。网页已内嵌数据，三维回放沿用 001-B 的 Three.js 与许可，不依赖本地服务。世界每次决策代表一秒，回放可调速。

## 核对与重建

```powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:PYTHONUTF8="1"
python -m unittest -v test_development
python verify_start.py --full
python results_table.py
python frequency.py --report
python lifetime.py --report
python choice_rules.py --report
python replica.py --report
python replay.py
python build.py
```

`verify_start.py` 核对配置、分组、两种童年都能长大的人数和受控实验的主要终点。默认重放第一个正式批次，加 `--full` 在临时目录重放全部八批并逐数组比较。建网页时 `replay.py` 重跑两批岛中展示的分支，先与整批原始记录对照，再选出五段[回放数据](results/stories.json)。`build.py` 仅从档案、模板和 001-B 渲染资源重建两个网页。

## 重跑模拟

以下命令会写回相应的结果文件。先导 12300 和 12200 不参与正式统计。主模拟按批独立，可在脚本名后指定种子分批运行。使用完整的 1,024 人批次和原下标重放个人记录。

```powershell
python orchard.py
python motion.py
python sensitivity.py
python frequency.py
Push-Location free
python free_life.py --pilot
python free_life.py --workers 6
python summarize_free.py
python bridge_record.py
python bridge.py
python -m unittest -v test_free test_bridge
Push-Location transfer
python live_transfer.py
python analyze_transfer.py
python -m unittest -v test_transfer
Pop-Location
Pop-Location
python lifetime.py
python choice_rules.py
python replica.py
```

最后执行上面的核对和重建命令。各批次的用途如下。相同种子在不同试验中复用，不应累加成独立出生人数。

| 种子 | 保存位置 | 作用 |
|---|---|---|
| 12201–12208 | [free](free/README.md)、[旁观预测](free/BRIDGE.md)、[交叉对照](free/transfer/README.md) | 原网络自由生活、只读提问、成年接管选色 |
| 12301–12308 | results 下的 orchard、probe、motion | 受控童年、预测器分析、恢复自主行动 |
| 12401–12408 | results 下的 probe | 独立不规则顺序，直接模拟预测器 |
| 12501–12508 | free/transfer 与 results 下的 lifetime | 自由生活交叉复验，自出生起介入的影响 |
| 12601–12608 | results 下的 frequency | 分离规则切换频率与偶然例外，直接模拟预测器 |
| 12701–12708 | results 下的 rules | 从出生起交叉比较预测器和选色规则 |
| 12801–12808 | results 下的 replica | 固定四分之一混合权重，每座岛用独立落空日程复验 |

12501 也用于比对两种实现是否得到相同的逐人死亡时刻。其 rules 文件只包含两个用于核对的条件，可用 `python -c "from choice_rules import run; run(12501,('half','soft_net'))"` 单独生成。

## 下轮从什么地方开始

从 [choice_rules.py](choice_rules.py) 新建原版和混合版。两个版本初始的世界、运动网络、动作随机数流逐岛配对。完整的复验核对会检查两个版本在八批随机日程下的成年状态和体力。保留的是初始条件，每个人都从头学习。

```python
from choice_rules import initialize
from free.free_life import develop, follow
from replica import schedules

seed = 131001
for variant in ("half", "mixed"):
    cohort = initialize(seed, variant).grow(256)
    growth = develop(cohort, schedules(seed)["scatter"])
    result = follow(cohort, "once")
    print(variant, growth["adult"].sum(), result["alive"].sum())
```

[随机日程](replica.py)每座岛先抽最后一次失效序号，取 18 至 23 的整数。零散条件再抽五个不相邻位置，成串条件安排两串各三次。每岛日程在两种算法间完全相同，是否有机会吃到那一颗取决于个人选择和存活。表格按所有出生者计算差值。固定日程与随机日程还使用不同出生批次。

## 预测器怎样学

[Reader](orchard.py) 的输入是同一种果子最近四次进食的结果，有回升记 1，无回升记 −1，未遇到的位置填 0。八个双曲正切隐藏单元接一个逻辑输出。每人各有 49 个可学习的参数，包含两层偏置。两种颜色的短记录各自独立，同一人的各色果子共用一套权重。权重逐人独立随机初始化，种子与身体、行为抽样分开。每次先算这颗补给的预测概率，再用体力变化给出的结果做一次交叉熵梯度下降，学习率 0.12。没有预训练、群体共享梯度、成长类型输入或固定的改色阈值。

主实验中，若两色预测值为 q0 和 q1，选第二色的概率为 `0.1 + 0.8 × sigmoid(5 × (q1 − q0))`。动作随机数在两种成长史和各成年条件之间逐次配对。未尝试过的果子以空记录输入，预测值随个人学到的参数变化。预测值表示网络自己的估计，未校准为现实成功率。改变斜率的对照列在 [sensitivity.csv](results/sensitivity.csv) 的 beta2 和 beta10。

### 控制摄入

第 256 秒后放下手中物，等到第 260 秒，胃里旧果消化完，体力至少 16 点才入组。身体沿用 [Eden](../env.py)，采样期把果子放到脚下，暂停更新运动网络。每轮先拿原有效色再拿另一色。每颗都经历拿一秒、吞一秒、等三秒。用消化那一秒前后的能量差学习。这里提供了进食节拍和观察时间。每轮恰好补回 10 点，末尾体力逐人等于开头。两个分支只有果子的作用顺序不同。

每 16 轮中，零散组有三次不相邻落空，成串组一次连着三轮。每段最后一次落空的位置相同，末八轮也完全相同。随后给两个新颜色开空白短记录。随机选其中一种，前六次间隔 10 秒都有效，第七次消化后马上比较。第一份有效到第七份之间的经历两组相同，落空与正常的分支相差 10 点体力。短记录和权重决定选色，能量不直接进入该预测器。

- [orchard.py](orchard.py) 每 8 秒选择一次，最多 24 次。体力耗尽停止。[汇总表](results/outcomes.csv) 的 paced 行按第七颗之后的自主选色统计。
- [motion.py](motion.py) 从同一时刻允许找果子，观察 256 秒。使用原来第 256 秒的运动权重与归因统计，清除配餐前尚待处理的动作和回想队列。两个分支在恢复行动时的身体、位置、胃和随机流完全相同。预测器只重新分配拿取两色的概率，总拿取机会不变。后续反馈由 001-B 的七次选择归因窗口自行推断。结果见 moving 行。与 paced 比较时，行动要求和时间长度都变了。
- [sensitivity.py](sensitivity.py) 在预测器副本上测量持续性，不改变主实验的身体。common 让两组在新的一对果子上经历同一段独立抽取的结果，第一色每轮有 52/64 的机会有效，另一色相反。safe 则持续给同一种新果成功反馈。miss 和 return 分别给定连续落空和落空后恢复的次数，和等长全成功对照比较。opposite 重放另一种童年的次序，own 重放原次序。shuffled 对两边使用同一份随机重排，separate 用未学过的同一初始网络，fixed_weights 仅在新果园冻结权重。half 只复用 001-C 的半衰估计配当前选色函数。irregular 另抽 8,192 套权重，零散仍有 12 次，成串改为长度 2、2、3、5 随机排序，间隔随机。所有这些结果都测改选概率。
- [frequency.py](frequency.py) 另用 8,192 个预测器。先安排 64 轮，两色各当主食 32 轮，轮换 3 或 15 次，每段至少两轮。例外条件在两种规则下各随机挑四轮互换当轮结果。另加八轮完全相同的正常经历再提问。[四组结果](results/frequency.csv)和[配对差](results/frequency-differences.csv)保留规则变化与观察结果变化的区别。

### 自由行动

[原装实验](free/README.md)和[权重交换](free/transfer/README.md)有各自完整的时间定义。原岛任务保留旧颜色。第 257–496 秒按吞下原有效色的次序只漏掉六次补给，另一色一直无效。第 497–560 秒全部恢复。成年后第一颗原有效色照常、失效一次或自此永久换色。第 816 秒结束。比较身体时两边都要活到成年。按出生评估生存时，保留所有早期死亡。

[lifetime.py](lifetime.py) 比较 half 全程沿用、adult 在第 257 秒开始旁观学习并于第 561 秒接管选色、birth 从出生参与选色。成人接管条件与交叉试验本人权重的逐人死亡、动作和终点核对。[choice_rules.py](choice_rules.py) 用另一批出生条件分开看预测与动作。half、neural、mixed 三组都等到体力低于 80、某持物动作至少三次与体力回升有关、且两色评分差超过 0.02 时，才给高分色九成的拿取权重，其余保留原动作网络的选择。评分依次用半衰记录、网络、半衰记录占 75% 的混合值。soft_half、soft_net 则始终用上面的连续概率分配颜色。比较两套规则同时改变了启用门槛、保留原网络意见的方式和抽样曲线。

## 索引与统计

[结果](results/)里的 NPZ 可用 NumPy 直接读。orchard 的 eligible 是出生编号掩码，原始起点、颜色和历史为完整 1,024 行。网络参数与成年选择按 `np.flatnonzero(eligible)` 顺序储存。motion 和 probe 的 ids 直接存岛号。scattered 和 runs 代表零散和成串。normal 表示照常，once 只坏一颗，reverse 此后永久换色。p 为改选概率，alt 为实际改选，when 为首次拿取相对秒数，0 表示没有拿到，alive 为终点存活。死亡后不再计选择。

[配对统计](results/effects.csv)中 interaction 为同岛先求每种成长史的落空减照常，再求成串减零散。survival 为相同成人条件下成串减零散。每人一票，差值乘 100，近似 95% 区间为均值加减 1.96 倍标准误。自由生活交叉试验在同一人两种身体间先平均，再逐批删除估计不确定性。各区间只针对该特定比较，额外探索比较没有多重校正。模拟区间不包括更换网络结构、身体或实验假设引起的不确定性。

