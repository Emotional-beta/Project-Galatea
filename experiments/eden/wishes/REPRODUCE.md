# 从第 45 天继续

在本目录运行。Python 3.13、NumPy 2.3.4，CPU 多进程。此次沿用已有神经网络，自由活动用 NumPy 单步更新，路径搜索走 CPU，没有启动显卡训练。

```powershell
python continue_life.py
python continue_life.py --arm replay --steps 12
python continue_life.py --version original
python continue_life.py --version value --seed 12307 --id 244 --steps 144 --save day45.npz
python continue_life.py --load day45.npz --steps 24
```

默认是 12301 批 609 号稳定童年的记忆版。244 号在 12307 批。一个时段为十分钟，生活日从 08:00 到次日 08:00。单人接续只在提供新文件名时保存。三种版本和上次的 001-P 存档均保留。

| 版本 | 第 44 天末 | 读取类 |
|---|---|---|
| original，原版 | natural/results/end-童年-批次.npz | daylife.Days |
| memory，记忆版 | results/end-童年-批次.npz | wish.Wish |
| value，旧网络判断是否采纳 | results/next-童年-批次.npz | neural.Neural |

童年为 stable、replay、change。记忆版含 12908、15311 与 609 号。估值版含 12908、15311、12307。原版均有。个人状态、随机序列所需身份与时刻、预计消化、进行中的计划和路线均随人保存。共用网络和代码仍由本仓库相邻目录提供。[001-P 的存档与运行说明](../days/REPRODUCE.md)

## 复现实验

使用已有 [001-P](../days/results/) 的 end-bothPause-b0500 存档和共享权重。在本目录依次运行，研究脚本会重建同名结果。只有实验用分支读写本轮的 results 和 natural/results。

```powershell
python natural/simulate.py
python natural/analyze.py
python natural/memory.py
python natural/places.py
python run_wishes.py
python analyze.py
python neural.py
python sensitivity.py
python restore.py
python album.py
python -m unittest test_wish
```

- [原版](natural/README.md)的两项检验只在观察者侧提名。换位前保留共同经历。无干预分支的第一周与新版本逐帧核对。估值试验的追加批次由 neural.py 准备。
- [记忆版](wish.py)记录每次自由活动前后的人和两个物件位置以及动作。用最近 256 次亲身经历按动作和是否持物预测最常见变化。沿用 [K 的搜索](../foresight/return_probe.py)，最长找 12 步，优先在最短预测路线上试。看得见自己的位置、物件、移动方向和手能触及的范围。若操作并列，现场按原小院规则抽取。每次思考耗时十分钟。空手时才可能发起。执行期的动作写入经历、预测记录和移动经验，原来的小院选择网络在普通玩耍时更新。每个生活日由批次、身份、日期派生独立的回想随机序列，与吃睡、玩耍的随机序列分离。
- 记忆版和估值版都有持续进行的生理判断。由计划选定的动作绕过普通动作抽样。[估值版](neural.py)还把计划动作按 [小院原有更新](../purpose/yard.py)写回感官和估值网络。因而跨版本的发起次数还受后续经历影响。测试以原版逐步动作为参照，核对全部十种动作的执行、感官历史和权重更新。两种新版本都检查了进行中抽出单人并存取后逐帧一致。
- [强度检验](sensitivity.py)对四个二元感觉事件的 16 种完整排列逐一求相对中性值的输出，以均方根衡量反应强度。统一强度只缩放想象时的偏离量。三档取首批两组第 37 天末合并中位数、稳定组中位数和后者的两倍。反向分支只翻转偏离量的符号。原来随手玩时的判断不变。
- [移走物品](restore.py)在首个成功计划的下一时段开始前移动，直接同步物件来源，不给她记一次亲手操作。两个分支均与该时刻之前的原记录逐帧核对。只分叉第一次计划就成功、之后还有完整 144 个时段的路径。
- 每批按出生身份合并三种童年，按人有放回抽样 5,000 次，取配对差的 2.5% 和 97.5% 分位。合并两批时身份由批次与岛号共同确定。追加试验单独解释。

## 文件与读数

results/entry 为第 37 天末。own、flat、incidental、barrier、foil 分别为记忆版、不同结果等概率、只记随手玩出的结果、目标格禁入、等长替代目标。net1、net3、net10 的时间代价分别为每步 0.001、0.003、0.010。日志中的 trace 为 [daylife.py](../days/daylife.py) 的 16 列，每行是这一时段结束后的状态。notes 依次是活动标记、当前目标、候选、预计总步数、等长备选、抽签数或神经估值偏离量、代价翻倍是否仍采纳。未计算的值用 −1。估值版对低于最低开销的候选直接跳过路线搜索。标记 0 到 5 依次为日常、发起、行动、重想、达成、放弃。目标编号 0 至 24 为石头、25 至 49 为木块，除以 25 的余数是从左上角按行计的格子编号。

[主表](results/paths.csv)中 t 是从第 38 天 08:00 起第一次发起的时段，goal 与 foil 记录目标。achieve、natural 按六小时内出现过该结果计。firsthit 只计第一次计划本身，可跨越六小时。match 为等长对照，ownA 和 foilA 看原目标，ownB 和 foilB 看替代目标。entered 和 pushed 分别为原计划走入目标格及受阻后以推送达。busy 包括思考。汇总表 seed 为 0 表示合并。
