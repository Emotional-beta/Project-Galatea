# 001-E ｜ 从同一座岛重来

[回报告](README.md) · [初始配置和校验值](baseline-001e-v1.json) · [实验前方案](PROTOCOL.md)

在此目录使用 Python 3.13.5、NumPy 2.3.4、PyTorch 2.9.0 CPU。离线页面使用 001-B 保存的 Three.js 和许可。主实验依赖 001-D 的八份 orchard 存档。文件缺失时，先按 [001-D 的复现说明](../development/REPRODUCE.md)运行 orchard.py。

## 使用保留的起点

在本目录运行以下代码。岛号沿用 001-D 从 0 开始的原始编号，数组内部只保留合格者。每次 trial 会更新传入的个人记忆，新分支应重新调用 make。

```python
from cohort import Start
from door_task import make, trial

batch = Start(12301)
i = (batch.index == 170).nonzero()[0].item()
for v in ("tied", "same", "middle"):
    for arm in (0, 1):
        q, track = trial(batch, make(batch, v, arm), "once")
        print(v, arm, q[i], track[i, 7], track[i, -1])
```

arm 取 0 表示零散，1 表示成串。tied 沿用 001-D 参数，same 用第三组同规律经验，middle 用见过长故障的版本。q 两列为第八次选门前预测 A、B 打开的概率。track 每轮四列依次为是否走 B、门是否打开、剩余体力和是否存活。死亡之后的填充行全零。

## 全量运行顺序

下面命令会覆盖 001-E 对应结果。并行任务按岛批和训练条件分配，每个进程将 PyTorch 设为单线程。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python cohort.py
python door_task.py --retrain --jobs 6
python followup.py
python door_task.py --groups middle
python two_cues.py
python autonomy.py
python replay_cost.py
python door_stats.py
python build.py
python -m unittest -v
python verify_start.py
```

仅重建页面需要运行 build.py。仅验证保存的第三组个人记忆需要运行 verify_start.py。它重放两个队列、每人两种童年、四种练习、A 只卡一次的每一次操作，逐人核对预测、行动、体力、死亡时间和校验人数。replay_cost.py 会重新训练主实验的三种关系，逐份核对保存的网络参数。

## 计算约定

- 初始配置记录参数与校验值。实际生成规则在 cohort.py、pairing.py、learn.py、room.py 和 door_task.py。第 260 秒前沿用 001-D 的身体，配餐末体力与入场相同。动作练习在与正式通道分开的练习门，成功后把学会的动作带过去。配对练习是有补给的观察序列，按第一种果子的消化前后体力、用正确动作试一扇门时的位移生成。练习没有计入正式试门的生存时间。
- 第一、二组使用 001-D 的 49 参数 Reader。第三组把第一种果子体力变化的序列编码为 ±1。宽 3 的六个可学习卷积核经过 tanh 后做时间平均。接上所选门的四次记录，经过八个 tanh 单元和 sigmoid 输出。两条线索实验使用同一组卷积核分别读两个通道。门最近一次在右，左侧缺项补 0。每个人有独自的参数和优化器状态。
- 每段练习从第二次开门起，用过去记录预测下一次是否打开，共 16 × 63 个预测。以 Adam、学习率 0.045 对个人全部记录做 100 轮二元交叉熵更新。程序合并相同的三次窗口和相同门历史，按出现次数加权，等价于逐个窗口计算损失。没有训练过的第三组使用相同网络的初始参数。正式阶段保留果园特征，门历史从空白开始。第一次尝试某扇门之前预测为 0.5，第一次只记录，后续用学习率 0.12 逐次更新隐藏层和输出层。
- 所有组选择 B 的概率都是 0.1 + 0.8 × sigmoid(5 × (预测 B − 预测 A))。每人每轮有自己的随机数，配对条件沿用同一个数。前七次行动受控，之后自主选择。试门只观察选中的门。两种未来在第八次选门前不可区分。normal 指 A 始终开，once 指 A 仅第七次关，reverse 指第七次及以后 A 关且 B 开。前两种未来 B 关。
- 主要比较先按人算两种童年对一次意外的反应之差。均值和样本标准误乘 1.96 得到近似 95% 区间，统计单位是独立岛。CSV 中的 gap、lo、hi 单位为百分点。表格先算后舍入。按实际动作计算的结果另存为 draw_gap。补充试验是观察到主结果后增加的探索，区间没有作多重比较校正。
- life.csv 的等待从第七次结束起算，到第一个补给到账的回合结束。24 轮内始终没吃到或死亡按 192 秒封顶。autonomy.csv 按先前 B 是否能开分别算，最多 31 次能否等到自主第七次尝试 A，只有够撑过这次失败的人才有下一次选择。both 为两个童年都符合的人数，all_entrants_gap 把每个未达门槛的分支反应计作零。
- practice.csv 的 B1、B2 在固定路径 A 连开六次、卡一次、再去 B 连续失败一至两次后测量。前四段练习修改的版本中，middle 为中间连续关 12 次，begin 为开头连续关 12 次，early3 为每 16 次开头关三次，shuffle 为独立打乱，shut 为始终关。rotate 将每段门记录随机循环平移，mixed 在平移后把前四扇改为始终关。short 只练前四段，erased 按段独立打乱果园记录。returns.csv 仅计两版本都连选两次 B 且仍在场的人。

## 文件

results 下 start 保存复验出生与童年状态，memory 为正式果园前的个人权重，doors 保留两种童年、三种未来的每一轮。cost、cues、free 是补充试验。汇总表见 [effects](results/effects.csv)、[life](results/life.csv)、[practice](results/practice.csv)、[cues](results/cues.csv)、[autonomy](results/autonomy.csv)、[replay](results/replay.csv)。
