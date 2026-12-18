# 001-J ｜ 复现与接续

[实验报告](README.md) · [配置](baseline-001j-v1.json) · [主实验方案](PROTOCOL.md) · [童年存档来源](../childhood/REPRODUCE.md)

## 从自然生活继续

在本目录使用 Python 3.13.5、NumPy 2.3.4。旋钮实验另沿用 001-I 的 PyTorch 等依赖。示例从第 12 小时、第三餐前接续。改变和配餐组分别用 change 和 replay。

```python
from yard import Yard
p = Yard.resume(12301, "stable")
i = 609
print(p.at[i], p.energy[i], p.pos[i], p.obj[i], p.bin[i])
trace = p.run(12301, 1440, 1920)
print(trace[i].shape)   # 460 次决定，每次 9 项
```

每个 end 文件含一批 1,024 人，保留个人权重、局部历史、位置、手上及地面物体、篮子、时钟、能量和已吃餐数。每段用种子、起始刻度确定抽签，续跑沿用每 480 刻一段的边界。若从初始时刻重放，用 Yard(seed, arm) 依次运行 [0,480)、[480,960)、[960,1440)。单次改成一整段会换随机序列。分支只用于比较，下一轮可继承自然路径。追加的物品记忆版可用 touch.Touch 从童年重新跑前四小时，未存为 12 小时终点。

## 全部重跑

在 PowerShell 下从本目录执行，输出会重写同名文件。若缺少上游 child 存档，先按 001-I 说明运行 grow.py。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python yard.py
python probe.py
python summarize_j.py
python identity.py
python touch.py
python repeat_touch.py
python imagine.py
python -m unittest -v
python make_view.py
```

- yard.py 继承童年结束时的个人参数 m 的后五行、u、v，体力 60 和时钟 9,600 秒。新场地局部历史清空。每 30 秒一次决定，每 10 分钟消耗 1 体力，每餐补 24。第 480、960 刻开始用餐，各暂停 20 刻。体力和时间不参与本轮选动作。没有饭前饥饿驱动、餐中遗忘或主动决定饭点。
- 5 × 5 格按行从零编号。能上下左右走一格，空手能拿同格或相邻最近物品，能推同格物品，持有时可原地放下。物品落在 2 或 7 会滑到 12。浅水 20 至 24 可行走。两种物品运动规律相同。
- 决策按一步操作涉及的区域读取最近四次感知。红篮、蓝篮、浅水、坡道、其他区域各有历史。学习预测物体是否移动或换手，动作偏好继承童年估值，活动后向固定中性值 0.5 更新。无入篮、好奇或完成任务的奖励。随机组休息概率 0.5，合法动作等概率，换篮时路线不变，分析直接互换颜色标签。
- yard 文件中 before、after、last 是原路径三段，swapped 是交换篮子后的第二段。第 3 维依次是人、石头、木块、红篮、蓝篮位置，动作、物品编号、是否滑坡、物品位置是否改变。手中位置为 −1。动作 0–3 为左、右、上、下，4 放，5–8 推，9 拿，10 休息。物品 0 石头，1 木块，只在操作时解释。回放按时钟补上用餐帧。
- probe.py 先复核首段与原记录逐项一致，再在中心放人，候选物在手，另一件放格 1。观察 120 次决定。guide 仅在持物时把朝向目标或在目标处放下的动作权重乘五。identity.py 用相同抽签替换手中物品，比较首次放下为止的动作。
- summarize_j.py 输出 actions、outcome、paired、batches。old 和 swap 看整段 460 次，short 看前 40 次，free 与 guide 看中心起点 120 次，后缀 1 表示换位。follow 是原色，opposite 是另一色，missing 为未再入篮。shuffled 按物品、人物位置、红篮位置、是否持有该物分层计算打乱颜色的期望。closer 只指自然路径餐后第一次非休息动作是否接近旧地点。配对色彩与地点效应分别为两路带符号命中分数的半和与半差，原色 +1，另一色 −1，未入篮 0。区间为均值加减 1.96 个标准误。
- touch.py 单独将区域历史按持物状态拆分，替代分支反转等距取物抽签以匹配物理位置。repeat_touch.py 使用原童年和三个新成年随机流，比较中心换位后原物品与替代物。fresh.csv 的 hit、specific、any 分别比较原色命中率、原色减另一色、任一篮命中率，以百分点表示。按入选记录加权，用每人的分子减总体比率乘个人入选次数计算聚类标准误。各组分别统计。
- imagine.py 独立运行，[设计和结果](IMAGINE.md)。
