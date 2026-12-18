# 001-L 至 P ｜ 版本、训练和复现

[结论和回放](README.md) · [单人接续](START.md) · [默认配置](baseline-001p-v1.json) · [首批约定](PROTOCOL.md) · [新出生批次的比较](CONFIRM.md) · [降低消耗的追加实验](BALANCE_PROTOCOL.md)

## 直接运行最终版本

在本目录运行 `python resident.py`。默认继续 609 号稳定童年的第 31 天。三条童年的第一天与第 30 天存档、共享权重和 CPU 推理代码也收在 [Galatea-609.zip](results/Galatea-609.zip)。包内只需 NumPy，不需要训练环境。完整研究代码在本目录及相邻目录。

```python
from resident import resident
from daylife import Days
p = resident('stable', 'initial')
events = p.run(144)
p.save('one-day.npz')
q = Days.load('one-day.npz')
print(q.tick, q.ids, q.y.energy, q.belief)
```

每次选择占 600 秒。停止点是每次选择的边界。暂停中途的消化、跨天睡眠都可以接着结算。若要接入更细的动作，用 [K0/K1](../continuity/README.md) 的秒级时钟。第 30 天后的自然续跑维持最后的营养和树位。前一个月的两次换果不会按月重复。

## 哪些是先天设定，哪些由她学习

- **身体和动作。** [Days](daylife.py) 在 K1 第 24 小时接入。体力 36，上限 96，降至零结束。空手或持物都能进食，取食时允许另一只手持物。每四小时两树各补一颗，单树最多三颗。高补给加 28，低补给加 4。吃完两拍后结算，已吞下果子的效果不随换色改变。第 8 和 22 天换树位，第 15 天换篮位。参与者只能读到入口和后续体力变化。日常生活共 4,320 次选择，观察日从 08 时算起。
- **时间与运动。** K1 的动作直接提供移动反馈，以接入前重演和核对的方式累积四个方向的成功经验。只有走过所需方向，才能按格距规划已看见的果树。原版每段赶路一格，新版最多走八个合法相邻格，走到树下仍需下一拍选择是否吃。自由玩耍时每段保留一次 K1 选择，其余时间等待。两者的运动分辨率不同，觅食省时部分来自这个改动。
- **个人网络。** 每人继承 m、u、v 和近期持物历史。区域感知按手中物品区分。自由选择继续更新预测，原有动作偏好向中性值靠拢。习惯另在空手、持石头、持木块三种状态下记录行动相对等待的近期频率。初值为零，系数 0.012，乘 4.15 加入行动的对数几率。快速对照为 0.20。这个学习规则受 [Miller 等的习惯模型](https://pmc.ncbi.nlm.nih.gov/articles/PMC6548181/) 启发。它会放大早期动作中的随机差异。
- **营养网络。** [nutrition.py](nutrition.py) 训练 32 单元的 GRU，共 3,714 参数。每批 512 条 48 次进食的序列。每次试吃的对象随机，营养关系可反转，部分序列两种都有效。输入为两维入口特征、实际补给和间隔。预测下一次实际入口对应的补给，损失只计吃到的那种。800 次更新后用另 4,096 条序列，预测误差的均方根为 5.14 点，按上次实际补给预测为 6.54，个人均值为 8.54。[记录](results/fit.json)
- **个人能利用的先验。** 共享 GRU 在独立的饮食序列中练过如何用一次反馈推断另一种果子的效果。每个人初始预测都是 18 点。成年权重固定，只有当事人的食物消化后才更新自己的 32 维循环状态。个人从零学的 local 版，每种果一个初始权重为零的神经元，按自己的误差更新。两版都使用给定的行动选项与身体代价。共享经验不是这条生命独自积累的。
- **睡眠。** 睡压醒时向 1 接近，时间常数 16 小时，睡时向 0 接近，先用 4.2 小时，最终用 3.5 小时。睡着时仍会消耗、消化、重新决定是否继续睡。先比较纯睡压和昼夜相位，再在探索批上把相位后移两小时。相位来自环境时钟。人类睡眠的[双过程研究](https://pubmed.ncbi.nlm.nih.gov/26762182/)提供结构思路，参数是小院里的选择。
- **长时规划。** [tomorrow.py](tomorrow.py) 在简化的身体模型里按六天倒推，比较继续活动、睡觉和吃一颗果子的后续代价。用到体力过低或过高的二次代价、困倦时活动的代价、睡觉的机会成本与切换成本，每十分钟折扣 0.989。预想环境将后续典型份量设为 28，暂不计未来库存变化。网络学习不同睡压、相位、体力和清醒状态下各行动相对继续活动的差值。参考[策略蒸馏](https://arxiv.org/abs/1511.06295)压成 3 层 64 单元的网络，共 9,159 参数。部署时在六档补给量之间插值，以个人估计而非真实营养选择。未消化的预期计入可用储备，距离和手中事务另行折减。每一步都能改主意。半速代谢版重新倒推并训练，在另抽的 8,192 个网格状态上，与规划表的三项选择一致率 97.72%，比较用 28 点标准份。[训练结果](results/half-plan-fit.json)
- **工程取舍。** 两张规划表均用 4.2 小时的睡眠恢复时间常数，实际身体后来另测了 3.5 小时。规划表使用整数网格和理想化的食物供给，实际消化和运动由环境精细结算。共享网络预测并比较身体结果。手里有物时转去吃的代价为 0.10，仅在选定的保护版本里生效。该规则会把单纯拿着东西也视为在忙。取食过程与取食路程分开统计，参照 [Collier 等的取食成本实验](https://pubmed.ncbi.nlm.nih.gov/6514835/)。

## 硬件比较

先在同一环境、同一初始权重、相同小批量及相同更新次数下预热，再计三轮各十次前向、反传和 Adam 更新的中位耗时。含输入从主存传输和轮末设备同步。CPU 测 1、4、8 线程。计时权重丢弃，正式训练重新初始化，脚本读取对应的测速文件选更快的设备。

| 每次更新 | CPU 最快 | RTX 4060 Laptop | 正式训练 |
|---|---:|---:|---:|
| [个人营养推断](results/speed.json) | 40.29 ms | 3.27 ms | 800 次，4.38 秒 |
| [原消耗规划](results/plan-speed.json) | 20.53 ms | 6.58 ms | 3,500 次，37.10 秒 |
| [半消耗规划](results/half-plan-speed.json) | 13.77 ms | 5.47 ms | 3,500 次，30.09 秒 |

单人单步 GRU 含传输，CPU 最快 0.102 ms，GPU 0.431 ms。个人运行用 NumPy CPU，测过两张网络的输出与 PyTorch 对齐。两个共享网络的参数合计 51,492 字节。609 号每条路径的个人与场地数组约 1,722 字节，单人落盘约 10 KB，含状态和字段封装。CPU 重演个人一个月约 5.4 至 5.6 秒，不含渲染。[计时与大小](results/runtime.json)

## 再跑实验

运行时训练使用 Conda 的 AI_Experiment2，PyTorch 2.7.1+cu118 与 NumPy 2.1.2。模拟使用基础 Python 3.13.5 与 NumPy 2.3.4。以下命令从 days 目录运行，会更新同名研究结果。已有权重可直接跳过训练。先按 [K1](../continuity/README.md) 和 [P 的成长路径](../origin/README.md) 生成相应起点。K2–K5 与 M3 为独立研究。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$py="$HOME/.conda/envs/AI_Experiment2/python.exe"
& $py nutrition.py bench
& $py nutrition.py train
& $py tomorrow.py teacher
& $py tomorrow.py bench
& $py tomorrow.py train
& $py tomorrow.py teacher --half
& $py tomorrow.py bench --half
& $py tomorrow.py train --half

python run_days.py first
python run_days.py other
python run_days.py new gru private last
python run_days.py custom 12908 habit brief plan full table pure carry steady
python run_days.py custom 12307 habit brief
python run_days.py custom 12301 full steady
python run_days.py custom 15311 steady neutral gru carry full local simple gutless
python stats.py
python interventions.py
python final_probes.py
python recognition.py
python recognition.py --mode steady 12908 15311
python recognition.py --mode neutral 15311
python balance.py normal 12908 12301 15311
python balance.py options 12908 12301 15311
python balance.py time 12908 12301 15311
python -c "from balance import run_sweep;run_sweep([15311],[1.],['late','skip']);run_sweep([15311],[.5],['bothRest_late','bothRest_skip','bothPause_late','bothPause_skip']);run_sweep([12307],[.5],['bothPause','bothRest'])"
python balance_stats.py
python recognition.py --mode bothPause-b0500 15311 12307
python recognition.py --mode bothRest-b0500 15311 12307
python verify_balance.py
python -m unittest test_days -v
python book.py
python bundle.py
```

[短时计划](../foresight/BALANCE.md)和[长期计划](../foresight/LONG_BALANCE.md)从上述 day7 与 log 文件取样。第 7 天结束后分支，并核对分叉前现场。重训会因硬件和舍入差异产生不同的后续抽样结果，复核原报告请用所附权重。

## 如何读数据

- 每帧依次为人、石头、木块、红篮、蓝篮、动作、体力、睡压百分数、青果和金果库存、两棵树的位置、刚到账的补给、行动前两种补给估计、是否存活。手中位置为 −1。0 至 10 沿用 J，11、12 吃果，13 睡眠，14、15 前往果树，16 已终止。
- [早期模型](results/summary.csv)按每个版本、种子、童年给出结果。[配对比较](results/contrasts.csv)的非生存指标只比较共同幸存者。[代谢结果](results/metabolism.csv)用全体实际经历时间做分母，额外条件 late 每次补给随机延迟 0 至 180 分钟，skip 每次同时取消两色的概率为 25%，首批照常。[个人聚合区间](results/final-paired.csv)按每个出生身份汇总三条路径，用配对比例之差的线性化标准误计算近似 95% 区间。
- 12908 是探索批。12307 使用既有童年另取成年的独立抽签。15311 是从新出生种子复测的批次。主条件 steady 在 [CONFIRM](CONFIRM.md) 固定后跑，代谢与优先权属于追加研究。每个批次内部只有 256 个出生身份，兴奋程度或手持状态的多次观察按本人聚合。未针对全部追加比较作多重校正。
- regular、direct、adapt、both 依次表示原规划、加快赶路、按降耗重训、同时改两项。bothRest 另加快睡眠恢复，bothKeep 另加持物中断代价，bothPause 两项都加。b0500 是每十分钟消耗 0.5。研究脚本保留原始对照默认值，单人入口 resident.py 和运行包读取新版存档。
