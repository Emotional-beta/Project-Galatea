# PM02 复现与数据索引

在项目根目录使用 Python 3.13.5、NumPy 2.3.4。复用 001-P 第 30 天、001-Q 原版第 44 天存档、diet 与 half-future 权重。原项目的 [SHA256SUMS](../../eden/days/baseline/SHA256SUMS) 用于核对输入。所有结果只写入本目录的 results。下面的正式运行会覆盖对应的同名表。

## 阅读已有结果

[主报告](README.md)给出判断。[机制详表](EVIDENCE.md)列出区间和干预，[预测检验](PREDICTION.md)讨论简单对照和跨期预测。每项先在 12908 小样试跑。原方案后追加的各节单独写明在设计时已知哪些结果。

| 问题 | 事先约定或追加约定 | 脚本 | 主要数据 |
|---|---|---|---|
| 四次后还能读到什么 | [主方案](PROTOCOL.md) | [overwrite.py](overwrite.py) | [effects](results/effects.csv)、[individual](results/individual.csv) |
| 哪些权重影响新学习 | [机制](EXTENSION.md) | [latent.py](latent.py) | [latent](results/latent.csv) |
| 重复、乱序与等待 | [后续经历](EXTENSION.md) | [retention.py](retention.py) | [retention](results/retention.csv)、[schedules](results/schedules.json) |
| 旧事件最后一次更新 | [交叉与自然干预](LAST_READ.md) | [last_read.py](last_read.py) | [cross](results/cross.csv)、[last_read](results/last_read.csv) |
| 不同顺序是否普遍有差异 | [穷举](ROBUSTNESS.md) | [orders.py](orders.py) | [orders](results/orders.csv)、[pairs](results/pairs.csv) |
| 是预测误差还是估值回归 | [反馈开关和坡道](FEEDBACK.md) | [feedback.py](feedback.py) | [feedback](results/feedback.csv) |
| 规律反转后学得更好吗 | [反转](REVERSAL.md) | [reversal.py](reversal.py) | [reversal](results/reversal.csv)、[curves](results/curves.csv)、[个人](results/reversal_person.csv) |
| 只看行为能认出来吗 | [轨迹似然](OBSERVATION.md) | [observer.py](observer.py) | [observer](results/observer.csv)、[个人](results/observer_person.csv) |
| 查表能否预测得更准 | [相同输入](OBSERVATION.md) | [fair.py](fair.py) | [fair](results/fair.csv) |
| 换到两周后能预测什么 | [时间留出](TRANSFER.md) | [transfer.py](transfer.py) | [transfer](results/transfer.csv)、[predictions](results/predictions.csv) |
| 是否只预测反应强度 | [强度对照](STRENGTH.md) | [strength.py](strength.py) | [strength](results/strength.csv)、[norms](results/norms.json) |

## 复现实验

先运行主试验的小样本。正式计算按顺序依次运行，每个脚本只用一个进程，底层数值库设置为单线程。重复覆盖、轨迹辨识耗时较长。只需复核已有结果时直接运行最后一条 verify 命令即可。

~~~powershell
$pm = 'experiments/person_memory/pm02'
python -B "$pm/overwrite.py" --pilot
python -B "$pm/overwrite.py"
python -B "$pm/latent.py"
python -B "$pm/retention.py"
python -B "$pm/last_read.py"
python -B "$pm/orders.py"
python -B "$pm/feedback.py"
python -B "$pm/reversal.py"
python -B "$pm/observer.py"
python -B "$pm/fair.py"
python -B "$pm/transfer.py"
python -B "$pm/strength.py"
python -B "$pm/figures.py"
python -B "$pm/verify.py"
~~~

[common.py](common.py) 负责核对载入、控制经历和按身份抽样。[kernel.py](kernel.py) 计算正常动作概率并选取原版动作的抽签区间。[replay.py](replay.py) 提供操作前的记录、动作输入与结果对齐，fair 在对应历史基准表存在时核对共用指标。[figures.py](figures.py) 从均值生成三个 SVG。原存储比较已暂停，以上流程只复现记忆研究。

## 数据约定

- seed 是批次。每批每人三条童年，按 stable、replay、change 排列。mean、lo、hi 为按身份合并的均值与 95% 百分位区间，median、p95、max 也是身份平均后的分位与极值。above_001、above_01 为超过 0.001、0.01 的比例。原表所有概率和距离用小数。
- effects 中 wood 和 stone 分别为木块主试验和石头复测。no_pick 只撤回空手拾起那一步的网络更新，wait 改变等待次序。home、other_hand、other_site、both 为原题、换手、换区和两者都换。learn_M、learn_R、learn_mix 的 avg 是后续 8 次均值；choice 字段已扣除冻结网络，raw_choice 为当时直接差异。only_m、only_u、only_v 只留指定字段的历史差异，步数 0 为即刻，8 为后续均值。
- observer 的 accuracy 是已知两个候选模型、隐去随机数时最优辨识率的估计，hard_hit 是按本次样本直接作答的命中率。reversal 的 early 是已收到 1–8 次新反馈，start 是尚未收到，late 为 9–23 次。initial_high、initial_low 表示第一阶段变化概率。advantage_B 为 A 的损失减 B 的损失，extra_gain_B 为 B 的更新获益减 A 的更新获益。
- cross、feedback 的 projection 是按整批向量内积定义的投影，读 mean。分母固定为这批人的平均平方长度，其他分位和区间不解释为比例估计的不确定性。
- transfer 的 G、H、S、HS、HV 含义见[时间留出](TRANSFER.md)。预测改善由均方误差计算，区间直接对身份配对的误差差值抽样。各脚本的 --pilot 不写正式结果。
