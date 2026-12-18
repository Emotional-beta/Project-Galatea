# 伊甸园 001-A 的复现与数据说明

[实验结论](README.md) · [测量约定](PROTOCOL.md) · [单次生命学习文献](../../研究资料/伊甸园单次生命学习札记.md)

本次环境为 Windows、Python 3.13.5、NumPy 2.3.4、PyTorch 2.9.0+cpu，处理器为 i9-13900H。以下 PowerShell 命令在仓库根目录开始。仅运行 B、表格和随机对照需要 NumPy。A、C 和全套测试还需要 PyTorch。打开离线 HTML 无需 Python。

## 快速验证

三份预训练权重与逐个体记录已随实验保存。回放只读取归档，按种子重新模拟，比较每个世界的全部已存字段及曲线。归档内是观测指标和群体曲线，单独保存了世界编号 0 的两条逐步日志。

```powershell
Set-Location experiments/eden
python -m unittest discover -v
python verify.py main
python verify.py
```

单独重跑建议条件，输出到仓库的临时目录，参数依次写在名称中。第一个下标 0 对应示例个体。

```powershell
python run.py growth --only B_d3_g60_e60_f0_r0_t512_n10 --example 0 --out ../../.scratch/eden/demo
```

## 重新生成全部材料

在 `experiments/eden` 下执行。已有权重时可直接使用。需要重新训练时，以下三条命令会覆盖同名检查点和训练日志。

```powershell
python ac.py --seed 1701 --name ac
python ac.py --seed 1702 --name ac2
python ac.py --seed 1703 --name ac3
```

用现有权重重新模拟并生成结果。每组的默认样本数为 1,024。主样本与复测样本分开保存在 `results/raw` 和 `results/replica`。也可以先用 `python -m zipfile -e results/lives.zip results` 取回这些输入，直接从 `python summarize.py` 开始。

```powershell
foreach ($suite in 'main','growth','pretrain','transfer','sensing','replication','mechanism','timing','short') {
    python run.py $suite
    if ($LASTEXITCODE -ne 0) { throw $suite }
}
python summarize.py
python first_bite.py
python dashboard.py
python verify.py
```

重跑训练时，浮点运算、底层库和并行计算环境可能影响后续采样。随附检查点用于隔离这种差异。整组运行时生命索引与批大小共同确定随机序列，复核单个编号请保持原来的批大小。更改种子或批大小作独立探索时请指定不同的 `--out`。

## 批量计时

可选运行 `python benchmark.py`。在相同进程中依次预热五种策略，然后每轮打乱顺序，测量三次，每批 1,024 个世界、延迟 3 步、前 120 步代谢减半。计时从构建一批世界开始，到模拟和指标收集结束，含 A/C 权重载入，排除落盘与结果校验。以每人实际走过的步数之和除以批耗时，死亡后的空行不计步。本次 NumPy 设置 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`，PyTorch 为 2 线程。主要用于比较当前实现，系统负载会影响结果。

## 每组对应什么问题

| 运行组 | 格数 | 内容 |
|---|---:|---|
| main | 42 | B、冻结、无资格迹、表格、在线策略梯度、随机、固定节律，三种延迟和两种出生代谢 |
| pretrain | 36 | A 和 C，三套共享检查点，三种延迟，两种出生代谢 |
| growth | 28 | 改初始储备、减半代谢时长或早期消化速度 |
| transfer | 18 | 第 256 步后交换映射、降低营养、延长观察 |
| sensing | 24 | 保留连续能量与上一动作，前馈和循环网络各自配冻结组 |
| replication | 25 | 新随机种子复测主结果和部分探索结果 |
| mechanism | 34 | 出生时互换食物，分时停止更新，更改探索比例、初始化幅度或观察时长 |
| timing | 24 | 每次吞咽的消化所需时间在中心延迟上下 3 步内均匀抽取 |
| short | 25 | 补齐前 60 步代谢减半的图表对照，B 的两格已在 growth 运行 |

主问题与测量标准在先导实验后、正式测量前确定。连续体感、交换后追踪原先达标者、第一口配对、消化时间波动、冻结时点、初始化与探索比例均为追加分析。复测使用另一个随机样本，按原设计不能把所有变体当作独立重复。

## 模型与已知先验

- [B](neural.py) 对六种状态用独热编码，网络为 6 → 16 tanh → 5，无偏置。两层权重独立随机初始化，标准差分别为 0.25、0.001。每个生命的 176 个 float32 权重为 704 字节，在线资格迹另需 704 字节。这个计数不含环境、临时缓冲和运行时对象。小幅初始化意味着最初对五个动作的估值接近。饥饿时等待会有负反馈，未尝试的动作可能因此显得更有吸引力，见 [Sutton 与 Barto 第 2.6 节](https://s3-us-west-1.amazonaws.com/udacity-dlnfd/suttonbookdraft2018jan1.pdf#page=44)。
- 以 40% 概率随机选五个动作之一，其余时候选估值最高者，平手均分。用 [Expected Sarsa 的下一步期望](https://hadovanhasselt.com/wp-content/uploads/2015/12/a_theoretical_and_empirical_analysis_of_expected_sarsa.pdf)和[累积资格迹](https://web.stanford.edu/class/psych209/Readings/SuttonBartoRL.pdf#page=270)做半梯度更新。迹每步乘以 0.95 × 0.97，再加上当前动作估值的梯度。终止步的未来价值为零。每步即时更新，无跨生命梯度或回放。B 的学习率 0.01，[表格组](tabular.py)为 0.03，后者从全零起步，有 30 个动作价值和 30 个迹。比较的是两套实现。
- [循环对照](continuous.py)用 9 维观测直接输入 16 单元 Elman 网络，近似反传最近三步，资格迹另行累积。对应的 plain 关闭循环连接。两者直接读体感，没有 B 的低于目标或达到目标分组。[在线策略梯度](online.py)用 16 单元 tanh 策略与线性价值函数，探索 10%，学习率 0.08 与 0.04，折扣 0.97、λ 为 0.9。
- [A 与 C](ac.py)使用 32 单元 GRU。输入 9 维观测与上一时刻的奖励，未使用世界里的营养标签。网络有 4,422 个共享参数。预训练采用 [PPO](https://arxiv.org/abs/1707.06347) 和[广义优势估计](https://arxiv.org/abs/1506.02438)，固定延迟 3、正常代谢，每批 128 个世界、128 步上限，共 400 批。训练种子 1701、1702、1703 有效交互步数分别为 6,543,646、6,546,078、6,540,574。A 在个体一生只更新循环状态，C 还更新每人独立的 198 个残差读出参数，策略和价值步长 0.035 与 0.08。A/C、A2/C2、A3/C3 对应三套权重。
- 表格先导种子 172、429，B 先导种子 514，连续输入检查种子 513，其他参数探索用 713。先导用于挑选可工作的配置。主样本种子 20261218，复测种子 28122026。机体、初始化、策略采样、消化波动各用独立随机流。测试中同一批不同编号之间没有通信。

## 文件和统计口径

- [summary.csv](results/summary.csv) 每行一个条件。文件名中的 d、g、e、f、r、t、n 分别指消化延迟、代谢减半时长、初始能量、即时消化期、映射交换前步数、观察上限、单份营养。CSV 中样本数为 n，单份营养为 nutrition。mirror 是出生时交换营养，freeze_at 为停止更新的步数，jitter 为延迟浮动半径。eps20、eps00 使探索比例降至 20%、0%，scale10、scale100 将读出初值标准差调到 0.01、0.1。
- 存活率区间为 95% Wilson 区间。[effects.csv](results/effects.csv) 使用同一批的配对生命，左组减右组。对世界编号作 20,000 次配对自助抽样，按差值 −1、0、1 三类计数作等价多项式抽样，取 2.5% 和 97.5% 分位数。差值和区间乘 100 得百分点。区间体现固定训练权重下的抽样变化，不覆盖训练起点间差异或试过多个设置带来的选择效应。
- [lives.zip](results/lives.zip) 中每格各有一份逐个体 NPZ 和一份随时间的 CSV。death 为 0 表示活到观察上限，事件时间 0 表示该事件未发生。时间从 1 开始。gains 统计发生补给的步数，同一步有多份同时消化时能量累加。early 指 129～256 步，late 指最后 128 步。晚期有效摄入比例只在存活且有吞咽者中先逐人计算再平均，能量偏差取存活者与 80 的平均绝对距离。
- [first_bite.csv](results/first_bite.csv) 和 [preferences.csv](results/preferences.csv) 使用主设定的配对世界。前者在第一次有效吞咽动作的预定反馈时点读取策略，最晚到第 119 步，分母 observed。后者在指定时刻读取策略，pref 是拿取概率差，gulp 是吞咽概率差，均按有营养物体减另一种计算。两次读数都把体感设为 40，上一动作设为等待。不会把后果送回个体。
- [reversal.csv](results/reversal.csv) 的分母为交换前存活且在第 129～256 步达到挑选标准的所有个体。未交换对照沿用原始食物映射，计算有多少人转向原先无营养的物体。
- 编号 0 逐步日志中的 hand 为 −1、0、1，对应空手、持甲、持乙。action 为 0 到 4，对应拿甲、拿乙、吞咽、放下、等候。food 表示本世界哪一件有营养。nutritious 表示该步吞下了有效物体，gain 表示该步消化带来补给。
