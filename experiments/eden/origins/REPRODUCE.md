# 002-G　复现与第 227 天

原始记录见 [002 分包索引](../DATA-002.md#origins)。将 `origins-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/origins/results/` 下的批量文件。

[报告](README.md) · [主实验约定](PROTOCOL.md) · [追加检验](CHAIN_PROTOCOL.md) · [参数](config.json) · [带花况记忆继续](CONTINUE.md)

在 Windows 的 Python 3.13、NumPy 2.3.4、Numba 0.62.1 下运行。出生阶段沿用 PyTorch 2.9.0 CPU。主实验和推演使用 CPU，多进程按批次和童年分工。原三批和以往复测由 [002-F 第 114 天原位存档](../meadow/REPRODUCE.md) 提供。独立批 26707、26817 从出生开始。不要把换位档或给定开花目标的测验线接回日常。

### 只看，或者接着过一天

直接打开[六天记忆](results/伊甸园-002G.html)或[旧花圃](results/伊甸园-002G-花圃.html)。两页均可断网使用。下例在本目录运行。609 号三个童年版本分别用 stable、replay、change。

~~~python
from world import Grove, DAY, RAW, key
p = Grove.load(RAW / ('end226-' + key(12301, 'stable')))
assert p.tick == 226 * DAY and p.width == 77
events = p.run(DAY)
assert p.tick == 227 * DAY and p.alive.all()
# p.save(RAW / 'end227-stable-12301.npz')
~~~

Grove 包含普通感官学习、六天动作记录、可见线索和长期统计。若需接续追加分支，用 [ChainGrove.resume](CONTINUE.md) 额外加载同一身份的细粒度观察和转移计数。研究者用的完整轨迹与个体运行时的记忆分开存放。

**回放人物也有独立的合并档。** [八份存档](results/people)含 283、609、4、682、74、3 号，609 号三种童年各一份。每份约 22 KB，包含可继续运行的个人与所在世界。以下代码只读一份档案即可接上两种记忆。[保存与恢复核对](results/people.csv)

~~~python
from continue_chain import ChainGrove, DAY
p = ChainGrove.load('results/people/day226-12908-283-replay.npz')
assert p.ids.tolist() == [283]
next_day = p.run(DAY)
~~~

### 从头复算

从项目根目录逐行运行。各脚本使用独立进程，重新执行会写回各自实验的结果。最前面几步计算量较大，已有对应文件时可跳过。运行新生批时需保留仓库原有的 001 和 002-A 至 F 代码及其前置数据。

~~~powershell
python -B experiments/eden/days/baseline/verify.py
Set-Location -LiteralPath experiments/eden/origins
python -B birth.py
python -B world.py
python -B check_life.py
python -B life_overview.py
python -B minds.py
python -B evidence.py
python -B exchange.py
python -B yoked.py
python -B bed.py
python -B transfer.py
python -B action_summary.py
python -B holdout.py
python -B chain.py
python -B chain_summary.py
python -B alternatives.py
python -B continue_chain.py
python -B people.py
python -B -m unittest test_learning
python -B replay.py
python -B bed_replay.py
~~~

- [birth.py](birth.py) 只写入 [26707 前史](results/birth)，[holdout.py](holdout.py) 生成独立的 [26817 前史、主线和旧花逐项结果](results/holdout)。后者只用于追加分支复验。单独复算 609 号可运行 `python -B world.py 12301` 和 `python -B check_life.py 12301`。全量统计和回放需要其余批次。
- [world.py](world.py) 写入 [身体与主线](results/life)。每四周一段，part1 至 part4 分别由 115、143、171、199 日开始。每段 4,032 刻，文件名后缀按童年与批次组成。end142、end170、end198、end226 是可续存档。每个实验日从 08:00 开始，slot 为 0 到 143。事件发生时间按刻初标示，操作用时十分钟，状态轨迹取刻末。旧花圃天气从第 87 天起连续计时。
- 每份分段文件的 ids、layout、start、trace、note、state 与 [002-F](../meadow/REPRODUCE.md) 相同，initial_state 是段初园况。sight 为当日该园首次清醒见到的刻号，first_touch 再按活动分列。−1 表示没有。visible 依次为飞絮、旧花、野花，2 为未知。只有 sight 非负的记录能用来评价当天预测。finger 是每天开始时的旧动作反馈。release、delay、gust、wild 保存环境机制和各园实况，供实验端重放。
- [recall.py](recall.py) 的输入顺序为花圃、水轮、风铃、卵石、飞絮、旧花、野花。一天内的四项动作按是否发生记录。每个园保留六天，每天有七个一项候选与二十一个两项候选，另有无条件预测，共 169 种。各取值组合用 Beta(1,1) 初值，各自统计见到花和没有花的次数。预报按累计对数似然换算成权重再求均值。每次只将一个已执行的动作改为未做，保留同日其他输入，最高降幅写入 drop。pick 的编码为四乘以“相隔日期数减一”再加零起算的活动编号。forecast、drop、pick 的末轴均为旧花、野花。见花时才检查归因，降幅至少 0.35 判为需要自身动作。
- [minds.py](minds.py) 重建个人学习，核对存档，分别在提取时错开日期、调换园址或动作、隐藏特定线索。[逐次读数](../DATA-002.md#origins)（`results/readout/`）每行是一人当天在某园的一次首次观察。finger 基线只用四次触碰反应拟合是否开花。它和未训练条件都缺少日期输出，比较开花预报时使用均方误差。二值开花预报先将概率舍入到小数点后十二位处理浮点并列，达到 0.5 记为预报开花。
- [evidence.py](evidence.py) 按事先确定的两类正确率取平均。用（批号，出生编号）成组重抽，三个童年和各项对照同进同出。区间取 5,000 次的 2.5 与 97.5 百分位。分母是符合各条件的事件，密集到访的路径贡献更多。全对时重抽区间可能退化为单点。[exchange.py](exchange.py) 固定第 198 天模型，交换知识和最近经历。[yoked.py](yoked.py) 则从第 115 天断开本人的送种作用，重新学习，见[断联说明](YOKED.md)。
- [transfer.py](transfer.py) 从第 226 天末另走十一天。[测验轨迹](../DATA-002.md#origins)（`results/transfer/`）含 tie、open、avoid 三种选择。time 为首次可测验时间，−1 表示没有。目标相反的两次分支在此之前与自然分支的身体和动作记录逐项相同。[说明](TRANSFER.md) · [逐人表](results/action_paths.csv)
- [bed.py](bed.py) 读取环境、重放十二种单项撤除，写入[旧花的必要项](results/bed_events.csv)。[chain.py](chain.py) 独立从本地视野和触碰学习，生成[追加存档](../DATA-002.md#origins)（`results/chain/`）。每条记录按日、园、动作列出首次动作、末次动作、末次可见变化（均为从第 115 天起的刻号加一，零代表没有），以及带天气与不带天气两种估计中保留和撤除时的开花概率。到 [chain_summary.py](chain_summary.py) 才对齐两边结果。满 48 小时从该组末次动作结束计时。[alternatives.py](alternatives.py) 计算多项同时成立及同类动作配对比较。
- [check_life.py](check_life.py) 使用旧身体规则和花园规则核对各段，重建个人记忆与学习计数，抽查预测、遮盖和生活续跑。[核对表](results/check_life.csv)含示例共 4,227 条路径、132 段文件。另测[存取后继续生活](results/continue_chain.csv)。
