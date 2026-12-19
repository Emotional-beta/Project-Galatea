# 002-E　复现与接续

原始记录见 [002 分包索引](../DATA-002.md#leisure)。将 `leisure-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/leisure/results/` 下的批量文件。

[研究报告](README.md) · [方案](PROTOCOL.md) · [追加检验](NATIVE.md) · [初始配置](config.json)

在项目根目录运行。使用 Python 3.13、NumPy 和 CPU。从出生重建新批还需 PyTorch。前批使用 [002-D 第 79 天末档](../question/REPRODUCE.md)。单独启动各脚本，重新执行时写入同一实验的对应结果目录。已有前置结果时可以直接进入后续步骤。

~~~powershell
python -B experiments/eden/days/baseline/verify.py
Set-Location -LiteralPath experiments/eden/leisure
python -B birth.py
python -B natural.py all
python -B bench.py
python -B hands.py
python -B report.py
python -B native.py
python -B native_report.py
python -B audit.py
python -B replay.py
~~~

## 从第 87 天接着生活

[自然生活](results/natural/) 的 end86-{arm}-{seed}.npz 是接续档。以下命令载入 609 号，走一天并打印体力和时钟，磁盘原档不变。

~~~powershell
python -B -c "from bench import NAT,Garden,DAY; p=Garden.load(NAT/'end86-stable-12301.npz'); assert p.width==45 and p.tick==86*DAY; print(p.ids,p.run(DAY)[:,-1,6],p.tick)"
~~~

双花和单柄都是从第 79 天末分出的干预。观察周内各自连续运行，原自然档没有加入实验装置。要恢复干预周，从第 79 天末原档按保存的随机流和配置重跑。

## 原始资料

- [birth.py](birth.py) 生成 26505 批 96 个身份的三种童年。[新生档案](results/birth/) 保存早期关键状态和第 79 天校验。旧三批 12908、15311、12307。复测 26219、26227、26303、26404。12301 批只展示 609 号。童年顺序为 stable、replay、change。
- [natural.py](natural.py) 先跑七天原版。life 文件记录 ids、start、trace 与 columns。第 80 天 08:00 起，每十分钟一刻。第零刻在 08:10 结束。第一维是身份，第二维是时刻。原版动作 0–3 为行走，4–9 物件动作，10 停留，11/12 吃果子，13 睡觉，14/15 觅食。[个人记录](results/natural/individual.csv)
- [bench.py](bench.py) 对照三种时间安排。[bench 文件](../DATA-002.md#leisure)（`results/bench/`） 的 trace 依次为方案、身份、时刻、原版十六列。方案 0 为三分之一机会，1 为五分之一，2 为宽限。hand 为 −1 表示没有摇，0 和 1 表示两棵树。原动作列 10 同时容纳原地摇柄，统计停留时要排除这些时刻。opportunity 为可以触及手柄且原日程允许玩耍，pulse 为原本会迈步。draw 是是否分配到手部的抽签，side 为左右选择的抽签。先运行原动作，若改成摇柄则恢复该步原本改变的位移、物件交互记忆与网络参数，保留活动习惯更新。宽限只对正在进行且上一步未被宽限的操作开放一次。conflict 保存原本要执行的吃睡动作，chosen 为宽限分支实际选择。
- [hands.py](hands.py) 读取相同身体轨迹上的手部时刻。两侧操作的时长和身体后果相同，切换左右与开花结果不会改变身体。每一刻的左右选择只读截至当时的进度、连接知识、旧网络反应和抽签。[hands 文件](../DATA-002.md#leisure)（`results/hands/`） 内 standard、small、flex 按对应 hand 非负位置的行优先顺序存储。每条记录依次按选择规则、四种布局、四个字段索引。四种布局是不开左未解、不开右未解、开左未解、开右未解。四字段为所摇的一侧 0/1、阶段 1–3、原先未解的那朵是否已解、实际开花结果（−1 尚未完成）。scores 内各项名称见 metrics。lead 为第一处花台上先完成的方向，first 为第一下方向，trio 是第一处花台至多前三次的方向之和，uninterrupted 要求在同一轮连续三次摇满。resume 要求离开一步可及范围后返回，接着摇未完成的同一朵。post 表示至少一次在解开最初未知以后重开一轮。
- [report.py](report.py) 计算[双花汇总](results/summary.csv)、[时间账](results/budget.csv)与[第一次实际宽限](results/boundary.csv)。对同一出生身份先平均布局和童年，整组重抽 5,000 次。summary 的 delta、low、high 都是扣掉等机会对照的配对差及其百分位区间。没有独立变动的量不能靠重抽说明它没有其他成因。回放从左边未解的布局读取。609 号两花开，88 号两花不开。
- [native.py](native.py) 使用旧动作网络，保留一个手柄的感官记忆。与原来五个普通选择同样的动作权重计算，保留 6% 的均匀探索。手部的最近四次物件变化独立记录，预测网络及反应向中性衰减的更新与原有行走共享。每次操作的活动习惯照常更新。真实开花只在第三次作为物件变化传入，卡住组始终无变化。[native 文件](results/native/) 的第一个维度为正常、卡住，随后为身份和时刻。stage 为 0 表示没有摇，station 记录哪棵树，signal 为是否有物件变化，offer 为活动时摇柄的条件概率，不能碰到时为零。[native_report.py](native_report.py) 给出[分批配对结果](results/native/summary.csv)，区间按出生身份打包。
- [audit.py](audit.py) 让普通地面和手柄具有相同的过去感官输入，以一格外的原物件做对照。1,024 次同抽签比较活动、方向、伸手和习惯更新。另检查所有档案中的位置、阶段、补全结果及左右镜像抵消，并从 609 号第 86 天末试跑一天。[replay.py](replay.py) 从原始轨迹与汇总重建[离线回放](results/伊甸园-002E.html)。
