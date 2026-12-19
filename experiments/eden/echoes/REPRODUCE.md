# 从 002-H 的小档接着生活

原始记录见 [002 分包索引](../DATA-002.md#echoes)。将 `echoes-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/echoes/results/` 下的批量文件。

[故事与结论](README.md) · [数据说明](RESULTS.md) · [最初的方案](PROTOCOL.md) · [参数](config.json)

## 接哪一个人

| 时间 | 档案 | 记忆 | 接续时会发生什么 |
| --- | --- | --- | --- |
| 第 282 天末 | [主线 609 号](results/compact/end282-stable-12301-609.npz) | 16 段，118 B | 每天当地初见时提取，个人规律的计数继续更新 |
| 第 282 天末 | [609 号，已扩充](results/daily/end282-stable-12301-609.npz) | 20 段，114 B | 同一时刻、同一人，新增四个空位，保留日常更新 |
| 第 296 天末 | [随机开放分支 609 号](results/compact/end296-stable-12301.npz) | 16 段，119 B | 画面改变时提取，沿用第 282 天的花况规律 |
| 第 310 天末 | [容量检验分支 609 号](results/next/end310-stable-12301.npz) | 20 段，115 B | 随机开放和画面变化检测照旧，长期花况计数仍固定 |

每一行都含同一个人所在的院子、时间、身体、食物、触碰反馈、个人参数和记忆。第 296、310 天属于同一条补充分支，保留第 282 天主线作为日常生活的接续点。各批按文件名区分童年与出生批，三种童年分别为 `stable`、`replay`、`change`。12301 批只有 609 号。

### 直接读取

从仓库根目录进入实验文件夹。

~~~powershell
Set-Location -LiteralPath experiments/eden/echoes
~~~

在该目录用 Python 运行。载入和继续生活只需要仓库代码、NumPy 和所选的一份小档。保留目录层次以便沿用 001 和 002 的身体与世界代码。

~~~python
from compact import tiny_load, tiny_save
from echo import DAY
p = tiny_load("results/daily/end282-stable-12301-609.npz")
assert p.ids.tolist() == [609] and p.tick == 282*DAY
day = p.run(DAY)
tiny_save(p, "day283-609.npz")
~~~

示例直接使用已转换的 **114 B** 日常版本。需要最初的 118 B 设置时，将 `daily` 改为 `compact`。另有任意 16 段原档时，先 `from reserve import upgrade` 再执行 `upgrade(p)`，就能在内存中转为 20 段，四个新位置最初为空。各版本调用 `p.step()` 前进十分钟，调用 `p.run(144)` 经过完整一天。输出是每人每刻的 16 列轨迹，位置在第 0 列，动作第 5 列，体力第 6 列，存活第 15 列。一天从 08:00 算起，第一个动作前为时刻 0。

批量档按身份选人。行号和身份号各自独立。

~~~python
import numpy as np
from compact import tiny_load

batch = tiny_load("results/compact/end282-replay-26505.npz")
row, = np.flatnonzero(batch.ids == 66)
p = batch.select(row)
~~~

[九份原格式个人档](results/people)用 `Echo.load(path)` 读取。[小档](results/compact)和[第 310 天档](results/next)用 `tiny_load(path)`，可以直接恢复各自的运行类。小档把原来数十个 ZIP 成员合成一个带字段名、维度与类型的结构化数组。原字段核对到字节。[大小与载入检查](results/compact.csv)

### 记忆账本

| 每人状态 | 主线 | 随机开放 | 扩充后随机开放 |
| --- | ---: | ---: | ---: |
| 今天和前六天，四个地点的见闻与操作种类 | 28 B | 28 B | 28 B |
| 两条个人规律及各情形出现的次数 | 38 B | 38 B | 22 B |
| 每段三个字节的经历 | 48 B | 48 B | 60 B |
| 短暂保留的一段反馈与余下时间 | 4 B | 4 B | 4 B |
| 上一刻所见 | 0 | 1 B | 1 B |
| 合计 | 118 B | 119 B | 115 B |

每段的第一字节用相隔几天、地点与动作编号定位，第二字节是当天刻号，第三字节把四个三值反馈按三进制存放。255 表示缺失。每个具体园址和物件仍有自己的即时触觉史，来自 002-F。该数组从 512 B 的浮点数无损缩到 64 B 的整数，在上表之外。表里是人均持久状态，不含共享代码、临时计算数组、世界的真实送种机制和研究日志。

第 226 天 G 主档的近期经历、动作时刻、规律计数、评分与观察总数共 15,236 B。主线转换后保留最有预测力的特征，舍弃其余候选，早先的 G 档仍可重新读入。G 的原花圃详细生长推演属于另一条专项分支，H 从 G 主档接续。过去每天的经历能通过主档传入，过去时刻的四次触觉反馈不能从今天的手感倒推。

[完整个人状态的大小](results/people.csv) · [日中恢复与旧版对照](results/continuity.csv) · [单人 CPU 计时](results/runtime.csv)。计时取同一台机器、609 号三个不同年龄各续跑 30 天的副本，单次墙钟时间会受其他任务影响。

[同一段生活的计时](results/cost.csv)另取稳定童年的 609 号第 227 至 240 天，关闭旧手感对动作的输入，核对 2,016 步与原对照轨迹完全相同。程序按周交替运行，第二周顺序倒过来。只计进程实际占用的 CPU 时间。保留身体、世界与日切、跳过记忆读写的对照用了 5.27 秒，G 用了 5.59 秒，H 的 16 段版为 5.45 秒，20 段日常版为 5.42 秒。这是一个人的两周测量，主要节省体现在存储上。

[九份 114 B 日常版本](results/daily.csv)从各自第 282 天末另存。与同样 20 段、仍用九格计数的版本走过第 283 天并比较，第 77 步中途重载，九人均有新观察进入计数。两种编码的动作、身体、有效计数和旧事完全吻合。原始[容量曲线](results/space.csv)列的是用九格计数的开销，随机开放、20 段为 131 B。换成五格计数后才是 115 B。

## 复算顺序

本轮使用 Windows、Python 3.13.5、NumPy 2.3.4。正式模拟走 CPU，多进程按出生批与童年拆分，主运行最多八个进程。没有神经网络的 GPU 批量训练步骤。每个世界沿用相同的十分钟、消耗 0.5、上限 96、消化延迟 20 分钟和原有睡眠节律。

如果只核对已保存的成果，在 `echoes` 目录下执行以下命令。第二行核对紧凑编码、117 个批量档、关键结果表与日中重载。加 `--time` 可重新计时。

~~~powershell
python -B ../days/baseline/verify.py
python -B verify.py
~~~

完整复算需要 [G 的第 226 天末档](../origins/REPRODUCE.md)和 26817 批 `../origins/results/holdout/life/`。26918 批的第 226 天末档放在 [results/birth](results/birth)。从出生重跑该批时才需要执行第一行，沿用 G 的出生重建流程。各程序会在本实验内写回同名结果。

~~~powershell
python -B birth.py
python -B echo.py
python -B witness.py
python -B outcomes.py
python -B motion.py
python -B local_choice.py
python -B bed_check.py
python -B bit.py
python -B moment.py
python -B timing.py
python -B later.py
python -B space.py
python -B continuity.py
python -B compact.py
python -B daily.py
python -B reserve.py
python -B gallery.py
python -B verify.py --time
python -B cost.py
python -B inventory.py
~~~

- [echo.py](echo.py) 在一批内并行推进主线和关闭旧手感的对照。输入来自同档，每个身份用同一天、同一刻的随机数。原始记录存于 `results/life/`。每批一份 `run-` 包含两边的轨迹、操作和主线园况，`views-` 保存提取前的局部输入、候选和输出，`end254-` 与 `end282-` 是主档，`mute254-` 与 `mute282-` 是对照档。
- [pocket.py](pocket.py) 是独立记忆运算。[witness.py](witness.py) 从动作流水另算初次触碰及四次反馈，逐条核对实际保留的片段。[outcomes.py](outcomes.py) 汇总命中与错配。[motion.py](motion.py) 比较两条生活线。[local_choice.py](local_choice.py) 对每一次输入单独分叉，`--report-only` 可复用已存局部分支。逐次表里的时间是第 227 天 08:00 起算的十分钟刻号。
- [bed_check.py](bed_check.py) 逐步核对园况再撤除花圃操作。[bit.py](bit.py) 只读取动作当刻能看到的局部变化，按时间顺序先检索后累计。用到的两字节标志和十四字节计数是补查方案，主档没有加入它们。
- [moment.py](moment.py) 把第 283 至 296 天的随机开放轨迹、实际观察与终态存入 `results/paired/`。[timing.py](timing.py) 区分时间、抵达和持续在场。[later.py](later.py) 从每个匹配机会前的同一状态分叉，真的推迟十分钟并走两步。[space.py](space.py) 只改变同一段过去能装下几段。[reserve.py](reserve.py) 则从第 296 天接续，在之后的实际生活中使用 20 段版本，第 297 至 310 天的日志在 `results/forward/`。
- `results/audit/` 存放逐事件核对文件。上述四个原始记录目录保存在本机，汇总表和可独立接续的小档另存。[gallery.py](gallery.py) 从记录生成[离线回放](results/伊甸园-002H.html)，不需要联网。操作画面显示当刻决定之前的位置与园况，并在下方标出随后采取的动作。

[本次运行的记录清单](results/records.csv)列出本地各份 NPZ 的相对路径、字节数和文件校验值。`python -B inventory.py --check` 可逐项比对当前文件。跨版本重新计算时，优先核对数组内容和实际轨迹。
