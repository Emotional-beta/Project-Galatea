# 从第 366 天接着生活

原始记录见 [002 分包索引](../DATA-002.md#nightfall)。将 `nightfall-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/nightfall/results/` 下的批量文件。

[002-I](README.md) · [002 复盘](../../../002复盘.md) · [方案](PROTOCOL.md) · [数值配置](config.json) · [参数与原始数据](https://github.com/Emotional-beta/Project-Galatea/releases/tag/eden-data-002i)

以下操作在 `experiments/eden/nightfall/` 下运行。本轮使用 Windows、Python 3.13.5、NumPy 2.3.4、Numba 0.62.1、CPU。存档均以 `allow_pickle=False` 读取。脚本用相对自身位置定位项目。先导入本目录入口，旧阶段也有名为 `life.py` 的模块。

## 一个人

随身版包括第 366 天末的身体、世界、H 的日常记忆、I 的个人网络、最近 96 页、四园所见和 420 字节末次索引。直接读[609 号](results/indexed/609.npz)。

~~~python
from indexed import Indexed, DEST, DAY
p = Indexed.load(DEST / "609.npz")
print(p.body.tick // DAY, p.body.ids, len(p.memo), p.weights.shape)
print(p.predict(9, 6))
answers = p.run(DAY)
print(p.body.tick // DAY, answers)
p.save("609-next.npz")
~~~

`DAY` 是 144 个十分钟时段。例子中的 9 指湿土上的花苞，6 指跨半日见雨。调用 `predict` 不改变经历，`run` 会继续真实的生活时钟，在每次实际入睡时更新网络。返回的每行是一道有机会作答的题，两列是只用网络、优先查末次索引。单独运行 `p.body.run` 会绕过新增记忆。读档检查从睡到一半的时刻继续，确保睡眠不会被重复计入。

## 换成任意一个人

[配对清单](results/continuations.csv)的每行对应 [body](results/body) 和 [minds](results/minds) 两个同名文件。后者保存前者的 SHA-256、身份顺序、参数、末次索引、眼前与睡前的记录、入睡计数和最近 96 页。代码先核对两份档案的对应关系。无需下载逐时轨迹。

~~~python
from continue_life import batch, resident, DAY
body, memory = batch(12908, "stable")
print(body.ids[:5])
person = resident(12908, "stable", 470)
print(person.run(DAY))

other = resident(27019, "change", 0)
print(other.memo[-3:])
~~~

`stable`、`replay`、`change` 是三种童年。身份号码在批内使用。完整 1,696 个出生身份各有三种童年，另有 12301 批 609 号。打开批档时按本人编号选择，不能把行号直接当身份。

[个人档目录](results/daily)另留两种原试版本。用下例读取有整册记录的版本。第二列只允许沿用十四次睡眠以内的同类旧页。将文件名前缀换为 `cap`，得到只保留最近 96 页且同样有时间限制的版本。[文件大小和续跑验证](results/travel.csv)

~~~python
from travel import Person, DAILY, DAY
p = Person.load(DAILY / "fade-366-stable-12301-609.npz")
print(len(p.memo), p.nights)
answers = p.run(DAY)
~~~

## 三种复现深度

- **读结果。** [报告](RESULTS.md)、[汇总](results/rates.csv)、[区间](results/pairs.csv)、[场景](results/scenes.csv)、[清晨回放](results/伊甸园-002I.html)和[九章复盘](../results/伊甸园-002复盘.html)均随仓库。HTML 在本地浏览器打开，使用本地相对链接。
- **核对原始数据。** 从 [002 数据附件](https://github.com/Emotional-beta/Project-Galatea/releases/tag/eden-data-002i) 下载所有 `nightfall-*.zip`，逐包解压到项目根目录。核对 SHA256SUMS.txt。文件路径可从 inventory.csv 查到。此时可从下列步骤 3 开始。用已有文件重算汇总时，会更新对应的本地输出。
- **重跑本轮。** 仓库保留 H 日常 [end282 主线档](../echoes/results/compact)及本轮 [27019 接入档](results/birth)。从步骤 1 开始会重建 27019 批。使用已有接入档则由步骤 2 开始。若要追溯完整 002，按[各节的接续顺序](../../../002复盘.md)运行各自的 REPRODUCE，或者解压 002 各阶段的原始包。更早的批量记录在 [001-Q 附件](https://github.com/Emotional-beta/Project-Galatea/releases/tag/eden-data-001q)。

### 步骤 1　从出生重建独立新批

~~~powershell
python -B birth.py
~~~

沿用 96 个身份、三种童年，逐次接上 A 至 H 的日常历史，存到第 282 天末。H 的随机花时分支始于这个时刻，另存。这里载入日常版。H 的旧规律继续更新，原有 16 段记录改为 20 段容量，新增四个空位。

### 步骤 2　继续生活并按本人经历学习

~~~powershell
python -B life.py
python -B study.py
python -B reversal.py
python -B indexed.py
~~~

前两个脚本可单独跟批号，例如 `python -B life.py 12301` 和 `python -B study.py 12301`。汇总程序期望全批次。每条路径从相同的末档开始，生活按原日程，学习按时序从个人观察流中运行。先生成轨迹可以让每种记法看到相同的事。对照程序 [travel.py](travel.py) 及 [indexed.py](indexed.py) 将学习器直接接回每一步。所有预测先于本次目标的学习，紧接着的出手也能使用本时段刚学到的跨段结果。换规则的副本只写入 `results/probe/`。

### 步骤 3　核验、汇总和导出

~~~powershell
python -B bench.py
python -B audit.py
python -B measure.py --flip
python -B summarize.py
python -B transfer.py
python -B travel.py
python -B continue_life.py
python -B opportunity.py
python -B story.py
python -B gallery.py
python -B ../days/baseline/verify.py
~~~

`bench.py` 用原物理过程分别执行 84 道标准题与 72 组成对推演。学习器不导入这份答案。`audit.py` 从所见和行动独立重建记录并校验能量、实际入睡、页序、上一次相同搭配和回放索引。`measure.py --flip` 也读换规则的副本。`summarize.py` 以出生身份重抽 5,000 次。`transfer.py` 做交换和有限索引比较。`opportunity.py` 只对齐两份既有单人轨迹的坐标，统计同时空闲的接近机会。

### 核对整个 002 附件

完整恢复后在根目录执行 `python -B experiments/eden/nightfall/archive.py --check`，需要将发布的全部 ZIP、inventory.csv 和 SHA256SUMS.txt 放在 `.scratch/eden-data-002i/`。重建附件用相同命令去掉 `--check`。脚本核对 Git 忽略规则和原始文件清单。重新计算的压缩文件可能因版本和封装有所不同，比较模型和轨迹时直接比较数组。已发布的校验值只对应随该次发布的附件。

## 记录字段

| 文件或字段 | 含义 |
| --- | --- |
| `life/run-*.npz` | ids、起始位置与睡眠状态、物件位置、每刻身体 trace、可选与实际操作 note、清醒近距离所见 obs。睡眠或距离过远时 obs 全为 −1 |
| `body/end310-*`、`end338-*`、`end366-*` | 三段身体末档，含庭院与 H 日常学习。前两段放附件，末段与 minds 一起放仓库 |
| `course/run-*.npz` | 每人各版本的中间和最终参数、所见、抽样索引和先预测后学习的结果 |
| `offsets`、`pages` | 第 r 人取 pages[offsets[r]:offsets[r+1]]。每页 16 字节，按起止时刻、地点、旧状态、事件、结果、已发生的入睡次数排列 |
| `flags`、`refs` | 0 为动手，1 为睡前夹页，2 为夹页后又动过手，3 为普通跨半日。refs 是本人此前最近一次相同输入的页号，没有为 −1。这两个字段用于核验 |
| `pred`、`answers` | 各页预测及其列名。`online/today/uniform/fade/shrink/cap/lag` 是七种网络。其余是查阅和简单参照 |
| `sleeps`、`onset`、`draws` | 按人取睡眠区间。onset 两列为实际入睡时刻和此前页数。draws 四行依次为当天、均匀、淡化、限量，索引从个人第 0 页算起 |
| `grid`、`seen` | 各阶段末 12 × 7 种搭配的回答、已经历次数。末档才算尚未见过的题，按人筛选 |
| `probe/flip-*` | 四轮次序、干预前后规则、累计和每轮读数。与日常世界隔离 |
| `indexed/cue-*` | 有限索引逐页预测、84 个格子及各题结果。每格 4 字节时刻，另 1 字节存地点和结果 |
| `tables/individual.npz` | 每条生活路径按题型和方法记录分母、分子，用于身份级重抽 |

时刻从 0 开始，日号为 `1+t//144`。每个日程周期从 08:00 开始，钟点为 `(8+t//6)%24`，分钟为 `10*(t%6)`。花圃编码 0 至 5 是空土、种子、嫩芽、花苞、盛开、枯花，湿土加 6。事件 0 至 6 依次是触碰花圃、有水水轮、空水轮、风铃、卵石画、跨半日未见雨、跨半日见雨。只有学习器使用这套编码。物理记录里的湿土仍用原世界的加 10 规则。
