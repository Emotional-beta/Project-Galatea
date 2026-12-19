# 002-F　复现和继续生活

原始记录见 [002 分包索引](../DATA-002.md#meadow)。将 `meadow-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/meadow/results/` 下的批量文件。

[报告](README.md) · [设计](PROTOCOL.md) · [配置](config.json) · [院子规则](HABITAT.md)

使用 Python 3.13、NumPy 2.3.4 和 CPU。从出生重建另需 PyTorch。旧批次使用 [002-E 自然线第 86 天末档](../leisure/REPRODUCE.md)。26606 从出生开始重建，96 个身份、每个三种童年。运行前在项目根目录打开 PowerShell。重算会写回本实验同名文件。若仅查看结果，直接打开[离线回放](results/伊甸园-002F.html)。

~~~powershell
python -B experiments/eden/days/baseline/verify.py
Set-Location -LiteralPath experiments/eden/meadow
python -B -m unittest test_habitat
python -B birth.py
python -B meadow.py
python -B audit.py
python -B counts.py
python -B overview.py
python -B visits.py
python -B irrigation.py
python -B probe.py
python -B replay.py
~~~

已有 [出生档](results/birth) 时可跳过 birth。已有 [生活记录](results/life) 时可从 audit 开始。meadow 按批和童年并行，counts 按同样方式汇总。overview 依赖 counts 生成的 weeks.csv。audit、counts、visits、irrigation、probe、replay 只需相应的生活记录和初始档，可独立运行。只重算示例可用 `python -B meadow.py 12301` 和 `python -B audit.py 12301`。回放还需 12908 和 26606。

## 第 115 天

在本目录的 Python 进程中运行以下代码。示例只在内存里继续一天，保留第 114 天末档。需要延长时直接使用同一个对象继续 run，另取文件名保存。

~~~python
from meadow import Meadow, RAW, DAY
p = Meadow.load(RAW / 'end114-stable-12301.npz')
assert p.tick == 114*DAY and p.width == 61
day115 = p.run(DAY)
assert day115.shape == (1,144,16) and p.alive.all()
# p.save(RAW / 'end115-stable-12301.npz')
~~~

## 怎样读数据

- 文件名格式为 `阶段-童年-批号.npz`。童年为 stable、replay、change。原三批为 12908、15311、12307，各 256 个身份。26219 有 64 个，26227、26303、26404、26505、26606 各 96 个。12301 只有 609 号，单列。回放取 12301 stable 的 609 号、12908 replay 的 682 号、12908 stable 的 270 号和 26606 stable 的 74 号。
- early 记录第 87 至 100 天，keep 和 swap 分别记录第 101 至 114 天原位与换位。end100、end114、swap114 是完整可续存档。正式接续选 end114。四园状态在 estate，感觉历史在 finger。位置按 [grid](../tomorrow/garden.py) 编号，内圈扩建后编号不变。
- 每份轨迹用 ids 对应身份，layout 按西北、东北、东南、西南列活动编号。start 是开头位置，first 为相对第 87 天 08:00 的起始刻数。trace 每刻依次记录位置、石、木、红蓝容器、动作、体力、睡意、两份存粮、两树存量、消化所得、两树估计、存活。新增手势单独读 note。其五列为园址、第一和第二个可操作项目、实际操作、即时变化，缺项为 −1。state 为刻末的四园四项状态。园址和活动顺序见 [配置](config.json) 和 [状态表](HABITAT.md)。
- [逐段统计](results/individual.csv)中 first 与 top 分别为早期和本段操作最多的项目，tie 表示早期并列。offer 是可伸手的刻数，pair 是伸手且两选项中含该项的次数，win 是其中选中次数。[选择比较](results/choices.csv)中 own、other、location、access、recent、day2 依次用本人早期首位、同批同童年按身份排序的前一人首位、旧址上的项目、早期最多机会的项目、第二周首位、去掉后半段第一天后沿用本人早期首位。pairs 按可比操作次数汇总，top 比较首位相同率，share 为占全部动手的比例。不同预测可能对应不同的可比事件。每次按出生身份整组抽取三个童年和两条分支，5,000 次取百分位区间。
- [花期](results/visits.csv)按主线和园址统计有过花圃操作的记录。每次花开持续 72 刻，期间至少一次满足伸手条件计入 reachable_blooms，至少一次操作计入 touched_blooms。[水路比较](IRRIGATION.md)、[网络诊断](PROBE.md)和花期分析均为事后检查。

[audit.py](audit.py) 核对逐刻位置、身体、候选、接触和四园状态，重建两条分支的共同起点，并在各组每条分支抽取至多四人重放第 101 天。原始生活状态、天气和动作保存在本地，可直接按上面的脚本重算统计。
