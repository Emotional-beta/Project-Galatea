# 复现材料 02

直接打开[材料工坊](results/材料工坊.html)或[六处缺口](results/六处缺口.html)即可操作。两页都能独立离线运行，放在同一目录可以互相跳转。工坊在浏览器里执行局部规则，六处缺口收录了所有 64 种排法的有理数解。

## 从页面对照到表格

- 工坊打开时选中“接缝”。点“一键跑完预设”。左片与右片共用种子 1994624013。查 [repair.csv](results/repair.csv) 中研究批次 6、该种子、`chosen` 和 `high` 两行。切换右侧试法会重置。
- 想试自己的操作，先点“单步”或直接用画笔。点“沿缝加热”等按钮会从当前状态启动整套预设。播放中也可涂抹。暂停后展开“从同一时刻再试一次”，记下此刻，修改一片再观察。回到记录点后可以改另一种做法。保持相同种子、相同操作及轮次即可复现。页面内的记录点在切换场景、重置或关闭页面后清空。
- “热脉冲”种子 32595120，先用单点加热，再走到终点。查 [front.csv](results/front.csv) 中剂量 12 的 `normal` 和 `collect`。最右侧四列只数内部键。表格中的 `arrival` 每 8 轮记录一次，未到记为 −1。
- “升降温”种子 968215929，对照 [sheet.csv](results/sheet.csv) 的 `normal`、剂量 10、`slow` 与 `fast`。原表 `span` 为左右贯通。页面显示与上下夹具同向的贯通结果，见 [axis.csv](results/axis.csv) 的 `top_bottom`。相对抗剪刚度显示到 0.1%，很小的正数也可能显示为 0.0%。
- “浸泡”种子 1636365747，对照 [bath.csv](results/bath.csv) 中剂量 6、第 512 轮的 `cap` 与 `inert`。页面报颗粒数，表中 `escaped` 以最初 96 颗原料为分母。
- “旧材料”以材料 01 的 41000 号反相片为例。种子 271195151 对应 [prior.csv](results/prior.csv) 的 `opposite`、`normal`、`x` 与 `y`。页面显示热量，表格 `fraction` 的分母为初始输入 1,024。切换种子只更换这张片上的分热过程。
- “再加热”种子 323571753 对应 [reheat.csv](results/reheat.csv)。进入页面时两片都已急冷，并经过 512 轮静置。A 保留移动，B 从静置前的排列开始，两片用相同的后续抽签。页面将此刻记为第 0 步。第 352 步显示 `correct_k` 与 `frozen_k` 的百分数。红框标出两片种类不同的格子，身份相异但种类相同的颗粒不加框。
- “六处缺口”中，六个按钮从左到右表示缺口在第三行还是第五行。下排记为 1，上排为 0。从左至右权重依次为 1、2、4、8、16、32，相加就是 [bridge_witness.json](results/bridge_witness.json) 的 `cases` 下标。A 恒为 0，B 初始为 13。顶边右移的滑块放大显示线性解的方向，不参与成断键。

## 运行研究程序

本次环境使用 Python 3.13.5、NumPy 2.3.4、SciPy 1.15.3、Numba 0.62.1，核对浏览器内核使用 Node.js 24.19.0。用 PowerShell 在项目根目录执行。保留材料 01 的 [seeded.json](../results/seeded.json)，旧材料实验和页面核对会读取它。脚本输出写入本目录的 `results`，重跑将更新对应文件。

```powershell
Set-Location -LiteralPath 'experiments/matter/kiln'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:PYTHONUTF8 = '1'
python -B -m unittest discover -s .. -p test_elastic.py -v
python -B -m unittest discover -s .. -p test_sheet.py -v
python -B -m unittest discover -v
python -B parity.py
python -B study.py all
python -B report.py | Set-Content -Encoding utf8 results/summary.txt
python -B repair.py
python -B diagnostic.py | Set-Content -Encoding utf8 results/fixtures.txt
python -B same_axis.py
python -B bridge_witness.py
python -B rest_study.py
python -B reheat.py
python -B futures.py
python -B build.py
```

仅需重建页面时，使用已有的 [64 组解](results/bridge_witness.json)，只运行最后一条即可。四个主试验可在 `study.py` 后单独指定 `front`、`sheet`、`bath` 或 `prior`，相应统计可用 `python -B report.py front` 等命令单独输出。首次运行会编译局部更新函数。

## 单片存档和再加工

下面的 Python 代码在本目录运行。把已经过 96 轮的片材暂存，读回后再过 288 轮。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from study import active_bands
from samples import strip
from core import World

w = strip(32595120)
w.apply([6 * w.width], 12)
w.step(96)
with TemporaryDirectory() as tmp:
    p = Path(tmp) / 'piece.npz'
    w.save(p)
    w = World.load(p)
w.step(288)
w.check()
print(w.b.sum(), active_bands(w)[-1], w.residual())  # 348 43 0
```

[World](core.py) 保存原始格点、当前类型及身份、热量、实际连接、规则、轮次、抽签进度、累计收支与事件次数。读回时重新计数每格用掉的结合口。将来还要执行的加热或冷却操作由调用方保存。粒子编号沿初始格点逐行从 0 排起，边的两个槽依次向右和向下，边界外的槽始终为空。

对于至少三行、零余热、正势垒的物件，若等待期间外界不再作用，可以直接查询上下整边读数。

```python
from cold import ColdSample
from diagnostic import after

piece = ColdSample(after(1994624013, 8))
print(piece.can_skip, piece.read(512))  # True，返回的是第 640 轮
w = piece.snapshot(512)
w.apply([7 * w.width + 7], 12)
w.step(32)
w.check()
```

`read(n)` 与 `snapshot(n)` 中的 n 都是相对于入架时刻的增量，可任意次序重复查询。`read` 复用三项整体读数。`snapshot` 返回可独立操作的完整物件。若 `can_skip` 为假，此时要补算局部移动。连续操作已取出的物件可用 [advance(w, n)](dormant.py)，每次重新判断能否跳过。[判定推导和对照](COLD.md)

## 怎样复核统计与边界

- [study.py](study.py) 的 `seeds` 给出每个编号的起点。[report.py](report.py) 按同一起点配对，使用 `default_rng([73943,编号])` 抽取 5,000 组配对样本，给均值差的 2.5% 至 97.5% 分位数。接缝的选择批和确认批分开。表中同一片的分支与多时刻读数不能当作独立样本累加。
- 读数中的 `heat` 是当前总热量，`binding` 是当前所有键的结合能绝对值。`release` 和 `absorbed` 逐事件累计。`external` 是净外加热量，降温会使它减少。`removed` 只计额外收走的成键热。每个写入的状态核对 `heat − binding + removed − 初始内能 − external = residual = 0`，并核对颗粒身份、结合口、边界和热量非负。
- 上下电极间一根主杆的导通值为 1，斜撑只参与受力。[传导求解](../sheet.py)去掉没有连通两端的分量。[抗剪求解](../elastic.py)将顶边微小平移归一为 1，底边固定，以所有杆件伸长量平方和的最小值求 K。数值结果低于 10⁻¹⁰ 记为零。相对刚度除以同尺寸完整片的值。
- [parity.py](parity.py) 核对页面内核和 Python 的中间状态、画笔和重复加热。[test_readout.py](test_readout.py) 单独核对接缝的 50 条路径、再加热的 12 条路径，并把浏览器刚度与 SciPy 结果比较。[bridge_witness.py](bridge_witness.py) 用有理数消元检查 64 种缺口分配和满片，保留精确分数及绘图位移。
