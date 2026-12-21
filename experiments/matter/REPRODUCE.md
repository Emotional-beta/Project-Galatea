# 怎样复现材料 01

[报告](README.md) · [第一轮约定](PROTOCOL.md) · [晶种试验约定](SEEDS.md) · [交互图](results/从三种元素到一片材料.html)

交互页可直接离线打开。重新计算用 Python 3.13.5、NumPy 2.3.4、SciPy 1.15.3、Numba 0.62.1，在项目根目录用 PowerShell 运行。脚本只在本目录写结果，重新运行会更新同名文件。

```powershell
Set-Location -LiteralPath experiments/matter
python -B -m unittest discover -v
python -B experiment.py
python -B summary.py | Tee-Object -FilePath results/summary.txt
python -B domains.py
python -B seeding.py
python -B outside.py | Tee-Object -FilePath results/outside.txt
python -B build_view.py
```

## 读数怎样得到

- [sheet.py](sheet.py) 以 1、−1、−2 编码正元、负元、锁角元，乘积为负时连杆。每次交换前后只需核对两端周围最多六条邻边。成键数的变化决定接受概率。每轮随机有放回地挑 n² 条边。保留负元与锁角元互换的机会。抽签由 NumPy 的 default_rng 生成，种子见方案。
- 上下边分别固定势为 1、0。每个内部格点解 ∑ⱼ gᵢⱼ (Vᵢ−Vⱼ) = 0，求底边流入总量。主试各主杆 gᵢⱼ=1，其他邻接为零。仅保留同时接到两端的连通分量。沿左右方向测量时转置方片。弱接触试验把其他邻接改成 0.01，主杆不变。通断也可直接遍历相邻异号点，完全不求解方程。
- [elastic.py](elastic.py) 固定底边，顶边施加单位水平位移且不许竖直动，左右自由。对每根杆取两端位移差在杆方向上的投影，令全部投影平方和最小，最小值为线性化的剪切刚度 K。单位位移表示零位移附近的导数归一化。同一条斜撑若由两处锁角共同提供，两份刚度都计入。求解时给自由度矩阵的对角线加 10⁻¹² 以选择零模解，最终只计杆件贡献。K 小于 10⁻¹⁰ 记作 0。这里没有屈曲、塑性、断裂和有限变形试验。
- 两个读数都对应给定的样片形状和边界。各尺寸的对照在相同尺寸内做。完整交替 n×n 方片的上限传导量是 n/(n−1)，跨尺寸比较时可除以此数。所有区间按同一初始样片配对，重抽种子 [359134,n]。区间刻画这套生成方法换起点的波动。

## 从一条数值回到排列

| 文件 | 内容 |
| --- | --- |
| [sheets.csv](results/sheets.csv) · [summary.txt](results/summary.txt) | 每个尺寸、种子、工艺一行。b 为成键数，g 为上下传导量，side 为左右传导量，k 为剪切刚度，through、stiff 为对应非零指示量，leak 为弱接触版的上下传导量 |
| [samples.json](results/samples.json) · [locked.csv](results/locked.csv) | 16 阶主组终态、两片小反例和斜撑示例。格点用 +、-、x 表示。locked 表中的 horizontal 和 vertical 是锁角点分别连出的水平及竖直主杆数 |
| [exceptions.csv](results/exceptions.csv) | 18 片反常结果。barriers 为沿任意最近邻路径至少经过几个同号接触，min_row 为任意相邻两行间最少主杆数。repairs 穷举单次相邻异号交换后立刻恢复贯通的次数。调换同号不改变主杆 |
| [seeded.csv](results/seeded.csv) · [seeded.txt](results/seeded.txt) · [seeded.json](results/seeded.json) | 晶种结果与 16 阶起止格点。x、y 为左右、上下传导量，dx 为 x−y，weak_dx 为弱接触版本。directional 为横通纵断，reverse 为纵通横断。shuffled 是定形后成对打散 |
| [timeline.csv](results/timeline.csv) · [transition.csv](results/transition.csv) | 14 个时点的四类贯通计数，以及主晶种对照每片从初始到定形的变化。horizontal 和 vertical 指只沿该方向贯通 |
| [outside.csv](results/outside.csv) · [outside.txt](results/outside.txt) | 去掉原晶种位置的格点与所有相连的杆，以及单独裁出第 5–12 行和第 5–12 列交集后，重新在各自边界上测量。两者为追加诊断 |

[build_view.py](build_view.py) 重新分段运行晶种组，逐片核对与连续运行的初始和末态完全相同，再独立用遍历法核对两方向通断。交互页内嵌这些离散时点。图中只显示贯通分量时，挂在主路上的盲枝也会变亮。棋盘相位视图把局部极性乘以格点奇偶符号，以两种颜色标出结果。

[测试](test_sheet.py) 用每次重数全图的慢方法检查局部重排，另用稠密最小二乘检查传导量。[剪切测试](test_elastic.py) 覆盖解析小例、软模、对称性、加约束单调性和稠密解对照。[晶种测试](test_seeding.py) 检查配比、晶种固定与松开、转动方向。
