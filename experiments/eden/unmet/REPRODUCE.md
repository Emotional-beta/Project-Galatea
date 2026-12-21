# 003-G　复现与第 633 天入口

[上一轮存档](../afterwork/REPRODUCE.md) · [生活摘要](results/G-plan.sha256) · [受控副本](results/G-probe.sha256) · [跨纹理读数](results/G-transfer.sha256)

在本目录使用 [A 的运行环境](../window/REPRODUCE.md)。主线从 F 的第 576 天末七份同名档接入。岔路测试使用 F 的 assay 和 G 按日记录的进食时刻。重建请使用独立工作副本。

~~~powershell
python -B -m unittest -v test_probe test_g_natural test_transfer
python -B g_life.py plan
python -B g_life.py initial --workers 3
python -B g_probe.py plan
python -B g_natural.py initial
python -B g_probe.py initial
python -B g_transfer.py initial
python -B g_life.py confirm --workers 3
python -B g_natural.py all
python -B g_probe.py all
python -B g_transfer.py all
~~~

raw/main、events/main、forks、bites 与 F 的同名记录对应。assay 的 r 为本人行号，须用 ids 还原出生编号。h 为两种过去的归属，kind 为集中 0 或分散 1，phase 为三种位置。pred、second 是目标和另一种纹理的伸手预期，k3 至 k5 是不同错过代价下的选择概率，choice3 至 choice5 是固定个人抽签后的选择。读数依次为共同落空之前、之后、随后八次及时之后。恢复值 0 为没有下降，1 至 8 是首次恢复时所需及时次数，9 是八次后仍未恢复。比较时将同一四人组的观察者、三种童年与全部分支绑定。g_transfer 再用封存的参数和另一个纹理复问，同一问题须与前一步吻合。

## 继续同一条生活

[主档索引](../window/results/continuations.csv) 每行是一个批次的一种童年。完整的 42 行含 12301 批 609 号的三个独居展例。每行七份文件都在本目录 results 下。按批次、童年与出生编号寻人，保留组内顺序、原搭档和眼前的世界。下面只读档，时钟为下一个选择开始时的绝对刻。

~~~python
from g_life import OUT, restore, token, readnp, indices, DAY

seed, arm = 12908, 'stable'
p, minds, eyes, network, lamps, room = restore(seed, arm, OUT)
gesture = readnp(OUT/'gesture'/token(seed, arm))
indices(seed, p.ids, gesture['ids'])
assert p.tick == room['tick'] == gesture['tick'] == 632 * DAY == 91008
i, = (p.ids == 534).nonzero()[0]
~~~

下一段沿用 [g_life.run](g_life.py) 的接法，Household 继承 room 和 eyes，手势学习接 gesture，旧网络、灯和花况分别从对应末档继续。保留未结算的观察、刚收起的盘子和消化队列。保存到新的阶段目录。第 800、968 天的轮换副本和全部受控岔路留在各自目录。

在 [window](../window/) 目录运行下列命令，核对第 366–632 天系列档案并重建 003 的总回放。需要 A–D 各章提取的 scenes.json、E–G 的原始记录，以及 F 延长观察的提取结果。

~~~powershell
python -B series_audit.py
python -B late_scenes.py
python -B gallery.py
~~~

[逐阶段档案校验](../window/results/series.csv) · [离线复盘](../window/results/伊甸园-003复盘.html)
