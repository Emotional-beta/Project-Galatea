# 004-A　长辈练习与第 654 天入口

[事前方案](ELDER.md) · [封存清单](results/elder/plan.sha256) · [配置](elder.json) · [基础入口](../unmet/REPRODUCE.md)

在本目录运行，使用 003-G 的 Python 3.13.5、NumPy 2.3.4、Numba 0.62.1。需要保留 003-G 本地七类主档及旧程序依赖的参数文件。所有路径从脚本定位。入口清单沿用原 Windows 换行和路径分隔符。

~~~powershell
python -B -m unittest -v test_elder
python -B elder.py plan
python -B elder.py all --workers 7
python -B score.py initial
python -B score.py all
python -B evidence.py
~~~

测试使用指定位置、体力和抽签的临时副本。用两次连续触动中的第一下切开档案，重读后与连续运行核对身体轨迹、观察与各记忆末档。关闭新操作时核对旧行动链。测试期间曾发现室内路线以门外坐标算距离，必须在判定触手可及前排除室内。已在封存前修正。复跑可降低 workers。原执行一次性分配全部副本，初测档齐备时即可算 initial。脚本逐份检查 done 中的摘要并跳过已完整保存的世界。完全重建时使用独立目录副本，保留 plan.sha256，新的 results/elder 下从空白的 main、reverse 开始。初测、复测均以同一份封存设置运行。evidence.py 只读现有轨迹和存档，用于交接、摘取预定案例和核对计数。

## 读数

[life-all.csv](results/elder/life-all.csv) 的每行对应一批、一种童年、一个世界，含完整文件摘要。main 是第 633–653 天的主线，reverse 在起点交换装置规则，609 号独居展例只有主线。[continuations.csv](results/elder/continuations.csv) 含八种档的相对路径、边界时钟和各批补给情况。下列目录相对于 results/elder/main 或 reverse。

| 文件夹 | 读法 |
|---|---|
| body、minds、eyes、network、lamps、room、gesture | 接续 003-G，按 ids 原序与 mate 行号查本人及原搭档。保留窗口、餐值、体力、原院、尚未完成的观察和装置冷却。 |
| tool | 装置的 site、side、kind、rule、basket 和本人的 last、pages、head。side 是安装方向，窗口方向仍从 eyes 读。last 非负代表上一刻动了第一下；下一刻若中断就复位。pages 为最近 16 段双触动，head 是下一写入位置。fruit 为 −1 表示看见空篮，0/1 为本人看到的果种。 |
| trial | 每人一行、每刻一列，tick = begin + 列号。phase 为 −1 无操作机会、0 可起手、1 可继续。op 为 −1 未动手、0 转、1 拉。drop、eat 为本刻落果与吃篮。loaded、stock、close 为动作前的篮中有果、该类总数、是否在范围内。energy 是刻末体力，need 只在可操作时记录。p0、p1 为两动作无条件概率，剩余质量留给旧活动。draw 为独立抽签。probe、flip、blank、full 依次为读本人末档、交换记录的两步、清空、消除缺口的离线分布，列为转、拉和原活动。 |
| raw/main、raw/old、raw/relay、events/main、bites、forks | 沿用 G 的原始记录。raw/main 中 specific 新增 28 转和 29 拉，act 仍是旧运动网络用的粗编码，操作在该编码中与其他原地活动同为 10。food 是消化到账，吃果当刻看 specific 的 11/12。 |
| done | 每个世界的完成记录与文件摘要。 |

[people-all.csv](results/elder/people-all.csv) 保留每条个人历史，master 为掌握，both 为同一历史两支都掌握。reason 按从未尝试、练习未落果、检验没尝试、没睡过、未满五次、前五次不足四次成功、成功仅一天的顺序记录首个不满足条件。minutes_to_drop 与 burn_to_drop 从第一次触动开始到第一次落果结算，含中间其他活动，burn 计总消耗。未成功者留空。[summary-all.csv](results/elder/summary-all.csv) 在每组主线按全部及两种正确起手分别列结果。rule=0 表示先转，1 表示先拉。tried 为尝试者口径，all 为分配口径。turn_delta 与 both 成对计算，取一个分支即可。独居行不参与区间。[cases.csv](results/elder/cases.csv) 列出指定个案，next_act 取自 specific，eaten 为同一枚落果实际入口时间。日程日从 08:00 开始。

## 接同一个人

~~~python
from elder import OUT, read_world, Orchard
from device import DAY

seed, arm = 12307, "change"
p, minds, eyes, net, lamps, room, gesture, tool = read_world(seed, arm, OUT/"main")
assert p.tick == 653*DAY == 94032
i, = (p.ids == 381).nonzero()[0]
~~~

后续沿用 Orchard(p, steps, eyes, room, tool) 和 elder.archive，输出到新目录。工具第八份与身体摘要绑定，随同旧七份使用。新的研究分支若需要复问本轮的固定体力条件，从本轮 trial 的 ref_energy、ref_incoming、ref_belief 读，Orchard 每次构造时的 ref 是当次接入的身体。计时、补给和未完成的操作从原处往前走。
