# 003-F　复现与接续

[运行环境](../window/REPRODUCE.md) · [E 的七组末档](../recognize/REPRODUCE.md) · [主方案](PROTOCOL.md) · [生活清单](results/F-plan.sha256) · [岔路清单](results/F-choice.sha256)

工作目录为本目录。生活从第 520 天末接入，主线到第 576 天末，时钟 82,944。运行受控副本还需要 E 的 assay。使用独立工作副本重建同名输出。

~~~powershell
python -B -m unittest -v test_workshop test_f_analysis test_first test_routes test_sensitivity test_time
python -B f_life.py plan
python -B f_assay.py plan
python -B f_life.py initial --workers 4
python -B f_analysis.py initial
python -B f_first.py initial
python -B f_assay.py initial
python -B f_sensitivity.py initial
python -B f_life.py confirm --workers 3
python -B f_analysis.py all
python -B f_first.py all
python -B f_assay.py all
python -B f_sensitivity.py all
python -B f_time.py plan
python -B f_time.py initial --workers 4
python -B f_time.py confirm --workers 4
python -B f_time.py all
~~~

| results 下的目录 | 内容 |
|---|---|
| body、minds、eyes、network、lamps、room、gesture | 接续 G 时所需的七份同名档。room 含未完的盘、存放状态和按纹理索引的动作次数 |
| raw/main、events/main | 主生活和个人在看见手势前作出的预测。slot、cue 是本人和从本人方向看到的另一人的室内格。stowed 是收盘状态 |
| forks | i 是批内行号，j 是段内时刻。p 为选择概率，base 移除外观次数，absent 把对面的位置也遮去，u 为抽值 |
| bites | 按日首餐的身体、餐值、消化和睡眠信息。用实际营养量核对到账，决策仅用主观估计 |
| assay | 两份交叉归属的逐次经历、练习、两路的实际时间、预测、方向记忆、选择概率和实选。stay_p 与 mirror_p 后两维为过去的归属和今天所见 |
| time | 重新走到封存的自由时刻，从同一起点执行立即离开或花去十分钟。original 为原行动，leave 和 visit 同刻结算，choice 选择分支。此核查晚于原读数 |

动作习惯的合并公式见 [workshop.py](workshop.py)，岔路计算见 [routes.py](routes.py)。同一抽值复核只在相同选择顺序下解释。机会及存档见 [初测](results/life-initial.csv)、[复测](results/life-confirm.csv)。补充检验分别见 [重复观察](FIRST.md)、[路线敏感性](SENSITIVITY.md) 和 [十分钟](TIME.md)。

## 对两位搭档都按自己的日程生活的补测

先完成 [E 的 336 天轮换](../recognize/REPRODUCE.md)，包括输入登记、long/checkpoints/6 及对应原档。[生活方案](EXTENDED.md) · [生活清单](results/F-extension.sha256) · [分析清单](results/F-extension-analysis.sha256) · [归属交换清单](results/F-attribution.sha256)

~~~powershell
python -B -m unittest -v test_visiting_shop test_extended_analysis test_attribution test_draw test_history
python -B extended_life.py plan
python -B extended_life.py initial --workers 6
python -B extended_analysis.py initial
python -B extended_life.py confirm --workers 8
python -B extended_analysis.py all
python -B f_attribution.py plan
python -B f_attribution.py initial
python -B f_attribution.py all
python -B f_draw.py
python -B f_history.py plan
python -B f_history.py initial
python -B f_history.py all
python -B trace_history.py
python -B long_scene.py
~~~

每组在 texture 和 pooled 分别生活 168 天，分三段，每段 56 天。以 results/extended 为根目录，每个分支的 1、2、3 文件夹内有相应七套个人档，physical 记录逐刻动作和位置，partner 按日取，receipt 核对本段和上一段输入。events/texture 和 events/pooled 是本轮所有门口事件，包含切换时刻供核查。原始文件夹留在本地，统计表位于上一层 results。

- 根据 [统计程序](extended_analysis.py)，在相同位置各取两种纹理最早的等量次数。将两段不同生活都用同一种外观动作规则读出。合并组在生活时合并外观，在这个事后比较时仍保留了可分的观察日志。
- [旧动作归属](ATTRIBUTION.md) 的想法来自首批 811 号。交换范围和读数程序在统计复测的这一问题前固定。last、yesterday、penultimate 三组有重叠。归属事件表中 tick、home_tick、guest_tick 为绝对刻。action 及 choice 采用 0 左、1 右、2 向上出门、3 向内、4 伸手、5 停留。
- [抽签核查](f_draw.py) 发现部分抽值下去留变了但概率不变，故另列概率变化、抽值下的改变及交集。在相同抽值下，若将出门区间记作 I、J，抽签翻转的理论概率为两段长度之和减去重叠长度的两倍。出门概率差的绝对值只是两段长度之差的绝对值。
- [回到两次见面时](HISTORY.md) 是查阅抽签结果后的追加核对。[方案与统计摘要](results/F-history.sha256) 固定了 f_history 的程序。记录原先动作第一次出现差异的时刻，遇到较早分歧就截止。
- [四例身体重走](trace_history.py) 用相应 56 天段之前的完整批次末档，经过先前两次视觉干预，到第一处改选为止。[摘要](results/f-trace-history.csv) 之外，branches/history 保存两种局部观察、当时的动作分布、抽签、最后身体位置和来源摘要。可用 --seed 26606 等重走单例，四份档案齐备后 --summarize 汇总。第一次核对 22 号时将原地停留当作移动查表，修正位置检查后重走该批。另一路伸手网络只在看到盘可用时更新，末次标作 offline 表示收盘时额外复问，未写入学习器。
- [逐帧个案](results/long-scenes.json) 包括 811、30 和 39 号的相遇。下一轮仍从上方第 576 天末的主档接续。
