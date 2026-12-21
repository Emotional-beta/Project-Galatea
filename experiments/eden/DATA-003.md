# 003　实验记录与接续索引

[研究复盘](../../003复盘.md) · [七章回放](window/results/伊甸园-003复盘.html) · [第 632 天主档](window/results/continuations.csv) · [所有记录及 SHA-256](window/results/inventory.csv)

本轮记录保存在项目本地的七个实验目录中。索引收录 8,531 份输出，共 4,869,842,540 字节。其中 8,315 份是压缩数组。索引中的 path 从本目录 experiments/eden 起算。各目录下的 README、方案、程序与运行日志单列在索引范围之外。完整复现时保留每轮的代码、方案和 results 下的 .sha256 文件，另准备 [002-I 的起始个人档](nightfall/REPRODUCE.md)。

| 实验 | 日常主线 | 复现入口 | 索引文件数 | 大小约 MB |
|---|---|---|---:|---:|
| [A　窗的另一边](window/README.md) | 第 367–380 天 | [窗口与原院](window/REPRODUCE.md) | 235 | 114.0 |
| [B　我动了以后](response/README.md) | 第 381–408 天 | [实时、单向、录像、改起步](response/REPRODUCE.md) | 524 | 579.5 |
| [C　谁拨动了它](relay/README.md) | 第 409–436 天 | [亮灯与断线](relay/README.md#复现及接续) | 341 | 393.4 |
| [D　长桌上只剩一件](table/README.md) | 第 437–464 天 | [共用、各用、不开门](table/README.md#复现) | 470 | 446.8 |
| [E　隔天又见到你](recognize/README.md) | 第 465–520 天 | [个人预测与轮换](recognize/REPRODUCE.md) | 3,033 | 1,351.5 |
| [F　事情做完以后](afterwork/README.md) | 第 521–576 天 | [收盘、岔路、时间与历史重走](afterwork/REPRODUCE.md) | 3,329 | 1,261.9 |
| [G　这次没有等到](unmet/README.md) | 第 577–632 天 | [落空、恢复与下一日入口](unmet/REPRODUCE.md) | 599 | 722.8 |

## 哪份是她的生活

从 [002-I 末档](nightfall/results/continuations.csv) 接入，每个阶段在自己的 results 下保存同名主档。原有身体和心智之外，A 增 eyes，B 增 network，C 增 lamps，D 增 room，E 增 gesture，F 扩充 room。接续时要同时带上已有的各类档案。第 632 天有 42 行，每行七份文件，读档和时钟示例见 [G](unmet/REPRODUCE.md)。[系列表](window/results/series.csv) 按阶段和童年给出存活、能量、时间及文件摘要。

- 主生活用同批出生编号相邻的固定配对。文件名中的 stable、replay、change 是童年历史。A 的 raw、B 的 raw/live 与 raw/full、C 的 raw、D 的 raw/shared、E 至 G 的 raw/main 查日常。609 号的三种独居生活在对应的 12301 批。
- E 的来访副本从 D 末档另走。recognize/results/long/checkpoints/1 至 6 是第 465–800 天的六段。F 中 afterwork/results/extended/texture 和 pooled 再各走三段，共到第 968 天。两路都在各自的 physical 保存身体位置、动作与公共桌状态。段间输入、输出和上一段档案逐项核对。
- 改起步、改线路、改眼前人的外观、交换旧记录和控制早晚次序均在各轮独立目录。F 的四段批次重演在 afterwork/results/branches/history。定位单人用批号、童年、出生编号，先在 ids 中找行号。除文件另有说明，绝对刻从 0 开始，每个日程日 144 刻、起点 08:00。

## 核对

在 window 目录运行。第一条从现有主档重建系列表和接续表。第二条按已封存的本地输出清单检查文件集合、字节数及摘要。只核对输出时可以直接执行第二条。

~~~powershell
python -B series_audit.py
python -B archive_index.py check
~~~

[索引程序](window/archive_index.py) 在生成本轮清单时比对了 109 个现行计划中的文件引用，按原记录另做 5,586 次摘要比较，涵盖第 632 天的 294 份接续档以及 E、F 各 234 个轮换分段。保留的旧版计划用于说明修订过程。完全重新运行时，在新副本按 A 至 G 顺序执行，最后在没有旧 inventory.csv 的新输出目录用 `python -B archive_index.py capture` 建立这一轮的清单。运行秒数、时间戳和压缩档字节可能随环境变化，跨次研究比较请使用个人编号、动作、时钟及统计读数。
