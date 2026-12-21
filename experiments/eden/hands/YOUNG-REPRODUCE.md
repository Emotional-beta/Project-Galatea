# 004-A　两代人的时钟、档案与复现

[研究报告](YOUNG-RESULTS.md) · [观察方案](YOUNG.md) · [设计与出生清单](results/young/design.sha256) · [观察与独立操作代码清单](results/young/implementation.sha256)

## 复现顺序

沿用本地 Python 3.13.5、NumPy 2.3.4、Numba 0.62.1、PyTorch 2.9.0 CPU。需要 001-P 程序与原权重文件、[长辈第 653 天主线](REPRODUCE.md)及清单指向的文件。请在独立工作副本的 hands 目录复现。Windows 下保留原始换行、路径分隔符。同名 life.py 分属不同阶段，出生与后续用独立进程。

~~~powershell
python -B meeting.py plan
python -B birth.py
python -B meeting.py continue --workers 6
python -B -m unittest -v test_young
python -B young.py plan
python -B young.py watch
python -B young.py test
python -B young_score.py
python -B young_audit.py
python -B view_young.py
~~~

先封存分配、时钟、阈值和出生方案，再生成独立孩子及所有长辈的自然轨迹。之后封存读写视觉、操作和统计的代码，才向孩子呈现画面。watch 先检查两批观察门槛，test 再检查同一份记录。自然长辈有完成记录时会跳过，完整重建用不含 results/young 的副本，重建后以数组内容比较。新增脚本不向旧实验写入。

| 世界时间 | 世界刻 | 孩子生命秒 | 事件 |
|---|---:|---:|---|
| 第 654 天 08:00 | 94032 | — | 长辈第 653 天末档 |
| 第 654 日程日的次晨 05:20 | 94160 | 0 | 新生 |
| 第 655 天 08:00 | 94176 | 9,600 | 童年 960 轮结束 |
| 第 655 天 20:00 | 94248 | 52,800 | J 结束 |
| 第 656 天 08:00 | 94320 | 96,000 | K1 结束，Days 个人刻 0 |
| 第 659 天 08:00 | 94752 | 355,200 | 个人刻 432，开始观测 |
| 第 660 天 08:00 | 94896 | 441,600 | 个人刻 576，隔夜测试 |
| 第 661 天 08:00 | 95040 | 528,000 | 个人刻 720，下一次选择 |

日程日以 08:00 为界。长辈正常生活与子代单向观察使用同一刻。每刻从孩子动作前站位确定视野，按该刻睡眠状态遮蔽，取得同期长辈实际触动及篮况变化。由于孩子当日没有装置可用，旁观只写独立视觉页，四组在操作前可共用同一条身体轨迹。没有对长辈回传的通道。窗外看见的面板是长辈装置的局部投影，次日是孩子自己院内规则相同的装置；测试原处与换位指投影在小院的坐标。未把长辈原院并入孩子的 5×5 小院。

## 归档

以下相对路径起点为 results/young，文件名为各自的童年和批次。查人的键为批次、童年及出生编号。旧档以 ids 查行；新生三批的行号均与出生编号一致。

- [elders.csv](results/young/elders.csv) 为长辈 42 份批档，natural/elders 下有第 660 天末八类主档和逐刻日志。装置的 side 与窗方向不同。[assignment.csv](results/young/assignment.csv) 只供布置环境和分组，cluster 表示长辈原配对。
- birth 下 child 保留出生参数、童年动作编码与交接状态，J、K1、log、days 和 audit 分别保存两段院子、逐刻日志、独立日常起点和交接核对。natural/children 的 before 在见工具前，morning 在隔夜测试前，trace 含共同日常轨迹及视野核查数据。
- observation/projection 是未遮挡的同期环境切片。solo、fruit、motion、full 各自的 pages 只留可见信息。每人 96 帧，观察 84 刻，余位空白。睡眠中不更新，容量按帧数计算；本轮没有考查遗忘速度。−9 为不可见，手接触 −1 为左、1 为右、0 无接触。部件偏转 1 为转、−1 为拉、0 未动。果篮 −1 为空，0/1 为两种果子。形状、手位置和机械变化投影见 [sight.py](sight.py)。
- [coverage.csv](results/young/coverage.csv) 每条个人历史一行。opportunity 为同一可视条件下完整目睹两步与落果且之后睡过。left 表示在完整条件看到两步接触及落果后走出视野，作为同一身体的分组属性，四组沿用。
- test/{old,moved}/{solo,fruit,motion,full} 下分别存 body、tool、raw。tool 的 pages 只存本人的触动，时间为个人刻。raw 的 other 和 counts 是从独立观测帧算出的预测与计数，prob 是各刻转、拉、其他的无条件概率，无操作机会时全零。op、phase 含义同长辈。[archives.csv](results/young/archives.csv) 给出各分支终点与文件摘要。
- [people.csv](results/young/people.csv) 9,216 条分支记录，first_prob 是第一次可操作时有效第一步的概率，first_conditional 是再以动手为条件的概率。wait_minutes 是从第 660 天 08:00 到首次动手，minutes_to_drop 是从首次动手到首次落果刻末。未发生者留空。当天未动手者也在全组分母中。
- [summary.csv](results/young/summary.csv) 为全员、可比机会与实际观察者三种口径，[contrasts.csv](results/young/contrasts.csv) 给出按长辈原搭档聚类的配对差与区间。[angle.csv](results/young/angle.csv) 和[三个片段](results/young/examples.csv) 为机制核查。其中 turn_correct_if_touch 表示有效起手概率，不限定哪一步有效。首次操作后的回放只摘取到第三个后续时刻，整天记录在 raw。

## 同步读取第 660 天末

~~~python
from meeting import MAIN, OUT, token
from elder import read_world
from g_life import readnp, digest
from daylife import Days

elder = read_world(12307, "change", MAIN)
name = token(46501, "stable")
folder = OUT/"test"/"moved"/"full"
body = Days.load(folder/"body"/name)
tool = readnp(folder/"tool"/name)
sight = readnp(OUT/"observation"/"full"/name)
assert tool["body_hash"] == digest(folder/"body"/name)
assert tool["observation_hash"] == digest(OUT/"observation"/"full"/name)
assert elder[0].tick == tool["tick"] == 94320+body.tick == 95040
i, = (body.ids == 34).nonzero()[0]
~~~

这里选取 34 号开放、换位的档作读档示例。继续有装置的生活须同时恢复本人的装置状态与视觉页，沿用原来的未完成触动和库存。Test 构造器用于从空篮开始的独立测试，不能直接用于续接末档。
