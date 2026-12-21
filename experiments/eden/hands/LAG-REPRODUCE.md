# 004-B　消化预期与动作预测的复现

[预定方案](LAG.md) · [总体设计摘要](results/lag/design.sha256) · [子代实现摘要](results/lag/implementation.sha256) · [结果与末档索引摘要](results/lag/end.sha256)

## 重建

使用[第 704 天末](FEEL-REPRODUCE.md)工程的独立副本。沿用原 Python 环境和文件换行，从 experiments/eden/hands 运行。重建副本中的 results/lag 从空目录起步。压缩档按数组内容比较。

~~~powershell
python -B -c "from elders_lag import *; from meeting import snapshot; check_snapshot(B/'end.sha256'); check_snapshot(B/'implementation.sha256'); assert not LOCK.exists(); snapshot(LOCK,[ROOT/'LAG.md',ROOT/'elders_lag.py',B/'end.sha256',B/'implementation.sha256',B/'archives.csv',B/'elders.csv',B/'people.csv',B/'lag.sha256']);print(END)"
python -B elders_lag.py --workers 6
python -B -m unittest -v test_lag
python -B lag.py plan
python -B lag.py run --workers 8
python -B lag_score.py
python -B lag_audit.py
python -B lag_scenes.py
~~~

长辈独立接续。子代实现与主要计分代码封存后运行。末三条命令只读已存轨迹，最后一步生成[分歧后果记录](results/lag/scenes.sha256)。实验从世界刻 101376、个人刻 7056、年龄 4329600 秒起，到世界刻 104400 前，个人刻 10080、年龄 6144000 秒。第 726 天尚未开始。

## 输入与归档

[长辈](results/lag/elders.csv)42 批存于 results/lag/natural/elders。[子代](results/lag/archives.csv)45 批分别在 test/linked、test/short、test/split、diagnostic/previous 和 diagnostic/blind。前三支从第 704 天各自的档接续。后两支都从原 linked 分出。previous 沿用未分解的身体预测，blind 保留预测但不让它改变选择。实际旧档的 diagnostic/baseline 仍留在 results/feel 下。没有指定唯一后代主线。

[分解与接档代码](pending.py)使用当前个人页和对应 sensory 字段。每次选择用本人的旧页起点，取已经过去的前两刻内本人未预期进食补给时的体力增量中位数。两格预期正好分别对应当前刻末和下一刻末。在各段旧经历上，第一刻和第二刻共用这次身体的预期值，此后的变化由旧经历相应刻体力减旧经历第二刻末体力得到，再加到新的第二刻末体力上。没有读取真实消化量。样本长度、开始前缀和可读取时刻按旧模型校验。睡压的样本及加权预测保持原样。

- body 和 tool 保留当前身体网络、亲历、未完触动、篮况和附件。sensory_start 每人 16 个完整页槽加 1 个未结束页槽，−1 表示无身体记录。第一轴按出生编号，接续时按世界刻拼接。旧档未满 12 刻的尾段随生活继续填充。没有从研究日志恢复早已遗忘的身体样本。
- raw 的 base 是不读任何身体预测时的概率，prob 为实际使用概率。cost 在 previous 中为旧预测代价，其余为新预测代价，blind 不把它用于选择。predict 中 rows 的 curve、oldcurve 分别为新旧两小时轨迹，cost、oldcost 为两组预测中样本生理代价的加权均值。incoming 为选择时的两格预期，delta 为个人体力变化估计，source 为旧页世界结束刻，weight 为相似权重。实际第一处选择分歧之前核对两个分支的身体、原概率、位置和抽值。
- [逐人结果](results/lag/people.csv)和[汇总](results/lag/summary.csv)的 fixed 是固定 182 条，old_repeat 是其中上一轮末周仍照做的 95 条。first_diff 与 changed_lives 在 previous 行表示与 linked 实际选择首次不同的刻和历史数。adjusted 是相对未读取身体预测的原始动作概率发生过变化，不是新旧分支差。bouts 文件按批次和童年查找，序列以文本读，保留开头的 0。0 转，1 拉。
- [验证时刻](results/lag/events.csv)全部来自 blind 实际完整走过且有完整观察窗的路径。path、prior、pooled 分别为新、旧、同刻平均新预测的误差。early 为前两刻，late 为后十刻，during、after 按当前候选还要执行的动作数切开。[个人平均](results/lag/validation.csv)和[聚类区间](results/lag/contrasts.csv)按批次检验。[判断结果](results/lag/gates.csv)按预测、机会、行为顺序读。
- [首次分歧](results/lag/scenes.csv)每对两行，包括当时两个选项的预测、动作、实际结果。clock 为该刻起点，日程日从 08:00 起算。[前两刻核查](results/lag/paired.csv)按正常与静默分支列出两侧差异。操作开始后可能中断，首次不同的动作与最后是否完成整段分开看。

## 只读入口

~~~python
from lag import OUT, END, COMMON, target, token, Days, readnp, check_snapshot, digest, restore, LagTape
from elder import read_world
check_snapshot(OUT/"end.sha256")
elder = read_world(12908,"stable",OUT/"natural"/"elders")
name = token(46501,"stable")
f = target("linked")
p = Days.load(f/"body"/name)
t = readnp(f/"tool"/name)
eyes = readnp(COMMON/"linked"/name)
assert digest(f/"body"/name)==t["body_hash"]
assert digest(COMMON/"linked"/name)==t["observation_hash"]
assert elder[0].tick==t["tick"]==p.tick+94320==END==104400
m = restore(p,t,eyes,"linked")
tape = LagTape(p,t,END,END)
i, = (p.ids==65).nonzero()[0]
~~~

示例只读末档。以后若接续，LagTape 的最后一个参数需设置为新的结束刻，另按原分支保留 previous 标志与是否参与选择的开关。
