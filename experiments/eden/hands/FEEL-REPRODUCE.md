# 004-B 身体预测　归档与第 705 天入口

[本次预案](FEEL.md) · [设计摘要](results/feel/design.sha256) · [子代实现摘要](results/feel/implementation.sha256) · [末档核对](results/feel/end.sha256)

## 重建

在[第 683 天末](FOLLOW-REPRODUCE.md)的独立工程副本中，沿用旧版 Python 环境，工作目录 experiments/eden/hands。重建副本的 results/feel 从空目录起步。保留旧档换行和路径，重建后的压缩文件可按数组内容比较。

~~~powershell
python -B -c "from elders_feel import *; from meeting import snapshot; check_snapshot(B/'end.sha256'); check_snapshot(B/'implementation.sha256'); assert not LOCK.exists();snapshot(LOCK,[ROOT/'FEEL.md',ROOT/'elders_feel.py',B/'end.sha256',B/'implementation.sha256',B/'archives.csv',B/'elders.csv',B/'people.csv',ROOT.parent/'days'/'tomorrow.py']);print(END)"
python -B elders_feel.py --workers 6
python -B -m unittest -v test_feel
python -B feel.py plan
python -B feel.py run --workers 6
python -B feel_score.py
python -B feel_audit.py
python -B feel_lag.py
~~~

前两条封存并接续长辈。子代实现完成后独立封存，再运行同一观察期内的四个分支。末三条只读已存轨迹，做统计、场景核对和[消化时序定位](results/feel/lag.sha256)。

## 状态和读写

世界刻 98352 至 101375。两代均停在下一刻 101376。孩子个人刻由 4032 走到 7056，年龄从 2515200 秒到 4329600 秒。日程日从 08:00 开始。时长 10 分钟为一刻。

- [长辈](results/feel/elders.csv)的 42 批档在 results/feel/natural/elders 下。[孩子](results/feel/archives.csv)的 36 批档在 test/linked、test/short、test/split 与 diagnostic/baseline。前三支承接相应的第 683 天末档，最后一支从同一 linked 身体和器具档接出。视觉页仍在 results/sequence/playback，按 source 取回。上一轮的遮页与旧页诊断留在原处。
- [预测器](sensation.py)对个人器具记忆逐页访问。候选完整序列须与当前已做前缀相容。每份旧经历从该前缀后的选择时刻起必须已度过 12 刻。对初始体力、睡压、两格本人预期补给分别用 18、0.5、18、18 为尺度，以 1/(1+标准化距离平方) 加权。把过去的相对变化接到当前状态，限制到体力 0–96、睡压 0–1。每一条预测曲线按相同时钟求 12 刻生理代价，再对样本加权。预测曲线均值另存。候选已经对应到序列首个不同动作，两侧原有最优值各至少有一个完整体验时才比较，同侧并列候选等权。原探索部分和选择其他动作的概率不变。可见的偏转、接触等只经原有观察页间接影响器具预期，不能提供身体样本。
- 原身体和网络在 body，器具与个人页在 tool。sensory_start 对应 16 个环形位置及最后一个未闭合片段。sensory 的每个片段从操作前的状态开始，四列依次为体力、睡压、本人两格预期补给。预期只在可作动作决定的刻需要，其余未采集处、未来和空页用 NaN。当前页的有效范围为从起点至 min(页末刻+13,101376)，含末端的状态。旧页起点早于本次观察则无新身体记录。
- raw 的 base 为同状态原概率，prob 为实际抽样概率，cost 为两边可比时的预期不适总量，无机会处为 NaN。predict 的 rows 按候选存放，id 为出生编号，tick 为决策前世界刻，depth 为已做步数，acts 前 size 项为完整候选，source 前 nsrc 项为个人旧页结束刻，weight 为对应权重，curve 为 12×2 预测，best 与 paired 给出是否原有最优、能否比较。
- [逐人结果](results/feel/people.csv)里 fixed 为先前 182 条，old_repeat 为其中末周仍照做的 105 条。possible 和 adjusted 是有比较机会和实际调整概率。first_diff 只在 baseline 行记录两个分支实际首次选不同动作的刻，−1 为无。按此定义读[汇总表](results/feel/summary.csv)的 changed_lives 列。bouts 按批次、童年列出操作段，序列请以文本读取，0 转 1 拉。第 683 天未完动作延续，分段只计本轮开始的动作段。
- [验证事件](results/feel/events.csv)从 baseline 取出，不靠预测改选。只核对实际完整做出的候选路径，排除未走完观察窗的时刻。盲预测为两侧候选平均，先在每侧原最优且有预测的路径间等权，再两侧等权。[逐人误差](results/feel/validation.csv)对每人同一童年的时刻先平均，[区间](results/feel/contrasts.csv)再按原长辈搭档聚类。[首次不同动作](results/feel/scenes.csv)与[比较机会](results/feel/exposure.csv)来自末次核对。

## 只读入口

~~~python
from feel import OUT, COMMON, END, Days, target, readnp, token, check_snapshot, digest, restore
from elder import read_world
check_snapshot(OUT/"end.sha256")
elder = read_world(12908,"stable",OUT/"natural"/"elders")
name = token(46501,"stable")
folder = target("linked")
p = Days.load(folder/"body"/name)
t = readnp(folder/"tool"/name)
eyes = readnp(COMMON/"linked"/name)
assert digest(folder/"body"/name)==t["body_hash"]
assert digest(COMMON/"linked"/name)==t["observation_hash"]
m = restore(p,t,eyes,"linked")
assert elder[0].tick==t["tick"]==p.tick+94320==END==101376
i, = (p.ids==65).nonzero()[0]
from sensation import Tape
import numpy as np
starts = t["sensory_start"]
origin = int(starts[starts>=0].min()) if (starts>=0).any() else END
tape = Tape(p,origin,END)
for row,col in zip(*np.nonzero(starts>=0)):
    start = int(starts[row,col])
    part = t["sensory"][row,col]
    n = int(np.isfinite(part[:,0]).sum())
    tape.sensor[row,start-origin:start-origin+n] = part[:n]
tape.sensor[:,-1,:2] = np.column_stack((p.y.energy,p.s))
~~~

这里的 restore 恢复器具记忆。示例只将尚能检索的身体过程装回到第 704 天末。未来若继续，应为新增时刻留出空间，保留未走满 12 刻的尾段。不能直接使用从第 684 天起空白的 start。
