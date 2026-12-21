# 004-B 续测　归档与第 684 天入口

[结论](FOLLOW-RESULTS.md) · [方案](FOLLOW.md) · [设计清单](results/follow/design.sha256) · [实现清单](results/follow/implementation.sha256) · [结果清单](results/follow/end.sha256)

## 复现

从[第 662 天末](SEQUENCE-REPRODUCE.md)的完整工程副本开始，沿用原环境和目录结构。工作路径 experiments/eden/hands，复现副本中 results/follow 开始时为空。保留原版文件的换行。重建存档以数组内容比较。

~~~powershell
python -B -c "from elders_follow import *; from sequence_b import IMPL,snapshot; check_snapshot(B/'end.sha256');check_snapshot(IMPL);assert not LOCK.exists();snapshot(LOCK,[ROOT/'FOLLOW.md',ROOT/'elders_follow.py',B/'end.sha256',IMPL,B/'archives.csv',B/'elders.csv',B/'people.csv',B/'morning.csv',B/'followup.csv']);print(END)"
python -B elders_follow.py --workers 6
python -B -m unittest -v test_follow
python -B follow.py plan
python -B follow.py run --workers 6
python -B follow_score.py
python -B follow_audit.py
~~~

先封存研究方案、旧档索引和长辈代码，接续长辈自然生活。封存子代模拟与统计实现后接续五个配对分支。最后两条命令只读取已存生活，生成统计、审计与摘要。不要在旧档上覆盖生成。

## 现场

下列路径以 results/follow 为起点。长辈第 662 天末 42 批共 5,091 条历史，孩子 384 个出生身份各有三种童年，每种五个分支共 5,760 条。起始世界刻 95328，子代个人刻 1008、年龄 700800 秒。结束世界刻 98352，子代个人刻 4032、年龄 2515200 秒。日程日从 08:00 起算。

- [elders.csv](results/follow/elders.csv) 指向 natural/elders 的八类个人档案和逐刻记录，保留 70 条未决动作及 2,853 个有果篮。
- [archives.csv](results/follow/archives.csv) 列出 test/linked、test/short、test/split、diagnostic/masked 和 diagnostic/frozen 的 body、tool、raw 与摘要。前三支从第 662 天各自的同名终点继续。masked 继续原诊断，旧的遮页时间沿用，新出现的事件取正常分支的对应时刻，核对遮页前两边逐刻一致。frozen 从第 662 天连放末档分出，fixed_own 只供读取对照，亲历仍逐刻记录。所有旁观档仍在 results/sequence/playback 下，两份诊断都用原 linked 的视觉页。
- [follow.py](follow.py) 复用原 Yard。恢复装置 last 与记忆 opened 时分开读取。第 662 天末连放分支 40 条动作记忆尚未结束、15 条器具待下一步。第 683 天末相应为 21、10，另有 1,009 个篮子有果。每日原有食物互换按进食当刻的种类核对，次日到账用前日留存的消化队列，检查跨日库存、负荷、个人时钟、体力收支与原有树换位。raw 含 3,024 刻，fertile 每天一列。第 662 天的原始轨迹另在 results/sequence 中。
- [people.csv](results/follow/people.csv) 的 entry_copy、entry_omit、fixed、linked_copy、linked_omit 表示正常连放支的入口与配对标识。eligible、novel、returned、next_* 只用于连放与单页诊断。next_tick 是下一段起点，−1 表示截至终点尚未发生。stable 和 relapse 分别是末周最后三段跨日直接成功、末周任何一次完整照做。两项可同时发生。分支的 attempts、direct、copies 等总量只统计第 663 天起的新起点。先照做再省略的检验从第 662 天连算。
- [summary.csv](results/follow/summary.csv) 给出两批分层计数，[contrasts.csv](results/follow/contrasts.csv) 的差为正常减诊断，[gates.csv](results/follow/gates.csv) 保留两项预定联合判断。按同一原搭档聚类，初测复测分开，不能将 5,760 条分支当成独立出生身份。
- [calendar.csv](results/follow/calendar.csv) 是连放组逐日统计。days 和 bouts 子目录下以童年及种子索引逐人逐日、逐段操作。0 转轮，1 拉柄，读取 ops、pattern 等字段需保留前导零。[paths.csv](results/follow/paths.csv) 摘出上轮已省略成功及固定入组者的配对路径。[next.csv](results/follow/next.csv) 记录下一段两种办法首次需要不同操作的那一刻，at_choice 说明是否实际走到分岔。equal_positive 表示两动作概率差小于 1e−12 且都高于未获得补给预测时的 1/6 基线。这项解释性核查使用原日志。

## 只读示例

~~~python
from follow import OUT, COMMON, END, Days, restore, branch, readnp, token, check_snapshot, digest
from elder import read_world
check_snapshot(OUT/"end.sha256")
elder = read_world(12908,"stable",OUT/"natural"/"elders")
folder = branch(OUT,"linked")
name = token(46501,"stable")
p = Days.load(folder/"body"/name)
t = readnp(folder/"tool"/name)
eyes = readnp(COMMON/"linked"/name)
assert digest(folder/"body"/name)==t["body_hash"]
assert digest(COMMON/"linked"/name)==t["observation_hash"]
m = restore(p,t,eyes,"linked")
assert elder[0].tick==t["tick"]==p.tick+94320==END==98352
i, = (p.ids==65).nonzero()[0]
~~~

第 684 天还没有开始。物理与记忆状态按分支留存，后续接续可使用 Continue 构造器。未指定跨分支唯一主线。
