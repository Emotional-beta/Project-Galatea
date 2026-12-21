# 004-B　复现与第 663 天入口

[结论与现场](SEQUENCE-RESULTS.md) · [研究设计](SEQUENCE.md) · [方案清单](results/sequence/design.sha256) · [实施清单](results/sequence/implementation.sha256) · [结案核对](results/sequence/end.sha256)

在单独的工程副本中从 [004-A 末档](YOUNG-REPRODUCE.md)复现。沿用原环境和完整目录，在 experiments/eden/hands 下运行。复现副本开始时 results/sequence 应为空。保留原路径分隔符和换行，核对重新生成的存档时按数组内容比较。原工作目录的封存文件须保留。

~~~powershell
python -B -c "from meeting import *; from clips_b import build; from young import CODE; check_snapshot(CODE); check_snapshot(LOCK); b=ROOT/'results'/'sequence'; assert not (b/'design.sha256').exists(); build(b/'clips.csv');snapshot(b/'design.sha256',[ROOT/f for f in ('SEQUENCE.md','clips_b.py','elders_b.py','elder.py','meeting.py','device.py','young.json','elder.json')]+[LOCK,CODE,ASSIGN,OUT/'archives.csv',OUT/'elders.csv',OLD/'life-all.csv',b/'clips.csv'])"
python -B elders_b.py --workers 6
python -B -m unittest -v test_sequence_b
python -B sequence_b.py plan
python -B sequence_b.py watch
python -B sequence_b.py test
python -B score_b.py
python -B audit_b.py
~~~

先封存研究设计、片源、长辈接续代码与旧档索引，按原程序接续长辈。再封存儿童实验代码与统计代码，运行观察日。观察机会过关才进入独处日。audit_b 只读逐刻日志与末档，检查全部孩子的归档、两条时间线、短段记忆及诊断副本，并导出片段和停止原因。所有 Python 命令均开启断言。

## 文件与时钟

以下路径从 [results/sequence](results/sequence) 起算。存档名为童年加出生批次，以 ids 查行。

| 下次选择 | 世界刻 | 个人刻 | 孩子生命秒 |
|---|---:|---:|---:|
| 第 661 天 08:00 | 95040 | 720 | 528000 |
| 第 662 天 08:00 | 95184 | 864 | 614400 |
| 第 663 天 08:00 | 95328 | 1008 | 700800 |

- [clips.csv](results/sequence/clips.csv) 的 start 为片源绝对刻，pattern 要按字符串读，保留开头的 0。0 转轮，1 拉柄。原始轨迹在 results/elder/main/trial 与 results/young/natural/elders/trial。5 位无片源的长辈保留，start 为 −1。
- [elders.csv](results/sequence/elders.csv) 对应 natural/elders 下 42 批长辈原院八类档案、事件、日志和逐刻试验记录。70 条有未结束的触动，2,858 条有篮中果。
- [morning.csv](results/sequence/morning.csv) 对应 playback 下观察日的共同身体、器具、逐刻日志和三种回放页。器具中的 observation_hash 指向观察日开始前的旧视觉页，分别用 morning.csv 的 linked、short、split 摘要取回观察结束后的视觉页。film 是布置，eyes 是当日可见帧，pages 是旧帧和新帧合并后可保留的 96 帧，observed 是读取出的变长片段。[coverage.csv](results/sequence/coverage.csv) 中 saw 为看全次数，left 为后来在清醒时走出观察带，stored 与 short 为可读到完整四下或单独两下成功，含旧帧。opportunity 还要求后来睡过。
- [archives.csv](results/sequence/archives.csv) 对应 test/linked、test/short、test/split 和 diagnostic/masked。分别是连放、只放后两下、分放和连放后屏蔽一条亲历。各有 body、tool、raw。诊断分支的 hide 是被遮页的绝对结束刻，−1 表示无遮。诊断页仍在原位置。连放组日末 15 条触动未完成、924 条有篮中果。每组保留原有时钟、位置、持物和进食队列。
- [people.csv](results/sequence/people.csv) 的 copy_tick、omit_tick、next_tick 为各段开始的世界刻，−1 表示未发生。eligible、returned、next_match、next_direct 只对应连放及读取诊断。raw 中 op 为工具动作，−1 是未触动，phase 为动作前物理状态，−1 表示无机会。prob 依次为转、拉、做别的。无机会全零。trace 第 5、6、12 列按零开始计，分别记录身体动作、刻末体力和本刻到账的营养。full 为动作前的篮况。
- [followup.csv](results/sequence/followup.csv) 以 tray 表示日末果子还在，no_offer 表示取食后无操作机会，returned 表示又动手。prior_short_own 依据起始亲历页和先前独立短段，short_seen 来自观察页。short_active_earlier 是从末档仍可读的更早记录核查，changed_prob 比较两份生活保存的动作概率。

## 只读入口

~~~python
from sequence_b import B, COMMON, END, Days, readnp, digest, token, check_snapshot
from elder import read_world
from episodes_b import Memory
check_snapshot(B/"end.sha256")
elder = read_world(12908, "stable", B/"natural"/"elders")
name = token(46501,"stable")
folder = B/"test"/"linked"
body = Days.load(folder/"body"/name)
tool = readnp(folder/"tool"/name)
eyes = readnp(COMMON/"linked"/name)
assert digest(folder/"body"/name)==tool["body_hash"]
assert digest(COMMON/"linked"/name)==tool["observation_hash"]
assert elder[0].tick==tool["tick"]==body.tick+94320==END==95328
memory = Memory(tool["own"],tool["head"],eyes["pages"])
memory.opened[:] = tool["opened"]
memory.prefix = [tuple(r["acts"][:max(0,int(r["size"]))]) for r in memory.opened]
i, = (body.ids==65).nonzero()[0]
~~~

这里仅取回记录。真正接续时必须分别恢复 last 物理状态和 opened 进行中的个人片段，两者可能不同。第 661 天的 Yard 构造器用于旧版末档，不能用它把末刻触动再写一次。第 663 天第一刻会触发 Days 原有的两棵树换位，器具位置、取食路线和个人可及性需要分开记录。没有指定跨条件唯一主线。
