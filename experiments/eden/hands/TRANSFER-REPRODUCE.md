# 004-C　迁移实验复现与第 782 天入口

[预先方案及原论文](TRANSFER.md) · [设计摘要](results/transfer/design.sha256) · [实现摘要](results/transfer/implementation.sha256) · [结果摘要](results/transfer/end.sha256)

## 怎样复现

在保存了[第 767 天末档](ROUTES-REPRODUCE.md)的独立工程副本中，进入 experiments/eden/hands。保留原有环境、路径与换行，重建副本的 results/transfer 起初为空。使用原 Python 环境及 NumPy，保留断言。已有存档用下方只读入口。

~~~powershell
python -B -c "from elders_transfer import *;from meeting import snapshot,ASSIGN;check_snapshot(B/'end.sha256');check_snapshot(B/'implementation.sha256');check_snapshot(B/'trace.sha256');assert not LOCK.exists();snapshot(LOCK,[ROOT/'TRANSFER.md',ROOT/'elders_transfer.py',B/'end.sha256',B/'implementation.sha256',B/'archives.csv',B/'elders.csv',B/'coverage.csv',B/'trace.sha256',ASSIGN,ROOT/'young.json',ROOT/'elder.json']);check_snapshot(LOCK);print(BEGIN,END)"
python -B elders_transfer.py --workers 6
python -B -m unittest -v test_transfer_c
python -B transfer_c.py plan
python -B transfer_c.py run --workers 9
python -B transfer_score.py
python -B transfer_audit.py
python -B transfer_later.py
python -B transfer_scenes.py
python -B transfer_view.py
python -B -c "from transfer_c import *; snapshot(OUT/'supplement.sha256',[OUT/'end.sha256',*(ROOT/f for f in ('transfer_later.py','transfer_scenes.py','transfer_view.py')),*(OUT/f for f in ('week2.csv','week2_summary.csv','discordant.csv','subsequent.csv','scenes.json','004-C.html'))]); check_snapshot(OUT/'supplement.sha256')"
~~~

首次封存包含长辈接续实现和方案。子代运行前再封存[模拟与读取对照](transfer_c.py)、[逐人计分](transfer_score.py)和[配对统计](transfer_stats.py)。计分之后核对存档、读取第二周的动作概率、选取例子并生成离线页。逐批按文件摘要续跑，重建压缩档可核对内部数组。

[补充分析与回放摘要](results/transfer/supplement.sha256)与预定结果分开。transfer_later.py 读取第二周各自第一次能新开一段时的动作概率，以反序起手概率除以两种触碰概率之和，按长辈簇重抽 5,000 次，种子 404102。transfer_scenes.py 统计两支结果不一致的次数及反转后再次成功的情况。五个片段在看过结果后选取，均来自同档和同刻的两份轨迹。

## 第 782 天只读入口

~~~python
from transfer_c import OUT, END, COMMON, target, token, Days, readnp, check_snapshot, digest, restore, LagTape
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
assert elder[0].tick==t["tick"]==p.tick+94320==END==112464
assert (p.y.at==10982400).all()
m = restore(p,t,eyes,"linked")
tape = LagTape(p,t,END,END)
~~~

长辈保留 42 批原院生活及原搭档。孩子三个自然分支各 9 批，各自接续同名身体、工具和预测页。个人刻 18144，下一世界刻 112464。另两支读档时将 linked 全部替换为 short 或 split。新一天需要给体感记录留空间。 [长辈索引](results/transfer/elders.csv) · [孩子索引](results/transfer/archives.csv) · [核对表](results/transfer/audit.csv)

## 文件怎样读

- 自然生活保存在 results/transfer/natural 下。diagnostic 里 11 个分支来自同一份 linked 原档，不用于自然接续。原始旁观帧仍在 results/sequence/playback。工具记忆仍保留旧页。诊断支用开始时的 eligible 和条件名控制读取，若要复核诊断终点，使用 transfer_c.setup。身体预测的旧体感页与旧亲历同时被挡住。所有分支都能读新写入的亲历。
- [逐人结果](results/transfer/people.csv)由 condition、file、id 索引。按字符串读取 sequence，开头的 0 表示转轮，1 表示拉柄。rule 是原顺序的首动作，current 为本分支的实际首动作。old_order、opposite、same 分别表示第一段前两下为旧序、反序、重复。complete 统计连做两下，direct 统计这两下是否落果，bout 统计第一段是否在停手前落果。未动手、停下与时间窗未完分列。
- near 表示走入装置的可触范围或已在范围内。offer 表示有过新开一段的可选时刻，tried 为实际开始。first_offer、first_touch、first_drop、first_bite 是对应的世界刻，−1 表示未发生。first_bite 只算自己新一段操作落果后吃到的篮中果，旧果在 old_bite 单列。世界刻 t 的刻初时间为第 floor(t/144)+1 天，从当天 08:00 加上 t 除以 144 的余数乘 10 分钟，事件在刻内发生，耗时计算到刻末。
- probability 为首次可选时若决定动手，按旧序起手的条件概率。engagement 是转和拉的总概率。touch_prob 为实际首次触碰时选择旧序开头的无条件概率，touch_draw 为当刻抽值。新段与尝试分开，starts 只计中断后的首次触碰，attempts 还计一段内每次机械复位后重新伸手。ever 至少落果一次，again 至少两次，fresh 吃过至少一颗新落果。以第七天结束为界，week1、week2 各记录当周有无落果。
- wait_minutes 从窗口开始算到首次新落果，from_touch 从首次新动手算，burn 为这段时间全身消耗，attempts_to_drop 计尝试起点。未成功截至期末，未动手的后三项为空。avg_ 取各自有定义者的平均，success_median_ 限实际成功者。hungry 为体力低于 34 的累计分钟。preferred 以开始时孩子本人对两种果子的预期比较。
- [汇总](results/transfer/summary.csv)按组和分母列计数。[配对差](results/transfer/contrasts.csv)以百分点计，比较式中的减号与加号依次作用于各分支。eligible 为可布置者，all 为全部分配，offer 为四个主条件共同机会。95% 区间按长辈原搭档整簇重抽。[主检验](results/transfer/gates.csv)先判机会、次序和三项方向，再看初复测能否同时通过。其余比较用于解释来源。
- raw 的数组按个人、连续 2016 刻保存，时间轴不因午夜切断。pos、holding、full 和 d 为行动前状态，op 是工具选择，phase 为选择前机构阶段，负数表示没有该项。drop、eat 是当刻落果与吃篮中果，trace 保存刻末位置、手中物、体力、库存、树位、补给等，prob 与 draw 是转、拉、其他的概率和工具抽值。predict 的 rows 记录原有预测用到的个人页时间与权重。诊断分支和原院档的最终状态核对见[核查实现](transfer_audit.py)。
