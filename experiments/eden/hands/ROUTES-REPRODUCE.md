# 004-B　同起点操作比较与第 768 天入口

[预定方案](ROUTES.md) · [接档摘要](results/routes/design.sha256) · [实现摘要](results/routes/implementation.sha256) · [末档摘要](results/routes/end.sha256)

从[第 746 天末档](TIMING-REPRODUCE.md)所在工程的独立副本复现。沿用原环境，保留路径和换行，工作目录 experiments/eden/hands。重建副本的 results/routes 起初为空。先锁方案，长辈接续后锁子代计分与实现。已有存档直接使用下方只读入口。

~~~powershell
python -B -c "from elders_routes import *;from meeting import snapshot;check_snapshot(B/'end.sha256');check_snapshot(B/'implementation.sha256');assert not LOCK.exists();snapshot(LOCK,[ROOT/'ROUTES.md',ROOT/'elders_routes.py',B/'end.sha256',B/'implementation.sha256',B/'archives.csv',B/'elders.csv',B/'coverage.csv',B/'bridge.sha256',ROOT/'results/lag/people.csv']);print(END)"
python -B elders_routes.py --workers 6
python -B -m unittest -v test_routes
python -B routes.py plan
python -B routes.py run --workers 9
python -B routes_score.py
python -B routes_audit.py
python -B routes_view.py
python -B routes_trace.py
~~~

## 存档

[事后时序核查](results/routes/trace.sha256)单独保存。[第 40 分钟末的分组](results/routes/step5_counts.csv)先区分是否进食，仍未吃的再按距离和持物分组。step5 表示第 5 刻行动前。

- [长辈](results/routes/elders.csv) 42 批在 results/routes/natural/elders。[孩子](results/routes/archives.csv) 27 批在 natural/children 的 linked、short、split 各自同名目录。视觉档仍在 results/sequence/playback。日程从 08:00 起算，一天 144 刻。第 767 天末的下一刻为 110448，孩子个人刻 16128，年龄 9772800 秒。
- [配对实现](routefork.py)在执行第一下之前读取主线的触碰概率总和。恢复到当刻补给前库存后再从本刻开始运行独立副本。两边都调用原有身体和选择机制。每个窗口另重放一次原抽值。自然支与副本中的动作均按当刻概率重新核对。所有临时结果只在 paired 下，续档使用 natural。
- [覆盖](results/routes/coverage.csv)保留所有连放成长经历，starts 是自然生活新起点，eligible 为窗内不再补给的起点。[逐次记录](results/routes/events.csv)的 file、row 对应 paired 下同名 npz 中从 0 起算的行。main 与 alt 是从本次开始到连续首次成功的触碰数，0 指中断，−1 指窗末仍未完成。main_ops、alt_ops、pattern 以字符串读取，0 为转轮，1 为拉柄。pair 为两步对任意成功四步，exact 还要求四步与本人对应长辈原序列一致。fixed 是最初只有连放支跟做的经历。
- main_ 与 alt_ 各含 12 刻 op、drop、eat、trace、pos、full、d、holding、phase、prob、draw。trace 通道 5 为行动，11 和 12 表示进食，通道 6 为刻末体力，12 为实际到账。expected 为本人两格预期，due 为核验用的既往进食队列。事件表中 two 与 four 按走法重排。meal、gain、tray、tray_gain、recover 分别为首餐、该餐到账、篮中首餐、该篮餐到账、起初已饿时首次恢复。以刻末计，1 至 12，13 表示未见。old_gain 单列旧餐首次到账。low 用分钟，pain 为累计饥饿负担，minimum 为 12 个刻末中最低体力。
- [结局计数](results/routes/counts.csv)包括中断和其他走法。[个人均值](results/routes/individual.csv)、[分组](results/routes/summary.csv)及[主检验](results/routes/gates.csv)的时间均为分钟，未发生取 120，故在第 12 刻发生和未发生在截尾差中相同。missing 单列未发生数。差为四步减两步，positive、tie、negative 为按事件计的正差、零差、负差。均值和区间按成长经历等权，按长辈原搭档整簇重抽。near 指无在途且体力低于 36，low 与 cross 是其中低于 34 和至少 34 的两层。favored 指本人预期篮中这种果子比另一种补给高。

## 只读入口

~~~python
from routes import OUT, END, COMMON, target, token, Days, readnp, check_snapshot, digest, restore, LagTape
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
assert elder[0].tick==t["tick"]==p.tick+94320==END==110448
m = restore(p,t,eyes,"linked")
tape = LagTape(p,t,END,END)
~~~

接续时恢复工具与身体的未决事务、亲历及预测页，为新时间段预留感受记录。上面只读代码没有推进时间。
