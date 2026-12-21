# 004-B　可取时间干预与第 747 天入口

[预先方案和论文依据](TIMING.md) · [总体方案摘要](results/timing/design.sha256) · [实现摘要](results/timing/implementation.sha256) · [结果摘要](results/timing/end.sha256)

## 复现顺序

使用[第 725 天末档](LAG-REPRODUCE.md)的独立工程副本，沿用原环境。从 experiments/eden/hands 工作目录运行。重建副本的 results/timing 起初为空，保留旧文件换行和路径。压缩文件重建后可按数组内容核对。

~~~powershell
python -B -c "from elders_time import *; from meeting import snapshot; check_snapshot(B/'end.sha256');check_snapshot(B/'implementation.sha256');assert not LOCK.exists();snapshot(LOCK,[ROOT/'TIMING.md',ROOT/'elders_time.py',B/'end.sha256',B/'implementation.sha256',B/'archives.csv',B/'elders.csv',B/'people.csv',B/'scenes.sha256']);print(END)"
python -B elders_time.py --workers 6
python -B -m unittest -v test_timing
python -B timing.py plan
python -B timing.py run --workers 9
python -B timing_score.py
python -B timing_audit.py
python -B timing_bridge.py
python -B timing_view.py
~~~

先封存总方案与长辈代码，再封存子代模拟和计分。末四步只读取已保存时序，包括[前序动作核查](results/timing/bridge.sha256)和离线曲线。21 天自然主线由世界刻 104400 走到 107424 前，孩子个人刻 10080 至 13104，年龄 7958400 秒。日程日以 08:00 为界，10 分钟一刻。

## 文件与核对

- [长辈](results/timing/elders.csv) 42 批在 results/timing/natural/elders。[孩子](results/timing/archives.csv) 27 批在 natural/children 下的 linked、short 和 split，分别从同名第 725 天末档接续。分支名代表过去的观察条件。本轮没有再次播放。器具与身体预测页继续按原格式保存，视觉页在 results/sequence/playback。旧诊断终点保留。
- [干预代码](timefork.py)在 linked 自然生活每次符合条件的相遇、身体行动前复制当刻状态，沿用个体编号和时间决定的抽值。早侧即自然生活，晚侧仅覆盖同一颗篮中果两刻。各窗口的分歧没有写入正常生活。每批每日首个有相遇的时刻另做零延迟重放，逐项比较自然结果。窗口内逐种核对库存加消耗、真实树位置、篮况、消化队列和体力。任意窗口一开始的补给两边一致，窗内不再补给。核对前两刻没有产生新摄食带来的体力差，若前两刻动作、取食和身体都相同，余下十刻也应相同。
- [全员覆盖](results/timing/coverage.csv)保留没有机会的生活，按 new 与 return 记录相遇数和入选数。逐刻 raw 的 source 为 1 表示新落果后第一次可取，为 2 表示重新接近已有果子的篮子，eligible 是窗口是否合格。未跨过触及边界且没有新落果的停留不重复计数。
- [逐次相遇](results/timing/events.csv)的 file、row 对应 paired 目录内同名 npz 的行，行号从 0 开始。early 与 late 的 trace、op、eat、drop、full、d、pos、phase、prob、draw 等保留两边 12 刻。stock 为共同窗口供给量，tree 是原树坐标。expected 为本人两格预期，due 只供核对实际补给。原时刻自然主档及全部分叉状态可从第 725 天末档重放获得。临时对照只保存观察窗，不续成后代主线。
- [条件计数](results/timing/counts.csv)按事件计。early_meal、late_meal 为任意进食，tray 是篮中取食，gain 是任意实际补给，recover 是体力回到至少 34。各时间列按刻末从 1 起算，13 为窗内未发生。早、晚都未缓解时节省时间为 0。已不低于 34 时看低体力累计时间与不适。level 分为 deep 低于 30、low 从 30 到不足 34、above 至少 34。favored 表示本人预期篮中果种比另一种更能补充体力，at_tree 表示当时站在同种有余果的树下。
- [个人平均](results/timing/individual.csv)按同一成长经历内的事件等权。[分层汇总](results/timing/summary.csv)与[主要比较](results/timing/gates.csv)把共享同一长辈原搭档的经历整簇重抽。low_clear 与 low_pending 都含所有低于 34 的相遇。within 只在两种情形都出现的同一条历史中作差。diff 为提前可取节省的分钟数，正值表示更早缓解。起始至少 34 时 diff 改为节省的低体力分钟数。

## 只读入口

~~~python
from timing import OUT, END, COMMON, target, token, Days, readnp, check_snapshot, digest, restore, LagTape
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
assert elder[0].tick==t["tick"]==p.tick+94320==END==107424
m = restore(p,t,eyes,"linked")
tape = LagTape(p,t,END,END)
i, = (p.ids==65).nonzero()[0]
~~~

上述代码不开始新一天。第 747 天的下一次接续仍需恢复身体、器具、视觉与正在形成的亲历，给预测器留出新时刻的空间。
