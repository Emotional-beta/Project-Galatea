# 001-H ｜ 复现和继续生活

[结果](README.md) · [实验设计与补测](PROTOCOL.md) · [配置](baseline-001h-v1.json) · [上游存档](../causality/REPRODUCE.md)

## 建议保留的起点

使用无额外奖励、选择时能回忆当前编号的版本 numbered。默认存档取第一小时结束，后面的改规则和动机实验都从这里分支。所有人的身体、个人网络、等待经验、按编号的历史、次数、快慢预测器、误差与进步记录、动作估值和个人玩具位置表都保留。旧的两扇门仍占短期记忆的前两格。

在本目录执行，保留 G 以及 G 依赖的上游实验。环境为 Python 3.13.5、NumPy 2.3.4，并沿用原来的 CPU 运行环境。

```python
from playroom import restore, entry, np, world, segment

seed = 12301
player, position, rules = restore(seed)
i = np.flatnonzero(entry(seed)["index"][1] == 170).item()
print(player.life.at[i], player.life.room.energy[i])   # 6296, 160
print(position[i], player.visits[i].sum(1))            # [2 0 1], [109 137 125]

# 新的 10 分钟，保留原来的玩具与记忆，换新抽签
fresh = world(seed, player.n, 100)
env = (position, rules, *fresh[2:])
log, checks = segment(player, env, "shared", "same", 0, 120)
print(player.life.at[i])                               # 6896
```

- source 取 0 表示 001-G 成串童年、灯控门。1 表示零散童年、门控灯。另一个共同驱动世界在 G 终点与门控灯逐项相同。两种来路只用于检查结果是否受起点影响。
- `restore(seed, source, "numbered")` 载入主存档。调用 segment 时主存档与原始无编号版共用 shared 估值方式。是否按编号寻回历史由 player.numbered 决定。另保留 shared 和 gain 两种对照存档。gain 存档继续用 gain 选择。
- 一步 5 秒，segment 以 120 步为统计窗口，用完整窗口调用。时间存在 life.at，继续任务时从这里累加。新抽签使用尚未用过的编号。重放 001-H 的后半段可调用 `segment(player, world(seed, player.n, 0), "shared", "same", 720, 1080)`，用刚载入的主存档。
- 所有分支起点都先结清 G 已经付过时间成本的等待，活动和休息均不改变体力，每一步都记录新选择。没有跨个体更新。

## 批量重跑

以下操作会重建本目录同名结果。已有记录可跳过相应模拟。只改文字或浏览器交互时，运行 make_view.py 即可。网页使用内嵌 SVG、脚本和统计记录。

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python playroom.py
python playroom.py --numbered
python summarize_play.py
python matched.py
python replicate.py
python traits.py
python motivation.py
python transfer.py
python make_view.py
python -m unittest -q
```

## 学习与决定

1. **世界**。三台装置同时可选，外壳位置按人随机。每个时刻三台装置各显示一个均匀独立的 1 到 16 编号。选择后左右键等概率抽签。简单玩具总亮同侧，复杂玩具按个人编号表亮同侧或反侧，随机玩具独立抽签。程序用同反侧关系表示按键和灯光的对应。只在被选中时更新。类型编号只用于生成物理反馈和事后统计。网页试玩为方便手动查看，保留其他玩具的屏幕编号，只为按过的玩具换号。
2. **预测**。沿用 G 的个人 Association 神经网络。主版每件玩具每个编号都有四次短期历史，初值全空，预测 0.5。保留个人特征和权重，看到结果后用原来的 see 更新。按编号的快速预测从 0.5 开始，每次向实际同侧结果移动剩余距离的 55%，最终预测混合 90% 快速预测与 10% 神经网络。慢速预测向结果移动 14%。两者在更新前比较同一次结果的平方误差。历史分为 48 格，桌面类型不参与学习。
3. **无额外奖励**。估值输出权重 v 从 G 的 u 复制，与预测使用同一隐层。空历史按 0.5 计。只对玩的物品将估值输出朝 0.5 的零净收益目标更新，学习率 0.12。三个分数为 5 ×（估值 − 0.5）/ 0.48。得分截到 ±6 后取指数。旧等待记忆每个动作的估值是累计体力变化除以 1 加次数。活动与休息之差取指数，乘三件玩具指数权重的平均，得到活动相对休息的比值 R。活动概率取 0.05 + 0.9 R/(1+R)。活动时按权重抽取玩具，混入 6% 均匀探索。每次活动或休息将对应等待计数加一，增加的体力回报为零。初始完全对称时休息和三件玩具合计各一半。保留 G 旧经验时个人起始概率有差异。
4. **对照**。inverse 用反向编码学习同一物理反馈，输出时转回同侧概率。frozen 固定估值头 v，预测网络和等待倾向照常变化。最初的 shared、reverse 只按玩具找历史，预测另有编号记忆。blind 让玩具等分活动机会。surprise 单独用 10 倍近期预测平方误差，gain 单独用 40 倍近期慢预测误差减快预测误差的正部。两种统计按每件玩具最近一次结果加权 1/8，旧记录占 7/8。分数和初始规则对所有玩具相同。
5. **同一存档改变动机**。motivation.py 直接从主版第 60 分钟起在原估值分数上加一项，分别为 0、10 倍误差、10 或 40 倍进步。每种都跑 720 步，包括不改规律、翻一半编号、首次相同而重复时随机。无额外项的前 360 次逐人重放与原日志一致。这个比较与从第一秒给动机的独立对照分开。

## 结果文件

- `results/number-{source}-{seed}.npz` 含主版 shared、反编码 reverse 与 frozen。无编号的最初设计在 play 前缀文件内。动作日志依次为原外壳所装类型（简单 0、复杂 1、随机 2、休息 3）、编号减一、按键（左 0）、是否同侧亮、出手前同侧概率乘 250 取整。休息时后四项留零。精确的冻结预测读数另存 probe，使用 16 个编号的期望命中率与 Brier 分数，未见过时猜对率算一半。随机玩具在冻结评估中的期望命中率为一半。
- [time](results/time.csv)、[curves](results/curves.csv)、[differences](results/differences.csv)、[batches](results/batches.csv) 分别为时间、学习曲线、配对比较、逐批差值。时间按全部机会计算。rejoin 是休息后开玩，switch 是连续活动时换玩具，stay 是连续玩同一件，均以相邻机会总数为分母。复杂减随机的时间差按人计算。
- [forks](results/forks.csv) 里 same 不变，new 全部反转，coin 首次同样翻转、此后随机，swap 对调复杂与随机的内部装置。原复杂外壳在调换后变随机。first120 是本人第一次接触原复杂外壳之后 120 次里的使用率，按全部人平均，缺少机会按零次。later120 对应再下一段。绝对时钟下的分段和探测见 [post](results/post.csv)。
- [matched](results/matched.csv) 与 [逐批](results/matched_batches.csv) 逐人抽 4 个同侧和 4 个反侧编号翻转。对照每个编号第一次接触与新规律一致，重复时再抽签。主版的首 120 步均完整。两个分支在第一次不同反馈之前共用完全相同的观察、决策和抽签。after_first_disagreement 以首次不同反馈对齐。repeated_return 统计离开后再次选回的次数占相邻决策的比例。
- [individuals](results/individuals.csv) 与 [individual_contrast](results/individual_contrast.csv) 使用每批内最初差值最高的一成。四轮使用全新的环境与随机流，先在人内平均再比较。个体层记录在 replica 前缀文件的 held 数组，轴依次为个体、复测轮次、四个选择。[sensitivity](results/sensitivity.csv) 在能取用每个编号历史的条件下比较两个分数的四档强度。
- [network](results/network.csv) 交换网络时按来源和身体分开记录。top_other 表示入选者的网络和组外伙伴的身体。四轮中每轮组内配对不放回，跨轮可重复。network_effect 取两种身体上网络来源之差的平均。wait_effect 反过来固定网络来源。[twins](results/twins.csv) 中两件玩具起初有完全相同的短期记忆和预测，保留简单玩具不变。target 是改过的那件，reference 是熟悉的那件，vs_known 为同一外壳相对于两件都熟悉时的变化。
- [added](results/added.csv) 的 end=0 表示本人首次触碰后的 120 步，其他 end 为从规则更换起每 120 步结束时的区段。图表按绝对时钟取数。另起的觅食迁移训练见 [TRANSFER.md](TRANSFER.md)。
- first 和 new 为两批不同种子范围。all 合并 5,614 人。主分析 pp、lo、hi 为按人差值的均值与 1.96 倍标准误区间，单位百分点。positive 和 equal 为个人差值大于零、等于零的比例。组间对比用两组均值的独立标准误。四轮交换按入选者汇总，区间未额外建模重复伙伴的相关性。大量对照共同用于判断机制，区间为单项估计。
