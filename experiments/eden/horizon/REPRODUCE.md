# 002-C　复现与存档

原始记录见 [002 分包索引](../DATA-002.md#horizon)。将 `horizon-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/horizon/results/` 下的批量文件。

[研究报告](README.md) · [方案](PROTOCOL.md) · [追加检验](INTERACTION.md) · [固定参数](config.json)

在项目根目录运行。依赖 Python 3.13、NumPy，重建出生史另用 CPU 版 PyTorch。保留 [002-A](../tomorrow/REPRODUCE.md) 第 51 天存档和 [002-B](../places/REPRODUCE.md) 各条前史。已有完整存档时，可从所需步骤开始。脚本重写本实验对应的结果文件。

~~~powershell
python -B experiments/eden/days/baseline/verify.py
Set-Location -LiteralPath experiments/eden/horizon
python -B birth.py
python -B natural.py all
python -B trail.py
python -B compare.py
python -B audit.py
python -B replay.py
~~~

## 接着生活

从 [自然线](results/natural/) 的 end72-wide-{arm}-{seed}.npz 开始第 73 天。keep 是同期没有扩院的对照。第 72 天末时钟为 10,368 刻。以下命令从当前目录读稳定童年 609 号，一天后只打印状态。

~~~powershell
python -B -c "from trail import Garden,DAY,OUT; p=Garden.load(OUT/'natural/end72-wide-stable-12301.npz'); assert p.tick==72*DAY and p.width==29; z=p.run(DAY); print(p.ids,p.tick,z[:,-1,6])"
~~~

## 来源与复原顺序

1. [birth.py](birth.py) 复用前期出生、扩院、地点学习和自然生活代码，将 26303 批的三种童年分别存入 [birth](results/birth/)。自然第 65 天、安排走访第 57 天和偶遇第 58 天各有独立存档。其他批次从 places/results 读取这三条历史。带 12301 的 609 号始终单独处理。
2. [natural.py](natural.py) 在同一段自然生活中保留两种宽度，阶段 prior、new、report 可以分开跑。每份轨迹保留起点 start、身份 ids、每十分钟的 trace 和列名 columns。每一刻记录执行后的状态。自由走动每刻一步，觅食最多八步，只计落点。网页时刻表示这一刻的开始时间。[按路径统计](results/natural/individual.csv) · [分组统计](results/natural/summary.csv)
3. [trail.py](trail.py) 从两种天气历史读取旧权重，生成 [trails](../DATA-002.md#horizon)（`results/trails/`） 下的短测记录。每个个体预走两种方向，每个方向执行七种可能的后续行程，各跑十二小时。选择时仅使用出发前的个人记忆、路况、指定风险和共同随机数，按选中编号读取结果。七种后果不参与评分。没有选中的行程仅供配对与审计。选择后若被吃睡打断，行程结束，已经触发的天气照常结算。第 4 步到达外侧终点时触发警讯，之后第 8 刻按所在位置结算受寒。预走被打断时先回到上一步所在位置再继续。
4. [compare.py](compare.py) 生成 [choices](results/choices/) 下的选择编号与 [summary.csv](results/choices/summary.csv)。主模型先按当天以前的七天历史估计熟路累计损失减新路累计损失。新路得此差的一半，熟路取相反数，内院为零。两条外路再扣遇风概率乘以个人预计受寒损失。所有方案都加同一组按物理方向固定的 Gumbel 抽签乘 0.18，取最大项。对照 bonus 也用对称的正负半差。追加检验完全替换这两项估计，使用各路单独估出的受寒概率乘以回程损失。按身份整组重抽，区间为差值的 2.5% 与 97.5% 分位数。
5. [audit.py](audit.py) 检查预走确实没有进另一侧新地、第一步、到达与回程逐格合法、风寒结算和归路编号。计入单列的 609 号，两段历史各有 3,075 条生活路径、43,050 条候选行程。[replay.py](replay.py) 读取原始记录和汇总表，写出[离线回放](results/伊甸园-002C.html)。

## 读取某次选择

trails 的 trace 维度为身份、预走方向、行程、时刻、原版十六列。列 0 是格号，5 是动作，6 是体力，15 是存活。began、arrived、home、hit 依次记录出发、第 4 步、第 12 步、实际受寒的零起点时刻，缺失为 −1。内院也记录第 4 和第 12 步，汇总时按是否外出筛选。past 四列为初访数、重访数、个人熟减新损失、打乱后的差。位置格号沿用 garden.grid(29)。

choices 的 index 六列为种子、身份、童年编号、挡风地编号、预走方向、遇到保护的次数。童年顺序见配置。预走 0 是横向，1 是纵向。选项编号 0 表示内院。外路编号为 1 加三倍方向编号再加归宿编号，归宿 0 和 1 是两块挡风地，2 是露天地。带 binary 后缀的字段只记录二选的方向 0 或 1。rates 保留个人与打乱后的新旧路风险估计。

| 表中字段 | 含义 |
| --- | --- |
| learned / flat / shuffle / reverse / bonus | 亲身经历、去掉新旧差、打乱、反转、直接给新路相对优势 |
| guided | 六轮人工安排的保护经历 |
| joint / randomized / swapped | 分路估风险、打乱后果、对调两种风险 |
| open / closed / irrelevant / surprise / erase | 归路畅通、看见封路、无关路关闭、预料之外的封路、关闭地点记忆但路畅通 |
| out / new / repeat / direction | 外出、选新路、选熟路、前两种外路之差 |
| new_end / repeat_end / returned / cold | 到新终点、到熟终点、外出并完成回程、实际受寒，分母均为该组全部测量 |
| two_way / toward_new / toward_repeat | 二选时选新路、相对看见封路改选新路、改选熟路 |
| expected 开头 | 对选择抽签积分后的概率或差值，与一次抽签执行的比例分列 |

每次测量不是独立出生身份。相同种子与编号的三种童年共用天气和抽签。判断门槛见[实验约定](PROTOCOL.md)。
