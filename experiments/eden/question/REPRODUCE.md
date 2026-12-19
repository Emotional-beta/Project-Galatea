# 002-D　复现与接续

原始记录见 [002 分包索引](../DATA-002.md#question)。将 `question-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/question/results/` 下的批量文件。

[研究报告](README.md) · [实验约定](PROTOCOL.md) · [追加检验](ATTRIBUTION.md) · [参数](config.json)

本轮使用 Python 3.13、NumPy 和 CPU。重建出生史还需 PyTorch。前批依赖 [002-C 的自然生活](../horizon/REPRODUCE.md) 中第 66 至 72 天的 wide 轨迹和 end72-wide 存档。新批只从早年基础模型重建，使用新的出生编号和随机流。

在项目根目录运行以下命令。每一步会重新写入对应的 results 子目录，已有前置数据时可以从后面的步骤开始。

~~~powershell
python -B experiments/eden/days/baseline/verify.py
Set-Location -LiteralPath experiments/eden/question
python -B birth.py
python -B natural.py all
python -B walk.py
python -B summary.py
python -B attribution.py
python -B audit.py
python -B replay.py
~~~

## 从第 80 天继续

[自然生活](results/natural/) 的 end79-{arm}-{seed}.npz 是主档，三种童年为 stable、replay、change。以下例子从第 79 天末加载 609 号，试走一天，不写回原档。

~~~powershell
python -B -c "from flower import NAT,Garden,DAY; p=Garden.load(NAT/'end79-stable-12301.npz'); assert p.tick==79*DAY and p.width==37; print(p.ids,p.run(DAY)[:,-1,6],p.tick)"
~~~

食物、位置、睡意、神经网络、物品、时钟沿原日程保存。主档里她按原来的办法生活，机械花的位置由轨迹识别。主动决策只在短测分支运行，单独保留先前的观察、决策和身体轨迹。后续如要延续某次查验的影响，需从那次干预前的存档重放相应选择。

## 记录与核查

- [birth.py](birth.py) 复用早期出生代码，26404 批 96 人的三种童年和阶段存档在 [birth](results/birth/)。旧三批为 12908、15311、12307。另列 26219、26227、26303 复测。12301 批 609 号只作个案。
- [natural.py](natural.py) 连续运行一周。life-{arm}-{seed}.npz 的 trace 为身份 × 1,008 刻 × 16 列，列名在 columns。位置记录在动作之后。t0 是偶遇，sleep 是整段睡眠的首个睡眠动作，wake 是首个非睡眠动作。时刻从第 73 天 08:00 起按十分钟编号，0 是 08:00 至 08:10。site 为现场格号。eligible 是基于原生活的入选标志。对照 [个人记录](results/natural/individual.csv) 与 [自然生活汇总](results/natural/summary.csv)。
- [flower.py](flower.py) 重读扩院第一周的饮食和自由行动，重算过去经历中的体力缺口缓解。个人初次与重复的均值各向全体步子的个人均值加入八次等值观察。估值等于两者之差乘预期信息量。两种查验各扣 0.003 ×（路程 + 思考一刻 + 动手一刻），普通活动为零，给三项加温度 0.012 的独立 Gumbel 扰动，再取最大值。控制杆、可单按的一侧、选项排列和抽签按种子与身份生成，三种童年和各分支共用。控制杆真值只用于产生可见结果和核对预测。没有条件通过真值直接选择动作。
- [walk.py](walk.py) 沿原轨迹寻找首次采纳时刻。在采纳之前，身体和动作逐刻不变。每个不同的身份与动身时刻从原档执行一次，后续若按不同的杆，只需分别结算花的结果。路线和体力不受按哪个杆影响。每次出发前核对身体和位置。未离开三格、已经偶然重返、持物或被吃睡占用时不采纳。当天出发的优先计入提前行动。选择时不知道距观察结束还剩多久。
- [summary.py](summary.py) 生成 [汇总表](results/summary.csv)。free 是全程开放，later 把采纳推迟到醒后。eligible 为共同样本，all 保留没遇见和离得近的路径，positive 和 nonpositive 按主线估值分层。early 表示在原生活醒来时刻之前动身，包括晚间，early_test 表示此前已单按。recall 为此前没有出发且醒后至少有一次符合条件的提取。start、arrive、press、test 逐步要求醒后开始、抵达、动手、单按。learn 还要求原来未解、按后能准确预测另一根杆。每个种子与身份的所有童年一起重抽，分母按该次抽中的合格路径重新计算，区间取差值的 2.5% 与 97.5% 分位数。
- [attribution.py](attribution.py) 保留相同抽签重新运行三种估值。[追加汇总](results/attribution/summary.csv) 的 old_meal_fraction 按所有四刻窗口的缓解量合计，同一餐在重叠窗口可能多次计入。这里重抽有合格路径的出生身份。原三批 728 人、新批 91 人参与该项重抽。
- [audit.py](audit.py) 逐步检查实际移动相邻、距离递减、睡眠长度、到达与中断、按杆结果、单按后的另一杆预测，并比较同一人的动作时刻和内容。[核查结果](results/audit.csv)
- [replay.py](replay.py) 读取两个分支和原生活，嵌入[离线网页](results/伊甸园-002D.html)。醒来图使用首个清醒动作前的位置。动作图显示该刻结束时间。528 号和 274 号是 12908 批的全程开放样例。609 号使用醒后开放的对照。

## 怎样读一次短测

[主测试](../DATA-002.md#question)（`results/flower/`） 和 [追加测试](results/attribution/) 的 NPZ 文件按童年与种子命名。take、route、command、output、prediction2 依次为身份、时间条件、模型三个维度。时间条件 0 全程自由，1 推迟到醒后。主试模型依次为未解、已解、每次重抽、打乱经历、反转估值、清零估值、直接加分。追加测试第 0、3、4 列依次为只扣旧进食、只匹配位置与方向、两项都做，第 1 列为已解。其余列不用于追加统计。

take 为动身刻号，command 为左杆 0、右杆 1、两杆 2。output 表示花是否开，prediction2 为按后预测另一根单杆能使花打开的概率乘二。未动身或无结果的对应字段为 −1。route 索引 keys 里的身份行与动身时刻，−1 表示没有采纳，读取前要先判断。reach、touch、interrupt 为路线对应的绝对刻号。trace 按路线从动身刻记录到原醒来时刻后六小时，取前 wake + 36 − take 刻，其余为补齐。若已提前动身，醒来时刻是原日程的参照，主动结果不计入次晨。想路线和按杆两刻沿用原身体动作码 10，须结合 take 和 touch 辨识。
