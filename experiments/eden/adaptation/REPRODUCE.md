# 复现伊甸园 001-C

[返回实验报告](README.md)　·　[方案](PROTOCOL.md)　·　[起点配置](baseline-001c-v1.json)　·　[总表](results/pooled.csv)

本轮用 Windows、Python 3.13.5、NumPy 2.3.4，沿用 001-A 的身体、001-B 的移动世界与第四组网络。以下命令从 `experiments/eden/adaptation` 运行。每秒一步，模拟加速运行，网页 1 倍速按一秒一步回放。网页离线打开即可，内嵌 Three.js 与许可。浏览器无法启用 WebGL 时切到俯视图。

## 直接核对并重建网页

```powershell
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m unittest -v test_adaptation
python verify_baseline.py
python analyze.py
python timed_relief.py --report
python pathways.py
python gallery.py
python build.py
```

- `verify_baseline.py` 从零重建配置列出的五类个体，包括从出生启用或第 256 秒再启用的版本，比较逐人结果。只核对一批可用 `--index 0`。不载入别人的权重。原 001-B 的两批 transfer 记录用于验证旧网络，保留在 [movement/results](../movement/results/)。
- `analyze.py` 对照每批 CSV 和逐人 NPZ，核对行动数、死亡、吞咽、第一份新食物、能量、换色时点和分母等关系。带一个或多个组名时只核对相应记录，例如 `python analyze.py evidence change`。无参数时重建总表、配对差和睡眠分项。
- `pathways.py` 生成[行为过程表](results/pathways.csv)。`gallery.py` 重新计算 6 对示例，先核对整批人的行为结果，再导出 [episodes.json](results/episodes.json)。`build.py` 只读各组汇总、回放和页面模板，生成[单文件网页](results/伊甸园-001C.html)。
- [测试](test_adaptation.py)还比较相同出身、不同营养的两条轨迹在感受到消化之前是否一致，检查一条经历只计一次、警觉如何清零、六秒的耗能和额外回想、遗忘的范围、拿取机会守恒、两种推演的数学关系、变化点估计归一化和颜色对称性。

## 从出生条件继续研究

```python
from verify_baseline import initialize
from study import schedule
from islands import summarize

b = initialize(117001, name="half", from_birth=True, watch=(7,))
b.grow(256)
at = schedule(b.seed, b.n)
for world in ("stable", "once", "reverse"):
    d, stories = b.branch(b.agent.spec, world, at=at)
    print(world, summarize(d))
```

这个入口每次新建一批岛。用 `from_birth=False` 时，先用 001-B 的选择方法生活 256 秒，其间只积累经验，然后启用新选择。可选 `original`、`half`、`fast`、`slow6`、`cp1`。分支从同一份过去独立继续。不同岛的观察终点不同，读回放时取到个人死亡或 `d["horizon"][i]` 的较早时点。随机流依次用于世界、个体初始化、每秒动作采样和额外环境变化。按批重放后再用岛编号取人，改变批量大小会改变抽样。

## 全量重新运行

这些命令会重写相应的实验记录。每条命令都可在组名之后给一个或多个对应种子。不同种子的批次互相独立。

```powershell
foreach ($suite in "classic","sleep","hidden","blind-sleep","stress","variable") {
    python study.py $suite
}
foreach ($suite in "predict","timing","birth","last") {
    python predict.py $suite
}
python evidence.py
python change.py
python joint.py
python timed_relief.py
python analyze.py
python pathways.py
python gallery.py
python build.py
```

| 组名 | 每批 1,024 人，种子范围 | 用途 |
|---|---|---|
| classic、sleep | 412181–412182 | 对照 001-B 旧档，256 秒后换色，追踪 256 秒 |
| hidden、blind-sleep、stress、variable | 513301–513304 | 各岛独立换色时刻，阈值、睡眠交叉对照、误报与消化时长 |
| predict、timing、birth、last | 713301–713304 | 记忆时长与推演，消化变动，从出生启用，延长观察 |
| evidence | 813301–813304 | 两种六次选择的计算方法，固定与自适应记忆混合 |
| change | 913301–913304 | 新规律开始时点的概率估计，与简化方案同批比较 |
| joint | 1013301–1013304 | 在两种预测器上各只允许一次省力、睡眠或减弱负反馈 |
| relief | 1113301–1113304 | 同样的省力时段按需或打乱，汇总单列在 [relief.csv](results/relief.csv) |

除原档 256 秒和单列的补充实验，按岛取 288–383 秒的整数时点。该秒结束后才改变。观察到这个时点加 256 秒，`last` 为加 768 秒。改变前吞下的食物仍按当时的营养消化。不同套件有时复用同一批岛测试不同问题，不能把各行人数相加当作独立样本。

## 怎样读数据

- [总表](results/pooled.csv)按 `suite, mode, label` 找条件。`stable` 为不变，`reverse` 为永久反转，`once` 为第一次本应有效的吞咽落空，`loss` 为每次有效吞咽独立一成概率失效，`noisy` 为反转并有一成失效，`return` 为反转 128 秒后恢复。各组的 `case` 只在本套件内部使用。
- `n` 是出生数，`eligible` 是第 256 秒存活数，`risk` 是指定变化时点仍在场的人数，`alive` 是观察终点的存活数。主比较分母固定为同批 `eligible`。出生即开始影响行动的 `birth` 用全部出生数。示例中 1,685 人分组，两个六次推演组各有 1,555 人等到了变化时刻。
- `alt_pick`、`alt_eat` 为拿过、吞过与原营养颜色不同的果子。只在永久反转时它一直是有用的新色。`three` 是至少三次有效吞咽，`selective` 还要求存活及最后 64 秒至少 4 次有效、有效占比至少 75%。`unassisted` 只表示末段没有试探倒计时或静休，持续预测器仍然有效。`early` 和 `alert` 分别为观察时点之前和之后出现警觉的人数，纯预测组的警觉只作旁观记录。
- 每组 `results/组名-种子.csv` 写入参数、地点与时间的索引、用时和人数。同名 `.npz` 以 `case_字段` 取一批逐人数组。例如 `np.load("results/evidence-813301.npz")["21_first_paid"][60]` 是 375。`first_paid` 是有代价的改选发生的绝对秒数，`first_pick`、`first_alt`、`first_good`、`third`、`alert` 为相对变化时点的秒数，0 表示观察期内没有发生。`death` 记录绝对秒数，0 表示存活至观察结束。
- [配对差](results/contrasts.csv)用同岛 A 减 B。`a_only` 和 `b_only` 为仅在该侧达到指标的人数。差值是逐人 0、1 或 −1 的平均数，区间按平均值加减 1.96 倍标准误，以百分点计。每个区间仅针对列出的这一对，未作全表多重校正。[睡眠交叉对照](results/sleep-factors.csv)每人先在其余三因素八种组合中平均，再在人间求差和标准误。S 为静休，L 为省能，M 为额外回想，F 为辨色淡化。

## 补充实验

`timed_relief.py` 按人记录第一次触发时刻。以相同时间表按原人回放时，逐人核对实际省力秒数、死亡、进食和体力。把时段在第 256 秒在世者中随机排成一圈，分给下一人，同时保留没有触发的空白名额。表内 `assigned` 为分配次数，`used` 为实际用到的人数，`seconds` 为各自观察期内累计省力秒数，`change_pp` 与打乱时段比较。观察结束后不再计入个人省力时长。

各自保留独立脚本、数据和复现命令，避免混用分母。见[原网络动作来源](native/README.md)、[周期休息](cycle/README.md)、[自主休息](voluntary/README.md)、[付费闻取](information/README.md)、[气味中途改变](information/SWITCH.md)、[提前知情](information/ADVANCE.md)。

