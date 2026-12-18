# 001-F ｜ 复现与接续

[报告](README.md) · [实验前方案](PROTOCOL.md) · [保留配置](baseline-001f-v1.json) · [001-E 的环境](../doors/REPRODUCE.md)

## 直接载入第三组

在本目录用 Python 3.13.5、NumPy 2.3.4、PyTorch 2.9.0 CPU。保留上游的出生存档和个人学习参数。主程序从 ../doors/results 读取 middle 的 16 批参数，另一个果园对照还需要 same。旧八批从 ../development/results/orchard-*.npz 取得身体和童年，新八批从 ../doors/results/start-*.npz 取得。短时关联、失准记录和等待选择到新岛后从空白开始，每岛独立更新。状态都能从配置与种子重建。

```python
from island import Start, scene, observe, travel
from initiative import journey

b = Start(12301)
i = (b.index == 170).nonzero()[0].item()
w = scene(b)
p = observe(w.senses)
walk = travel(b, w, 1, "detect", p["p"], log=True)
print(walk["opened"][57, i], walk["opened"][60, i])
print(journey(b, w, 1, "learn")[i])
```

第三个参数 1 选成串坏果的童年，0 选零散。第一段行走与 3D 回放一致。另开一条路的 journey 默认遮住门闩，让她只从自己接触的门学习。返回六列依次是存活、前四次可决定是否等待的次数和其中等待的次数、之后可决定的次数和其中等待的次数、末尾体力。后续项目可从这里继续修改世界和行动。

## 全量运行

在 experiments/eden/stream 启动。输出文件写在本目录 results。页面直接双击打开即可。Three.js 和使用许可内联自 001-B 的 vendor 目录。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python evaluate_stream.py --jobs 6
python rhythm.py
python contact.py
python mixed_stream.py
python initiative.py
python bridge.py
python stream_stats.py
python make_view.py
python -m unittest -v
python verify_stream.py
```

仅重做汇总、回放和检查时，执行最后四行即可。verify_stream.py 重载第三组，在两种童年按人核对标准试验存活、每人每条分支的 3 秒与 8 秒自主决策次数、最终体力和混合日程的相同字段。世界生成器的先后顺序、候选范围和具体计算由相应 Python 文件定义，JSON 记录版本、种子和关键校验值。

## 关键约定

- [flow_world.py](flow_world.py) 从第 −24 秒开始预生成平稳环境。前六路为独立二态信号，每秒有 32% 概率翻转，初始各半。每岛随机抽三个不同的来源分别预告旧门、新门和树，方向独立，常规延迟均匀分布在 3 至 15 秒。用 ±1 表示二态，先前的信号值乘方向决定目标值，目标另有 3% 概率翻转。扰动日程在基础延迟上每秒独立加 −1、0、1 中的一种。控制组 null 用独立、同分布的隐藏信号。主试验 0 至 1,024 秒共 1,025 帧，0 至 1,016 秒每八秒出发。到达时刻的机械状态才决定能否开门。
- [perception.py](perception.py) 给两个可见目标各建 8 × 14 个关联分数。每秒旧分数乘 0.98，加上原信号在相应延迟前的值与当前目标值的乘积。用相同衰减的累计次数归一化，分母至少 24。缺失的负时刻用零填充。绝对值最大的关联决定预测。目标是两秒后，故取距当下“延迟减二”秒的信号。乘有符号关联值后，线性换算到 0 至 1。接连出错指已经兑现的预测偏离中点超过 0.275 且方向错误时累计 1，其余时刻扣 0.25，最低 0。达到 4 就重置该目标的关联分数和计数，再用当秒读数更新。过去感官仍保留。先生成每一秒的因果预测以供各对照共用，生活者每次只取出发时那一行。未来帧改写不影响以前的输出。
- [island.py](island.py) 调用 001-E 的个人网络、动作练习和能量结算。新预测离 0.5 不超过 0.17 时用原网络。超过 0.37 时完全用新预测，中间线性混合。两扇门的选取概率用原来的带随机性的规则。alone 把原判断替换为两边各半。ahead 是单独的理想信息参照，只在那里让选择器直接看见两秒后答案。没有对已死亡者训练或复活。共用的无生存筛选感知记录可继续计分，独立于选门策略。
- [evaluate_stream.py](evaluate_stream.py) 在结果兑现秒对齐。最后 256 秒为 769 至 1,024 秒，预测产生于 767 至 1,022 秒。前 64 秒指最初可评分的 64 次，换规律后前 64 秒包含切换当秒及其后 63 秒，最初两条预测在切换前已经做出。两边恰好各半时计 0.5 次正确。门与树分别计分。identified 取最后一次已兑现预测，来源、延迟、方向全部正确才计。复合规则取两条信号同一时刻的乘积，对照附加 28 种两两乘积。各日程保持外部信号和例外随机流配对。
- [rhythm.py](rhythm.py) 做额外对照。综合预测 pooled 对 2 至 16 秒所有候选用 0.992 折扣，关联绝对值减 0.2 后截在零以上作为表决分量，总分母至少 0.65。头 48 秒逐渐从原判断交给综合预测。它与原方法同时改变了记忆宽度、更新以及融合方式，比较的是整套方法。steady 是 16 秒上限、没有警报的单关联参照。额外允许空手在第 3 秒返回，第 3 秒和第 8 秒两种安排逐项比较。第 8 秒的标准版逐人核对主试验。成功仍然第 8 秒结算，最后不足 8 秒不会提前获得补给。
- [contact.py](contact.py) 完全遮住门闩，改用其余七路感官。各扇门单独保留 98 个关联，只在亲自尝试时更新，按尝试次数折扣 0.96，最小分母 14，报警阈值 3。known 为 0 只更新试过的那扇门，1 额外告知另一扇必定相反。opening 是供给保障时最后 256 秒的实际开门比例，与标准试验提前预测的准确率不同。
- [mixed_stream.py](mixed_stream.py) 使用复验八批身体和新环境。六段分别用六个不同的随机来源，切换秒在 340 的整数倍附近独立偏移 −90 至 90 秒。每秒核对两秒前两种预测的平方误差差值，保留上一秒累积差的 97%。累积差乘 4 经 sigmoid 生成当前综合预测的权重。三种方法使用同一套从原判断逐渐过渡的规则。没有使用真实段号、未来误差或各岛切换点来调权。
- [initiative.py](initiative.py) 只在空手回到中点后选是否多等 5 秒。等或不等的价值分别为从决定时到下次回来时体力变化的累积值除以次数加一。等待概率等于 0.05 加 0.9 乘以等待与立即走的价值差经 sigmoid 后的值。来不及回来时不更新。固定等待和固定立刻走两组的逐人结局均与前面试验核对。这里保留了休息无收益的代谢设定。
- [独立果园检验](BRIDGE.md) 使用冻结的第三组参数和持续滑动记忆。其试验时长、目标与主实验独立。
- [stream_stats.py](stream_stats.py) 每人每个条件有两个童年分支，先在个人内部平均再做配对。比例差与准确率差的近似 95% 区间为均值加减 1.96 个配对标准误，独立单位是岛。补充试验用于探究已观察到的问题，未作多重校正。所有 CSV 中的比例为 0 至 1，[contrasts](results/contrasts.csv) 的 pp、lo、hi 为百分点。早期与后来选择立即出发的频率按实际可做决定的次数统计。

## 输出索引

每批的 island、pace、contact、mixed、initiative 文件分别保存主试验、节奏、遮挡、长日程和自主等待的逐岛结果。编号顺序为 Start(seed).index。跨批汇总见[预测](results/forecast.csv)、[存活](results/survival.csv)、[行动节奏](results/pace.csv)、[遮挡](results/contact.csv)、[混合日程](results/mixed.csv)、[自主等待](results/initiative.csv)和[配对区间](results/contrasts.csv)。
