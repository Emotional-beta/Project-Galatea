# 002-B 复现与接续

原始记录见 [002 分包索引](../DATA-002.md#places)。将 `places-*.zip` 逐个解压到项目根目录，恢复 `experiments/eden/places/results/` 下的批量文件。

[研究报告](README.md) · [受控方案](PROTOCOL.md) · [配置](config.json) · [自然生活](NATURAL.md) · [近距离检验](NEARBY.md) · [偶遇学习](INCIDENTAL.md)

在项目根目录运行。此次使用 Python 3.13、NumPy 和 CPU 版 PyTorch。只有从出生重建新批时需要 PyTorch，其他步骤使用已有的共享权重和 NumPy。独立脚本分别启动，重新生成时会写入各自的 results 子目录。需要 [002-A 代码与第 51 天末存档](../tomorrow/REPRODUCE.md)。

~~~powershell
python -B experiments/eden/days/baseline/verify.py
Set-Location -LiteralPath experiments/eden/places
python -B birth.py
python -B natural.py old
python -B natural.py fresh
python -B natural.py report
python -B nearby.py
python -B learn.py
python -B visits.py
python -B incidental.py
python -B withhold.py
python -B place_report.py
python -B -m unittest -v test_place test_natural
~~~

旧三批 12908、15311、12307 共 768 个出生身份。26219 是 002-A 已用的 64 个身份。26227 用 [birth.py](birth.py) 从出生独立生成 96 个身份，经 001-P、001-Q 原版和 002-A 扩建走到第 51 天。三个分组均保留三种童年。12301 批 609 号另存，汇总时排除。按批号及岛号识别身份。同一身份三条童年、两种经历和各干预一起重抽 5,000 次。不同批号可能有相同岛号。

## 从第 66 天生活

在本目录用以下代码加载 609 号稳定童年的原树分支。tick 从日常生活阶段开始，主历史保持 002-A 的身体和活动策略。自然线没有接入天气预测器。

~~~python
from learn import ROOT, Garden, DAY
p = Garden.load(ROOT / 'natural' / 'end65-stable-12301.npz')
assert (p.ids.tolist(), p.width, p.tick) == ([609], 21, 65*DAY)
# trace = p.run(DAY)
~~~

## 受控学习与检验

- [learn.py](learn.py) 在独立分支中用同一组行走经历更新两份记忆。按高营养树所在的角镜像放置两处空地。每轮先在两地以外经历 A、B，再分别走到两地；每一对内部的顺序按身份打乱。完成后继续普通生活至第 57 天末。每个有效暴露是一次占用十分钟的停留。受寒发生在该步生理结算之后，额外能量损失计入 spent。学习时不用损失预测干预日程。
- 每份记忆四个权重分别对应 A、B、空地 0、空地 1。初始为零。当刻各有效特征置一，线性加总后，以 0.2 乘实际损失与预测的差，更新有效权重。空地 0 或 1 的编号没有直接价值。检验时主版本把预测限制在 0–2 点，额外版本允许 −2 至 2 点。迟滞测量从同一记忆复制单个地点权重，反复输入 2 点损失，到预计损失达到 1 点为止。
- [visits.py](visits.py) 的等距检验先固定每边四格，再仅对原安全地增加路程。两处的预计少损失体力各减每格 0.10，保留普通活动的效用为零；独立 Gumbel 抽签乘 0.18。当前已在某个候选格时不产生前往本格的路线。地点以外的警讯预测作共同参照。反事实使用相同抽签。实走中每十二个空闲时段重新考虑一次，正在走的计划不覆盖。只在原模型本来可以自由活动时接管一步，每步一格。中途去吃睡则放下计划。警讯检验连续 36 步显示 B，晴天检验 432 步，均不新增损失，冻结地点记忆。
- [incidental.py](incidental.py) 只在自由行动结束时观察天气。两处以外有 A 或 B 时损失 2 点；两处内均无损失，只有其中一处允许听见 A。晴天地点评估也按零损失更新。两种视角各自学习。第 58 天末以相同抽签检验 36 步。另用 [withhold.py](withhold.py) 关闭地点权重，逐人比较同一目标格。B 在两处外单独学习，对调 A 不会改变 B 的权重。没有有效暴露时检查原轨迹和关闭分支逐步完全相同。追加子组的抽样单位仍是出生身份，分母为该子组内的测量次数。

## 原始记录

- [birth](results/birth/) 保留新批从出生到第 51 天的关键档和逐步记录。自然线与近距离检验见 [natural](results/natural/) 和 [nearby](results/nearby/)。每个对照枝末档与主线分开。
- [training](../DATA-002.md#places)（`results/training/`） 的 end 档可用 Garden.load 读取。sites 是两处位置与外部暴露点，order 的 0、1 为外部 A、B，2、3 为两处空地。event_tick、event_pos、cost 保存每次到达和实际损失，history 依次存初值及 24 次更新后的两套权重。life 文件有 ids、trace。
- [visits](results/visits/) 的 paths 是逐人读数，summary 是分批估计。x 表示曾免于损失的地点，y 表示对照，按交换信号的两份经历对齐再平均。hit 为至少一次自由进入，plan 为至少一次按路线抵达，back 为至少一次离开三格再自由返回，twice 为至少两次。walk 压缩包保存行动抽签和各分支轨迹。calm0 和 calm1 经过逐步相等检查，只存一份。列 0–15 沿用 [Days](../days/daylife.py)，16 为新选择，17 为实际执行的目标；−1 表示无，0、1 是地块，2 是保留普通活动。
- [incidental](results/incidental/) 的 life 包中 trace 后两列为天气抽签和实际额外损失，天气 −1 未抽、0 晴、1 为 A、2 为 B，地块内是否能听见另依配对条件。warning0 和 warning1 是后续六小时轨迹。withheld 是关闭地点记忆的同人对照。paired 文件分组报告计数，summary 文件报告两地差值。end 是第 58 天末完整状态。
- [place_report.py](place_report.py) 生成受控汇总和 [离线回放](results/伊甸园-002B.html)，回放使用 609 号已保存的两份自然轨迹、受控学习预测与偶遇组汇总。
