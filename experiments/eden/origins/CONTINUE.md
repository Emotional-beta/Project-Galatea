# 从第 226 天末接上旧花圃记忆

在本目录运行。原来的 `Grove.load` 仍可直接接续日常生活。要同时保留[阶段模型](CHAIN_PROTOCOL.md)，用 [ChainGrove](continue_chain.py) 配对读取同一批次、童年的 `end226` 与 `results/chain` 中的个人计数和六天观察。加载时核对身份顺序。`rows` 可按行号选人，省略时载入整批。

```python
from io import BytesIO
from continue_chain import ChainGrove, DAY

p = ChainGrove.resume(12301, 'replay', rows=[0])
p.run(73)
checkpoint = BytesIO()
p.save(checkpoint)
checkpoint.seek(0)
p = ChainGrove.load(checkpoint)
p.run(DAY - 73)

for r, site in zip(*(p.stage_query >= 0).nonzero()):
    k = int(p.stage_best[r, site])
    print(p.ids[r], site, p.stage_query[r, site], p.stage_pick[r, site])
    if k >= 0:
        print(1 + k // 4, k % 4, p.stage_probs[r, site])
```

用 `p.step()` 前进一刻。每天各园第一次进入视野时，若旧花圃正在开花，`stage_query` 记下当天从 0 起算的刻号，否则为 −1。按前一晚的计数表逐组推演，仅使用起点外观、后续动作、水轮反馈和当时可感的雨况。两条推演都在当前动作前结束。

`stage_best` 给出最大降幅对应的候选，−1 表示无候选。编码为距今天数减一后乘四，再加动作号（花圃、水轮、铃、石子依次为 0 至 3）。同分取首次动手时间较近的一组。`stage_probs` 依次为保留和撤去该组动作后的开花概率。`stage_pick` 仅在降幅至少 0.35 时返回候选，其余为 −1。读数保留至次日第一刻开始。每天末刻更新个人计数并滚动保留六天经历。日中存档还保留当天已发生的观察和读数，后续用 `ChainGrove.load` 加载即可。

## 接续验证

运行 `python continue_chain.py` 生成[验证表](results/continue_chain.csv)。检查在内存中保存分支，沿用原有主线档。样本为 609 的三种童年与 26707 批 stable 的前 12 人。

- 从第 198 天末接续，重走第 199 天共 2,160 刻，六列观察与历史轨迹重建结果逐项相同，日末计数与 `one_life` 一致。重放第 115 至 226 天后，15 条路径的个人计数与六天记忆均和配对档一致。
- 第 227 至 228 天共 4,320 刻，轨迹及原世界终态与 `Grove` 一致。第 227 天走完 73 刻保存并重载，余下 3,225 刻轨迹及两晚模型状态与连续运行一致。
- 两天内首次看到旧花盛开 3 次，2 次达到阈值。将新观察接入历史后用 `one_life` 重算，查询时刻、首选、两路概率、阈值选择和最终计数均吻合。这两天用于验证接续功能，实验统计仍截至第 226 天。
