# 001 生理结项快照

在项目根目录用安装了 NumPy 的 Python 运行 `python experiments/eden/days/baseline/verify.py`。脚本读取以 `experiments/eden/` 为基准的 [SHA256SUMS](SHA256SUMS)，校验 47 个原文件（两份文本按 Git 的 LF 换行计算），加载权重和存档，核对身体参数、时刻、分支、个体顺序及日志维度。原文件保留在各实验目录。对应的[归档版本](https://github.com/Emotional-beta/Project-Galatea/tree/fc1caf81b1c35cb2bae4209aafebce39a68893ea)可用于恢复。

## 身体与存档

`days/baseline-001p-v1.json` 记录半速身体设置，`days/daylife.py` 实现每 10 分钟一次、每天 144 次的更新。能量上限 96，每步消耗 0.5，睡眠压力初值 0.23，清醒和睡眠时间常数分别为 16 和 3.5 小时。觅食每步最多走 8 格，玩耍走 1 格，携物中断代价 0.1。食物每 4 小时补给，每色最多 3 份，消化需 20 分钟。营养推断使用 `days/results/diet.npz`，半速预测使用 `half-future.npz`，原速对照使用 `future.npz`。

下表的 `{key}` 为 `{arm}-{seed}`。每个种子都有 stable、replay、change 三个分支。12301 只含岛 609，其余种子每个分支各含 256 个个体。

| 时点 | 路径 | 种子 |
| --- | --- | --- |
| 第 30 天原速对照，每步消耗 1、睡眠时间常数 4.2 小时、步幅 1、中断代价 0 | `days/results/end-steady-{key}.npz` | 12908、15311、12301 |
| 第 30 天半速 | `days/results/end-bothPause-b0500-{key}.npz` | 12908、15311、12307、12301 |
| 第 44 天半速 | `wishes/natural/results/end-{key}.npz` | 12908、15311、12307、12301 |
| 第 45 至 51 天声音实验日志，body 三列为动作、能量、存活 | `affect/results/life-{key}.npz` | 12908、15311、12307 |

## 从第 44 天末接续

在 `experiments/eden/days/` 下运行以下代码可读取 12301 的 stable 分支。完整状态保存在第 44 天档，后七天日志供回看。接续运行时将新结果另存到独立目录。

```python
from daylife import DAY, Days, ROOT

p = Days.load(ROOT.parent / "wishes/natural/results/end-stable-12301.npz")
assert (p.tick, p.ids.tolist(), p.schedule, p.burn) == (44 * DAY, [609], "bothPause", 0.5)
# trace = p.run(DAY)  # 从第 45 天起推进一天
```
