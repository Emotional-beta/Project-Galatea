# 第 408 天接续

Windows、Python 3.13.5、NumPy 2.3.4、Numba 0.62.1。先保留 [A 末档](../window/REPRODUCE.md) 及其 raw、pairs-all.csv。用本目录为工作目录。复现一整轮按下列顺序，重跑同名输出会更新本地结果。

~~~powershell
python -B -m unittest -v test_branches test_forecast test_score_forecast test_network_check test_b_controls
python -B b_life.py plan
python -B b_life.py initial
python -B b_probe.py initial
python -B cut.py initial
python -B score_forecast.py initial
python -B network_check.py initial
python -B b_life.py confirm
python -B b_probe.py all
python -B cut.py all
python -B score_forecast.py all
python -B network_check.py all
python -B branches.py 12908 stable 432
python -B story.py
python -B b_controls.py
python -B b_scene.py
~~~

运行前清单为 [B-plan.sha256](results/B-plan.sha256)。每个批次按 stable、replay、change 分别续接。名称中的 replay 是童年，目录 raw/replay 中的 replay 是这一次的录像条件。指定 `--mode` 可以重跑某一条件，单向和录像需事先有 fixed。默认六个进程。最终接续使用 results/body、minds、eyes、network 里的四个同名文件，network 由 score_forecast 生成，包含最后两刻上下文。入口见 [C 的 start](../relay/c_life.py)。

| 记录 | 读法 |
|---|---|
| raw/{模式}/{童年}-{批次}.npz | pos 为动作前位置，act 将手势还原为 16 至 19，raw_dir 是新习惯介入前的移动方向，负值表示这刻没有合格的方向选择。h0、h 是期初和期末九种视野的方向次数，unif 为条件抽签数，probs 为实际条件方向分布 |
| raw/full | 主线旧身体、手势、花况观察、每日学习和个人视觉检索。保留个人饮食与睡眠更新 |
| probes | 两位发起者合并。row、partner 是本批行，time 是第 381 天起相对刻。initial、alternative 是第一步，b0、b1 是接收者实选，a0、a1 是固定原起步后最后一刻所选。strict 要求两种画面均可见。broad 接受消失 |
| 534-540.npz | 原起步、替代起步、固定起步后只换画面的实际三刻重演，含原始位置、观察、动作、概率与抽签。分支由 B 开头逐刻复现到起点。另一种给定起步见 branches-12908-stable.csv |
| forecasts | 共同测试问题、四套冻结学习器、标签和提问时刻。模型见 [FORECAST](FORECAST.md)。动作与位置输入的追加检验见 [NETWORK-CHECK](NETWORK-CHECK.md) |
| effects、cuts、directions、probes、forecast、network 开头的表 | 全条件运动、相同起点干预、方向拆分、预测与消融，保留初测和全体。所有区间以出生配对为单位 |

在 B 的房外原院，窗景只经条件方向习惯改变普通地面的平移。每一刻先决定有无活动，再确定方向；一格普通移动的即时触觉、更新和本人的运动启动一致。b_probe 重建每个合格时刻此前九种画面的动作计数，用同一抽签重算选择，逐个核对实际输入下的分布、动作和全部末计数。这样能在同一真实起点上测试另一种画面。第一步之后，乙的上一段经历不变，甲在原支线上的第二步也固定。cut 再在被遮、单向、回放和实时条件下逐起点计算。此法依赖当轮的物理隔离，不能直接用于共用工具。
