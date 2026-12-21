# 003-A 复现及接续

从本目录运行。环境为 Windows、Python 3.13.5、NumPy 2.3.4、Numba 0.62.1、CPU。默认同时六批，`--workers 1` 可串行。保留同名原始记录时先选另一个工作副本，脚本向自己的 results 写入。

~~~powershell
python -B -m unittest -v test_flowers test_visual_pages test_encounters
python -B a_life.py plan
python -B a_life.py initial
python -B a_analysis.py initial
python -B a_life.py confirm
python -B a_analysis.py all
python -B a_audit.py all
python -B a_scene.py
~~~

[运行前清单](results/A-plan.sha256)包括方案、配置及生活和计数代码。第一次交换行序核对时把内部数组下标 `yard_r` 当作个人变量比较，检查失败。改成核对它是否为当前行序的 0…n−1，再从旧档重跑初测。该字段由 `Days.select` 重建，只用于寻址。保留[修订前清单](results/A-plan-before-index-check.sha256)。数值配置、配对和指标沿用初稿。不同系统的换行转换会影响字节摘要，使用原文件换行及目录分隔符。

[原档](../nightfall/results/continuations.csv)按批次和童年各有一组身体与心智。第 380 天末的完整接续方法见 [B 的 start](../response/motion.py)。旧个人的 `flowers.restore(folder, filename)` 读取身体、H 和 I，不会自动装入窗口与视觉记忆。额外读 `eyes`，核对编号顺序、身体摘要和时钟。完整生活使用配对批次，单独看一个人时由 `ids` 查行号。

| results 下的文件 | 内容 |
|---|---|
| body、minds、eyes 下的同名 npz | 第 380 天末身体、心智、视觉记录和窗位。mate 是研究者在本批次的配对行号。个人只用 view 和自己的动作写页 |
| raw 下的同名 npz | 第 367–380 天逐刻信息。trace 是动作后身体与行动，before_position 是观察位置，note 第 4 列记录操作种类，负数为没有操作。free 在进入自由活动前取得。view 是本人横坐标、深度、轮廓、相对横坐标、相对深度。轮廓小于 0 时没有对象输入，深度小于 0 时本人无法观察窗口。recall 为取回的旧页绝对时刻或 −1 |
| flowers、branches | 旧花况的预测记录，609 展示副本。与 raw 一起由命令重建 |
| life-initial、life-confirm | 档案摘要、生活成本、重跑顺序检查和计算时间。12908 stable、27019 change、12301 replay 全时段额外运行原版和逆序遮窗 |
| pairs、daily、controls、strata、summary | 依次按配对、本人、条件、空间分组和出生配对重抽汇总。initial 只含首三批，all 包含全部推断样本。h11 等数字分别表示甲、乙的窗是否在各自高补给果园 |
| audit.csv | 从档案与原始记录独立核对后的计数 |

视觉页为 13 字节，每人 96 页另留一条待观察和索引。个体在刻 t 只看到动作前快照；记录按 t+1 观察补齐上一步。delta 为相对位移，−128 表示中断。I 和视觉记忆在 A 仅依赖已产生的个人观察流，可以在身体推进之后顺序处理。测试对照了逐刻旧版、睡眠中重载和分段写页。
