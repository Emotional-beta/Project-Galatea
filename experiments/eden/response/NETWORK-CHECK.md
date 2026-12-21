# 003-B 补充诊断　窗景预测里，自己的动作提供了什么？

首三批主分析完成后增加这项诊断。比较同一个加性 softmax 的四套输入，检查模型误差差异能否归于本人的动作或位置。每人每种训练史独立从零学习，偏置、独热编码、学习率 0.05、七类答案和提问时序沿用 [原预测方案](FORECAST.md)。

| 模型 | 输入（均含偏置） |
| --- | --- |
| motion | 对方当前窗格和上次位移 |
| action | motion 加本人上一步动作 |
| position | motion 加本人当前窗格 |
| full | motion 加本人上一步动作和当前窗格 |

第 381–394 天按人取实时和回放两种历史已揭晓有效答案数的较小值，各用最早的等量答案更新。第 395–408 天冻结参数，两种训练史共答实时轨迹上的同一组问题，首题使用第 394 天最后一刻的实时上下文。完整模型逐题核对原等量预测的全部七项概率，包括最后未揭晓的预测。

all 包括所有可评分题。both_moved 限本人上一步走动且对方本题答案为可见位移（类别 1–5），用于描述先后走动的情形。这个子集按结果筛选，不能用于判断事前能否预测对方会动。

误差为七类概率与实际类别独热向量的平方距离。gain 为较少输入的误差减去加入指定输入后的误差，正值表示改善。action、position、full 以 motion 为基准，action_given_position 和 position_given_action 分别以 position 和 action 为基准。diff 为实时训练增益减回放训练增益。

在 response 目录执行 `python -B network_check.py initial` 或 `python -B network_check.py all`。从 results/forecasts 和 results/raw 读取记录。network-pairs 表按批次、童年、出生配对和子集保存双向题数与误差、增益之和，保留零题配对。network-check 表把三种童年和两个方向绑定，分批按出生配对重抽 5,000 次。每次用总和除以共同题数，报 95% 百分位区间及非零分母的抽样次数。initial、check、replication 和 all 分别为首三批、27019、复测和合并。
