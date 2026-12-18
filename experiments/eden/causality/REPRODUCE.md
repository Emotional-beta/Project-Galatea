# 001-G ｜ 复现、数据和接续

[结果](README.md) · [留存配置](baseline-001g-v1.json) · [001-F 复现说明](../stream/REPRODUCE.md) · [设计与假设](PROTOCOL.md)

## 从哪一刻接着走

在本目录运行。保留 001-F 所用的上游出生记录和个人参数。Python 3.13.5、NumPy 2.3.4，沿用 F 的 PyTorch 2.9.0 CPU 环境。所有人的数组按岛编号对齐。两段童年是同一人的两种经历，比较时先在个人内平均。

```python
from mechanism import entry, np
from living import Life
from continuation import resume

seed, arm = 12301, 1               # 0 零散，1 成串
i = np.flatnonzero(entry(seed)["index"][arm] == 170).item()
before = Life(seed, arm)           # F 最后一趟已结清
after = resume(seed, arm, 0)       # G 第 192 趟结束。世界编号 0 灯控门，1 门控灯，2 共同驱动
print(before.at[i], before.room.energy[i], after.at[i], after.room.energy[i])
print(after.count[i], after.hits[i], after.rest.pending[i])
```

- `start-{seed}.npz` 保留 F 的两段童年及全部岛。重放到第 1,024 秒，逐项比对原有六列记录，走完在途的一趟并完成已选的等待。两边分别有 5,829 和 5,836 人活着，交集 5,614 人。每一条分支都从交集的同一点出发，后面不复活。读取交集用 `entry(seed)`。
- `life-{seed}.npz` 中 `1_mark_track` 的轴为世界、趟次、配对者、七个字段。依次为自然灯、行动、门开、出发时活着、返回并等待后体力、等待、吃到。行动 0 直接走近门、1 绕路、2 按灯再推。第二和第三世界分别跑完，验证全程逐项一致后合用一份记录。三个世界各自获得相同的外界抽签，个人学习互相独立。
- `end-{seed}.npz` 由 `continuation.py` 对照逐趟记录、预测和用时重建。保存分开记来源的版本。返回的 `after` 有原本的动作能力、体力、绝对秒数、触摸预测、路线记忆与等待状态。四列次数对应暗处直走、自然亮灯、绕路、亲手点灯。若最后一次推门失败，等待的体力已经扣过，`rest.pending` 还需在下一次返回时用 `rest.settle` 结算学习。新任务请接入新的外界抽签。`Life.journey` 是重演本次 192 趟的入口，会重新使用本次的事件序列。
- 两个独立食盒实验各有一套存档。第一步就收费的版本存于 `free-memory-{seed}.npz`，包括首步收益和次数 first/nf、第二步收益和次数 second/ns、食盒命中和次数 trays/nt、每人的食盒顺序 order。续学先把计数读成浮点数组。第一次免费的版本存于 `seek-memory-{seed}.npz`，对应 `questions.Personal` 的四个数组。食盒顺序由 `generator(seed,31)` 按人置换。食盒实验只沿用配对编号，自己从头学习，收益以点计。

## 整批重跑

在 PowerShell 中执行下列命令，会重建本目录下同名产物。已有存档可直接从需要的步骤开始。只更新网页时运行最后的 `python g_view.py` 即可。Three.js 与许可文件来自相邻的 movement/vendor，输出单文件可离线打开。

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python inherit.py
python living.py
python continuation.py
python field.py
python questions.py
python routes.py
python first_move.py
python carry.py
python neural_probe.py
python diagnosis.py
python g_stats.py
python -m unittest -q
python g_view.py
```

## 计算口径

1. **连续生活**。每趟的自然灯独立抽取，亮灭各半，途中保持不变。感官沿用 F 的维数，当前灯外填入无关背景，隐藏门闩。时间和体力沿用个人上一趟的值。前 24 趟不能按灯。近路开门耗时 8 秒、失败 3 秒，绕路 10 秒，开关另花 1 秒，食物补 10，上限 160。失败后沿用等待选择。新记忆用两次等效先验估计成功率，开关先验为 0.5。选择分值为 5 倍成功率减 3，再扣绕路的 2 或开关的 1。温度 0.48，6% 均匀随机选择。mark 为自然与手动分开记，merge 为混记，none 无开关。最后 48 趟以个人遇到暗处且活着的次数作分母。
2. **岔路**。从 G 起点另开分支。640 台新装置，每台前有两次亮灯的普通进食，让人能反复试错。随机免费演示一个操作，可选第二个试验，每次付 1 秒，再决定点灯走近路或绕行。取食用近路成功花 9 秒，失败花 4 秒、可能等 5 秒再绕路。这里绕行花 12 秒。分别从试验前、选路前到取食后的体力变化学习。锁定组在第二步之前选路。未给出世界编号。最后 128 次按发生次数计算实际率，终点概率按人平均。
3. **食盒**。装置类别等概率独立，食盒位置按人固定。食物得 10 点，已知的 1 点操作费用计入选择。各动作从相同估值开始，温度 0.48，食盒选择温度 0.08，都有 8% 的均匀随机选择。免费起手时，终点评估两种起手各一次，权重各半。终点变价只改变选择时扣的成本。对照 bonus 为额外奖励恰好能解疑的动作 3 点。sham 在第一次没有连带效果时将另一操作的反馈换为独立随机位。无免费起手时，第一步的回报还扣第二步实际花费。锁定组先选食盒，看到新结果后不更新对应读数的食盒记忆。
4. **习惯**。个人网络输入首个动作、灯、门、能否改选及偏置，12 个隐单元，4 个输出，共 112 个参数。1,920 次中每次独立抽签是否锁定。只用选中动作的食盒命中训练。crossed 仅在可改选的轮次互换两个操作的反馈。给食盒的预测器仍按个人记忆选位置。终点在同样的锁定条件比较。
5. **统计**。first、new、all 分别是首八批、另八批、合并，逐批见 [batches.csv](results/batches.csv)。终点概率先按人求差，pp、lo、hi 为差值均值及正态近似 95% 区间，单位为百分点。区间描述给定这些环境和学习规则时的个体差异所带来的均值不确定性。first_move 表中 pp 是两种操作的单键均值减闪光概率，active 是两键概率之和。tail 开头的字段是同一组最后一段的实测汇总，随同一组各检查点重复写入。neural 的 step 取 1 为锁定，resolved 取 0 为还有两种可能。
6. **边界**。岛上给了可选的干预、记忆位置和反馈。食盒用外部收益训练。这里只能判断这些条件下她是否学会有目标地试、收益锁定时还愿不愿意付费。没有直接读出一个关于世界结构的内部信念。识别能力的单独标定见 [DIAGNOSIS.md](DIAGNOSIS.md)。
