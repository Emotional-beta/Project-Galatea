# 001-I ｜ 复现与接续

[报告](README.md) · [出生和参数](baseline-001i-v1.json) · [主实验方案](PROTOCOL.md)

## 直接继续一段生命

在本目录运行。沿用 H 的 Python 3.13.5、NumPy 2.3.4、PyTorch 2.9.0 CPU 与同项目的上游模块。I 主实验不读取 H 的个人存档。

```python
from grow import enter, h, N
from free_play import resume_adult, TOY_SEED, CLONE_SEED, copies, three, replace_half

seed, arm, i = 12301, "stable", 170
child = enter(seed, arm)
print(child.life.at[i], child.life.room.energy[i])     # 9600, 60
adult = resume_adult(seed, arm)
print(adult.life.at[i], adult.life.room.energy[i])     # 13200, 60
first = h.world(seed, N, TOY_SEED)
second = h.world(seed, N, CLONE_SEED)
copies(adult, first[0])
choices, probes = three(adult, second, first[1], replace_half(first[1], seed, CLONE_SEED))
print(adult.life.at[i], adult.life.room.energy[i])     # 16800, 60
```

- stable、replay、change、shadow 分别是稳定可控、对应配餐、反复改变、变化组配餐。存档的行号为原岛号，没有生存筛选。进屋前存档 `child-{seed}.npz` 留有个人初始参数、果园记录和四份成长结果。enter 取出已学网络，开一套新的物品记忆。untrained 是从出生直接进屋的参照。
- `adult-{arm}-{seed}.npz` 保存第一小时结束时的身体、时钟、按编号记忆、快慢预测、误差、进步统计、活动及休息计数、个人网络与估值。resume_adult 用于从此处另开研究。上述 copies 会用熟悉玩具的记忆覆盖另外两件玩具，重演第二小时。新任务可直接取尚未调用 copies 的 adult。新抽签建议使用未用过的随机流。
- 果园记录按人、轮排列。用 `grow.decode` 解包得到树位置、按键、是否按对、是否早吃、编号、反馈是否同侧、目标方向。编号从 0 起，展示时加 1。左键和目标左均为 0。成年记录 `play-{seed}.npz` 每人每步记录选择类型。第一小时 0、1、2、3 为简单、复杂、随机、休息，第二小时为维持、重学、随机、休息。

## 重建结果

在 PowerShell 进入本目录后按顺序运行。会写入同名结果。单独刷新网页用 `python i_view.py`。附加的旋转按键和正反线索检验各有自己的学习器。

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python grow.py
python free_play.py
python i_stats.py
python pace.py
python timing.py
python effort.py
python rotation.py
python mirror.py
python flex.py
python i_view.py
python -m unittest -q
```

## 方法

1. 同一人从 001-C 的 initialize(seed, "half", True, 1024) 取得出生体力和存活状态。借用 001-E 的 initial 和 Association、001-F 的 Rest、001-H 的 Player。初始六维经历向量为零，估值输出为零，四次短期历史与次数为空。提供基本操作能力。果园用按键任务代替自由行走。每个人独立训练，无个体间梯度共享。
2. 三棵树始终同时可选。每轮显示各自编号，选树后用自己的预测决定按哪边可使亮灯方向与目标一致。每棵树有 16 个编号，一半同侧、一半反侧。每棵按表工作的概率分别为 100%、80%、50%，否则相反，树位置按人打乱。改变时同侧与反侧各随机反转 4 个。每人每棵树的规则独立。稳定和反复改变共享抽签。配餐两组的动作、目标、编号和传感噪声使用相对供餐人的独立抽签。回放只传入每轮进食时刻。
3. 每轮必须选一棵树。沿用 H 的动作估值分数 5 ×（估值 − 0.5）/ 0.48，再作 softmax，混入 6% 随机尝试。判断优先按键时同样保留 6% 随机尝试，未知时方向等概率。第 5 秒体力相对起点增减 5，将该变化线性映射为 1 或 0，作为估值输出 v 的学习目标。第 10 秒补齐，体力回到原值。预测 m、u 只学习实际看到的机关反馈。学习率 0.12。物品短期记忆与估值共享同一个隐层。具体预测与成年选择算法见 [H 的复现说明](../play/REPRODUCE.md)。
4. 成年每一步均可休息，H 的默认活动与休息初始各半。按键方向等概率抽取，所有收益归零，估值向中性更新。每小时 720 步。主组的预测误差和进步记下来用于测量，不增加动作吸引力。第二小时保持已熟悉玩具的个人记忆，复制给三件，同时重新排列位置，维持原规则、改变一半、每个编号首次与改变版相同再变随机。positive 从同一稳定组存档另加 40 倍近期预测进步，仅作测量灵敏度检查。
5. [time.csv](results/time.csv) 的 old 在第一小时指简单，第二小时指熟悉。target 在第一小时指复杂，第二小时指重学。early 和 late 各 240 步，full 是整小时。时间占比含休息。vs_old、vs_random 是 target 减相应项。back 表示此前玩过目标、上一轮未玩目标而本轮返回的频率。每 120 步用当前记忆离线计算全部编号的期望命中率，不给参与者测试结果。见 [curves.csv](results/curves.csv)。
6. [intervals.csv](results/intervals.csv) 中 stable_effect 为稳定减其配餐，change_effect 为变化减其配餐，interaction 为后者再减前者。主结果每人一行差值，用个人均值与 1.96 倍标准误，单位百分点。原八批 first 与另八批 new 分开核对。间隔、互换、立即和延迟检验为追加分析，区间是单项区间。[pace.csv](results/pace.csv) 的 early_random 和 late_random 分别是第一小时开头、末尾复杂减随机的时间占比。[timing.csv](results/timing.csv) 的 immediate 先示范每个编号四次，暂不更新估值，直接做第二房间选择。swapped 仅交换同源人的九个估值参数，later 是第一小时后换新物品，均看前 240 次选择。

## 等六秒的补测

[初始设计](EFFORT.md) · [童年换键](ROTATION.md) · [正反指向](results/mirror.csv) · [扩展读出](results/flex.csv) · [平衡键位](results/balanced.csv)

这组从 16 批各 512 份相同初始个人参数重新训练。每轮一分钟，答对可提前吃，同一轮查询占六秒。不同设置沿用同一批人，不能把多个分支相加。成年只记录是否选择等待、查询哪盏灯，等待时长按次数折算，没有新食物。每批先按人次求比例，16 批均值的 95% 区间用自由度 15 的 t 值。选择性为未知时可靠减随机，再减去已知时可靠减随机。带 net 的行再减对应配餐，单位为百分点。

mirror 先使用与 rotation 完全相同的童年。成年开场仅给 24 次示范。把总指对变为总指反，随机灯的统计不变。方向由程序改变，带符号的吻合度也随之变号。把解释方向显式校正回原状，会逐个恢复原选择，反映编码的重要性。

flex 在两种童年中均使用相同结构。每个人有 12 个固定随机 tanh 特征，输入为过去的带符号吻合度，按题目已知或未知分别学习动作估值。没有给偏好信息量的奖励。儿童期每 60 轮重新抽键位，direct 一直正向，mixed 每次重新抽取正反方向。两者都有根据示范反读灯光的能力。成年时只用开场 24 次示范，之后不再看到新示范，不再有任何收益。先后比较首轮、前 30 次、第 31–120 次、第 121–600 次。flex.csv 固定把可靠键移到另一边。balanced.csv 将保留原键和强制换位等权平均。weak 为约四分之三正向，random 为两盏都随机的对照。每批权重与逐批结果在 flex 前缀存档中。
