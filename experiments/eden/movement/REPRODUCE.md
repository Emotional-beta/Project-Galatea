# 从同一处开始 001-B

[返回实验报告](README.md) · [总表](results/combined.csv) · [出生配置](baseline-001b-v1.json)

本次环境为 Windows、Python 3.13.5、NumPy 2.3.4、PyTorch 2.9.0 CPU。以下命令都在 `experiments/eden/movement` 运行。直接打开 [网页](results/伊甸园-001B.html) 即可离线回放。网页内附 Three.js r160 和许可文本，无法启用 WebGL 时显示俯视图。实验在平面格子上批量计算，渲染只读取记录。1 倍速每现实秒播放一次决策，4 倍和 16 倍只改变观看速度。

## 推荐先核对存档

```powershell
python ../baseline.py
python verify_baseline.py
python -m unittest discover -v
python check_results.py
python build.py --refresh
```

[配置](baseline-001b-v1.json) 追溯至 [001-A](../baseline-001a-b-v1.json)。原始 B、已知时长的记忆网络、自行找原因的网络每一生都重新初始化。verify_baseline 以相同种子重跑三种配置，按个体核对营养颜色、首次接触、首次拿取、前三次吃对、总数、死亡时间与存活。check_results 依据每份逐人 NPZ 生成 [combined.csv](results/combined.csv)。build 重新模拟演示岛并核对所属整批的主要结果，不带 --refresh 则读取现有两份 JSON。

## 完整运行

以下命令会重写同名结果。保留本次三份预训练权重即可直接执行。

```powershell
foreach ($suite in 'main','isolate','ac','direction','seeds','support','nursery','reach','reachslow','lean') {
    python experiment.py $suite
}
python rehearsal.py
foreach ($suite in 'net','events','controls') {
    python memory_net.py $suite
}
python transfer.py
python transfer.py --long
python transfer.py --nutrition 8
python transfer.py --nutrition 6
python check_results.py
python build.py --refresh
```

如要重训，依次执行 `python ac_move.py --seed 1701`、`python ac_move.py --seed 1702 --suffix 2`、`python ac_move.py --seed 1703 --suffix 3`。每份各训练 400 轮，每轮 128 座新岛，每座最多 128 步。三次各用了 6,138,740、6,342,156、6,298,086 个存活决策步，同一套权重分别用于 A 和 C。B 系列没有这部分训练预算。三者的输入加工、记忆和学习机制也有差别，生存人数比较的是各自整套方案。

## 怎样读数据

- 主实验两批种子 312181、312182。迁移、长生和减量两批用 412181、412182。每批每条件 1,024 人。不同条件共享种子，含相同或重复的参照组。合并表中 178 行用于查找具体条件，每行的分母是 2,048，跨行不能相加当作独立样本。
- 每次从总种子分别生成环境、初始权重、动作抽样、打乱方向的随机流。食物换位按时间步和当前位置抽取相邻格，不同组在不同秒吃下时，下一处未必相同。变动消化时长另用独立随机流。换色试验单独核对切换前结果。
- 主世界 moving。home 从脚下开始，吞咽后回到人脚下。stationary 同时关闭位移。fixed 始终固定。gradual 在前 60 步采用 home，此后下次吞咽才移到相邻格。isolate 对照原地踏步。direction 在选定走路时随机重抽方向。reach 的 toward 在够不到时把空手拿取变为走近一步，仍需另做拿取和吞咽。reachslow、nursery 将前 240 步成本改为 0.125，属于额外探索。
- 原始 B 是 30 个状态、16 隐藏单元、9 个动作的独立小网络。它使用能量相对目标高低、手中物和方位。A、C 接收连续能量、手中物、方位、上次动作和反馈。观察中的方位只提示目标方向，斜向取间隔较大的轴，平局取横轴。support 中 relative 改用朝向、背离和侧向，possible 排除做不到的手部动作，both 合用两者，care 限制持物行走，focus 进一步限制接触时走开。带 20 或 00 后缀表示随机探索率 20% 或零，默认 40%。Frozen 冻结学习。记忆实验的细节见 [小网络](memory_net.md) 和 [表格](rehearsal.md)。
- CSV 的 case 加下划线即为对应 NPZ 逐人数组的前缀。arrival 初始同格为 0，未到达为 -1。pick、first、second、third 记录首次拿取及前三次吞下有营养果子的步数，0 表示未发生。death 为零指观察期结束时仍存活。late8 为存活且最后 128 步吃对至少 8 次。selective 另要求末段吃对的至少占吞咽总数四分之三。pref 是固定空手、能量 40、上一动作为等待，平均四个方向的朝目标概率减去总移动概率的四分之一。它按仍活着的人计算，59 步以前尚无人饿死。
- transfer 在 256 步后切换，switch 为 1 时对调，原来已经吞下的营养照常到期。long 以同一批种子保持原条件推至 2,048 步。nutrition6、nutrition8 使用第一套预训练。lean 用三套预训练复核 6 点补给。迁移文件另记 UTC 开始时刻和运行耗时，耗时只描述当前主机的并发运行。
