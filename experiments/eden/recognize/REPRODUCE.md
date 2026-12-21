# 003-E　再现与接续

工作目录为本目录。使用 [A 环境](../window/REPRODUCE.md)，准备好 [D 的六类末档](../table/README.md)。按原编号和童年读档，任何再次生成同名结果的操作请在独立副本内做。[主线摘要](results/E-plan.sha256) · [受控副本摘要](results/E-assay.sha256)

~~~powershell
python -B -m unittest -v test_cues test_events test_visits test_assay test_e_analysis test_specific test_long_life test_long_analysis test_shrink test_long_inputs
python -B e_life.py plan
python -B e_life.py initial --workers 4
python -B e_assay.py plan
python -B e_analysis.py initial
python -B e_specific.py initial
python -B e_assay.py initial
python -B e_life.py confirm --workers 5
python -B e_analysis.py all
python -B e_specific.py all
python -B e_assay.py all
~~~

- results 下的 body、minds、eyes、network、lamps、room 是原有六组末档，另加 gesture。第 520 天末时钟 74,880。下一轮入口见 [f_life.py](../afterwork/f_life.py)。原搭档主线模式为 main，展例 12301 批 609 号单列，不参加四人组比较。
- raw/main、raw/guest 保存身体所在位置、见到的线索、是否入室、工具状态、当下意向及最终转盘结果。events 记录可回答的题目。tick 是动作前绝对刻，mark 为可见纹理，scene 为桌边深度，y 是对方当刻伸手与否。负值为填充。condition、home、guest、group 由统计端用来匹配，个人只读前三类线索、顺序及揭示后的结果。主线的 prob 列顺序见 [CUES](CUES.md)。当日 08:00 算日程起点。
- assay 保存两种历史的逐次镜头、时钟、睡眠重温、测试与对调结果。partners 为两种纹理对应的出生编号，索引顺序按原历史的早晚频率对齐。prob 的后三个维度为历史、今天所见、读数方法。晚接手在本题为 0，resolved 记录实际推迟后的时刻，每次镜头只更新一次。step 读数沿用 D 的动作规则。
- e-natural 表统计训练与测试可见性，e-specific 表在同一网络上进行外观替换。后者由初测引出。各批内按相邻的两个搭档对组成四人组，共 192 组初测、24 组核对、208 组复测，绑定成员、三种童年和全部重复问答做 5,000 次重抽。

## 延长轮换副本

[方案摘要](results/long/LONG-plan.sha256) · [分析摘要](results/long-analysis.sha256) · [收缩系数](SHRINK.md)。重建时保留 results 中的方案摘要，尤其是独立于程序封存的 [E-shrink.sha256](results/E-shrink.sha256)。第一次在新工作副本运行时先捕获输入。已有登记时直接 check，内容不符会报错。复用旧的日末档需同时保留对应的 long-inputs。

~~~powershell
python -B long_life.py plan
python -B long_inputs.py capture all
python -B long_inputs.py check all
python -B long_inputs.py run initial --workers 5
python -B long_analysis.py initial
python -B e_shrink.py plan
python -B e_shrink.py initial
python -B long_inputs.py run confirm --workers 6
python -B long_analysis.py all
python -B e_shrink.py all
~~~

共 39 个批次与童年组合，每个六段。long/checkpoints 下 1 至 6 逐段接续，long/events 保存连续 336 天可见数据，第一段对照原 56 天事件。只要上一段输入、方案或本段输出发生变化，就不能静默复用旧结果。归档时补入的 [输入核对](long_inputs.py) 包含 D 末档、原 56 天对照、相关源码、配置和运行环境。它能验证登记后输入的一致性，无法倒查登记以前的变更。39 组输入与 234 段续档均通过复用检查。[核对记录](results/long/life-all.csv)

长短窗口都重新对半切分，分母互相重叠。all 为全部合格题，daily 为每人对每位搭档当日第一道。equal 是每人两位等量的训练和测试，比较误差按题汇总或按观察者汇总。长副本末档仅用于 [F 的轮换补测](../afterwork/EXTENDED.md)。主线的接续点仍在第 520 天末。
