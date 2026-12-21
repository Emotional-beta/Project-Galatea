# 复现材料 03

[第一次做成](results/第一次做成.html)　·　[第四种搭配](results/第四种搭配.html)　·　[四键台](results/四个无说明的按钮.html)　·　[学徒手记](results/学徒手记.html)　·　[结果解释](EVIDENCE.md)

四个页面都能在离线浏览器里单独打开。放一起可以互相跳转。复测时，居民的个人记录保持不变。点按钮或改设置只改变眼前这次试做。

## 从一个动作查到原始记录

1. 在“第一次做成”选 609 号、反复改变。点第 398 天 10:00 的记录。在[第 394 天的个人经历](results/panel/lives/3/day394.csv)中数每个按键后的读数，得到左表。总计 55 次到访、255 次按键。无余热、灯亮、手感 3 档这一格为零。在[此后 56 天的记录](results/aim/lives/3/day450.csv)找 `tick=57180`。那次在第 5 行后接缝，第一次有意做成三项组合。按键字母从 A 到 D 对应 0–3，接线 0312 依次是翻下片、等待、加热、降温。
2. 记录里的 `steps` 每步依次保存按前读数、动作、按后读数。读数依次是上片色点、下片色点、方向、余热、亮灭、手感。动作是按键编号、相对接缝位置、档位。页面行号为 `cut + offset + 1`。最后一键即使不使用档位也原样记录。查[三次手势的来历](results/aim/prior_gestures.csv)和[删步与换序](results/aim/day398.csv)，其中 `rep=-1` 表示原片，复测编号是表中序号加一。
3. 再练 32 次的起点来自[关联办法的第 450 天记录](results/aim/coupled_lives/3/day450.csv)，同一次首次成功的 `i=58`。查[第 618 天的练习表](results/refine/lives/3/day618.csv)中 `source_i=58` 的 32 行。查看[生活分支复测](results/refine/life_checks/cards.csv)中 `branch=3, first=1, second=0` 的 64 行。这里还换了接缝位置，与上一步只换抽签的 96 张分开统计。
4. [四键台](results/四个无说明的按钮.html)默认展示的是另一条线，609 号稳定分支的第 450 天第 11 张考题。查[原始答题记录](results/panel/lives/exam.csv)的 `subject=1, day=450, card=10, use=firm`，对应三个按钮的 `method` 分别为 `route`、`last`、`copy`。在“自己试试”中第 8 行 8 档按 C，接着按三次 A，最后按 D。三次 A 也可改成三次 B。[等效性检验](results/panel/order_probe_case.csv)
5. [学徒手记](results/学徒手记.html)展示第 227 至 338 天的固定台。表中 `row` 和 `row2` 从零起，页面行号各加一。练习记录分段追加，第 338 天的文件只含第 311 至 338 天，要看全部经历需按顺序接上第 254、282、310 天的文件。生活表的 `tick` 是动作前的时刻，每天 144 刻，第 1 天从 08:00 起算，每刻 10 分钟。

## 环境和依赖

本次使用 Python 3.13.5、NumPy 2.3.4、SciPy 1.15.3、Numba 0.62.1、Node.js 24.19.0。[材料 02 规则](../kiln/core.py)与[材料 01 抗剪求解器](../elastic.py)由 Python 直接加载。生活分支从 [002-G 第 226 天存档索引](../../eden/origins/results/people.csv)所列的八个文件出发，使用 [002-G 的原有时钟与存档](../../eden/origins/continue_chain.py)。个人存档、试验与页面在本目录下另存。计算结果表和 HTML 随脚本保留。

在项目根目录的 PowerShell 中执行。命令按依赖顺序排列。只查看页面无需运行。运行脚本会更新本目录下对应表格。复用现有练习缓存和个人存档用 `--resume`。若需从零重建，可把同一项目的源码、上游依赖和 002-G 起始存档复制到另一个工作目录，在该副本中使用空的 `apprentice/results` 目录。个体练习缓存位于 `results/work`。固定台的 `practice.py` 默认复用该缓存。

```powershell
Set-Location -LiteralPath 'experiments/matter/apprentice'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m unittest discover -v
```

### 固定台与生活的第一次接入

```powershell
python -B practice.py --workers 2
python -B life.py --workers 2 --resume
python -B exam.py controlled --workers 2
python -B exam.py lives --workers 2
python -B evidence03.py
python -B texture.py
python -B reuse.py
python -B turning_point.py
python -B build_desk.py
python -B desk_parity.py
```

[个人记忆](mind.py)读 `Sight`、`Move`、`Feel`。[记录转换](visits.py)只给出可见字段。较大的审计表还保存抽签、刚度、实际元素和能量差。核对 [随机动作](results/controlled/predictions.csv)、[分层选料](results/controlled/texture.csv)、[动作选择](results/controlled/choices.csv)、[严格旧动作](results/controlled/reuse.csv)以及[每个人各阶段](results/lives/progress.csv)。`shift` 是放大并移动锁角行的主检验。

### 四键台与工序重排

```powershell
python -B panel_life.py --workers 2 --resume
python -B panel_study.py controlled --workers 2
python -B panel_study.py lives --workers 2
python -B evidence03.py --panel
python -B path_evidence.py
python -B order_probe.py
python -B build_panel.py
python -B panel_parity.py
```

[物质操作](panel.py)和[按键学习器](sequence.py)分开，后者只得到可见转移。[接线](freeplay.py)由个人编号固定。第 394、450 天的存档都保留，后面的自定目标分支从第 394 天另开。原四键台达到要求后一般即停，重排对照保留全长。`hit` 表示交件达标，`ever` 表示中途曾达标，`fallback` 是没有可用动作而随机按下的次数。`new_buttons` 查所有旧片段的整段按键重复，`novel` 还包括档位和相对位置。

### 试探与变化迁移

```powershell
python -B probe_practice.py --workers 2 --resume
python -B probe_study.py --workers 2
python -B summarize_probe.py
python -B probe_study.py --natural --workers 2
python -B summarize_probe.py --natural
python -B probe_dials.py --workers 2
python -B first_study.py --workers 2
python -B summarize_first.py
python -B self_life.py --workers 2 --resume
python -B self_life.py --workers 2 --resume --coupled
python -B day398.py
python -B linked_study.py --workers 2 --resume
python -B crossed.py --workers 2 --resume
python -B summarize_crossed.py
```

[选择试探](inquiry.py)只用每次探索的第一步估计材料反应。[重组变化](effects.py)与[选定目标](aims.py)在上机前完成。三位目标码为余热、灯、手感，`013` 即无余热、灯亮、手感 3 档。`forecast` 是按每步 0.94 折扣的预期得分。`prior` 涵盖所有练习的中间状态。[首次目标表](results/aim/proposals.csv)和[后续独立验证](results/aim/linked/plans.csv)使用不同批次。后一张表用 `task=own` 查自选目标，空目标表示在出题前放弃。生活线的 `novel` 在本轮指个人在此前尚未感受过目标组合，须与 `hit=1` 合看。[首次达成](results/aim/lives/discoveries.csv)以每条生活分支和目标去重。[联合挑战](results/cross/exam.csv)的 `group=new, prior=0` 为主检验。

### 工序练习与最后复测

```powershell
python -B refine_life.py --workers 2 --resume
python -B steady.py controlled --workers 2
python -B steady.py lives --workers 2
python -B responsive.py --workers 2
python -B craft_rules.py --workers 2
python -B when.py --workers 2
python -B remember_life.py --workers 2 --resume
python -B verify_skills.py
python -B check_reload.py --workers 2
python -B build_first.py
python -B live_parity.py
```

[变体与淘汰](refinement.py)只围绕这位居民曾经做出的一个成品。[每张练习表](results/refine/controlled/training.csv)记录档位、相对位置、每次读数。[复测](results/refine/controlled/retained.csv)里 `original`、`retained`、`random`、`feedback` 分别对应首件固定操作、练后固定操作、从八种固定做法盲抽一种、按当前反馈逐步选键。[交换动作串](results/refine/response/cards.csv)在同人同料同缝内轮转，`donor_rep` 是提供动作的另一张。页面上的“接手”读取个人的逐步选择表和当下的面板信号。三个 `parity.py` 检查分别通过 Node 执行网页内的物质规则，核对 Python 的动作和结果。

[归纳短规则](craft_rules.py)从首次自定目标阶段提取成功记录。查[输出](results/rules/rules.json)的 `branch=3, first=1, second=0`。原始成功记录号在 `demo_ids`，三次分别为 58、59、62，均在[关联分支](results/aim/coupled_lives/3/day450.csv)按 `i` 找。树的 `low` 表示不超过阈值，`high` 表示超过。查[另换一批片](results/rules/learner.csv)，这里的列是达标张数。[降温时机](when.py)中的 `stop=-1` 表示来不及降温。`wait0` 到 `wait6` 是七个时机实测的交件状态。每个前缀在降温之前复制，余下的试验从复制前的状态继续。`live_parity.py` 另核对 640 张短规则复测片的每步动作及前后读数。

[生活中归纳](remember_life.py)从四键台第 394 天独立继续，前后两段访问记录分别为 `day450.csv`、`day506.csv`。以[第 450 天的个人记忆](results/remember/3/memory450.json)为例，`skills.10` 保存 609 号色点 10 的首次动作、短规则、示范号和两种做法各自的成功与失败次数。每次的两种抽样分数在到访表的 `samples`。第 506 天最后一次用短规则的这类料，查[生活记录](results/remember/3/day506.csv)中 `tick=72777`。用相同编号在[事后对照](results/remember/uses.csv)找另一种选择的结果。[复核](verify_skills.py)从之前的记录重新推导每一条规则、每一次选择和每次做法的两种后果。[读档检查](check_reload.py)按记录的到访时刻和地点，从第 394 天连续走，再在第 450 天重新载入，比较操作与个人记忆。

### 陌生搭配与线索选择

```powershell
python -B transfer_fixed.py --workers 2
python -B shortcut_fixed.py
python -B build_fourth.py
python -B transfer_panel.py --workers 2
python -B diagnostic_study.py --workers 2
python -B goals_check.py --workers 2
```

1. [归纳模型](invariance.py)按二值列的顺序从高到低编码。固定台的四列依次为上片色点、下片色点、纹理、翻面。候选均由程序生成。查[完整经历](results/symmetry/fixed/training.csv)和[新料](results/symmetry/fixed/cards.csv)时用 `key` 对应手记编号。`lamp0` 和 `lamp1` 是两个朝向的实测结果。网页的第 1 张对应 `card=0`。
2. [反向捷径](shortcut_fixed.py)按个人和纹理、翻面等量抽取相差一个、两个色点的旧经历。网页每次切换记录时的数值由[页面生成程序](build_fourth.py)用相同抽签重建，逐张核对[各组选择](results/symmetry/shortcut/cards.csv)。`missing` 只保留上片色点不同于考题的经历。
3. [全局归纳](transfer_panel.py)重用联合挑战记录，依赖 `crossed.py` 的输出。其余试验另开新编号。[选择线索](signal_choice.py)只看感受和按键，接线仅在[研究记录](diagnostic_study.py)中用来解释选中的按钮。查[线索权重](results/symmetry/selective/models.csv)时，`operation=1` 是加热，`field=2` 是灯。四乘四的 `attention` 存各键和各感觉的权重。`null` 存没有线索的权重。
4. [改变用途](goals_check.py)保留同一批练习，换新料。先对每人校验原来第一张的选择与结果，再看不同的目标和步数。[逐步记录](results/symmetry/uses/cards.csv)的 `hit`、`pooled`、`broken` 分别代表依照关系、合并旧料、打乱色点后再推断关系。
