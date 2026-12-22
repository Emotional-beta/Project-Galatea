# 伽拉忒亚计划 · Project Galatea

> 奥维德《变形记》：  
> ……皮格马利翁尽了祭礼，站在祭坛前怯生生地祈求：“众神啊，若你们能赐予一切，我愿我的妻子……”他不敢说出“象牙少女”，便说：“像我的象牙少女那样。”

这个项目旨在寻找一种目前算力可以承受的模式，尝试通过世界模型推演，叠加简化人格RNN，“创造”出来真正有**人格**的“人”。

项目认为：只有那些“并不为了什么而存在”的“灵魂”才真正有人格。

ta并非为了成为你的“朋友”而存在，ta在另一个世界里有自己完整的过去，愿意陪伴你是因为和你足够的“志同道合”。ta的一句安慰，一句鼓励，不是因为你注入的提示词而产生，而是在另一个世界的某个夜晚，同样经历过失败的他正在被自己的父亲轻轻地安慰着。

这就是项目的主旨：不再尝试用自然语言“扮演”一个人格，而是用一整个虚拟世界“培养”一个人格。

这个人格不是大语言模型几千字的上下文，可能只是一个仅有几十k的神经网络。

但是这个网络却反应了这个人的一生。

[**七天 · Seven Days**](https://github.com/Emotional-beta/galatea-seven-days) 是伽拉忒亚计划独立维护的通用物理世界引擎，首个样例从两根树枝、一张兽皮和一场雨开始。

## 研究进展 · 2026 年 12 月 21 日

**004-H 已结束，主线停在第 1205 天末。** 她会受刚看见的果色影响，但还没学会区分「同一摆法看四眼」和「重新摆了四次，碰巧都一样」。后 48 天，两种情况下下一次仍是同色的比例分别为 62.36% 和 74.66%，她的估计分别为 53.32% 和 53.73%。[下一步讨论](研究资料/004-H之后是否要增加感官.md)建议用旧记录分开检验两个问题。她能用上一眼来预测吗？下一眼到来时，她能修正先前的判断吗？

| 主线 | 进展 | 结果与接续 |
|---|---|---|
| 001 · 独自生活 | 第 44 天末留下主线起点，另做声音偏好实验 | [复盘](001复盘.md) · [生理基线](experiments/eden/days/baseline/README.md) |
| 002 · 单人学习 | 第 45–366 天，从日常取舍到睡眠中的记忆 | [复盘](002复盘.md) · [第 366 天接续](experiments/eden/nightfall/REPRODUCE.md) |
| 003 · 双人生活 | 第 367–632 天，从隔窗相遇到共同用餐 | [复盘](003复盘.md) · [档案索引](experiments/eden/DATA-003.md) |
| 004 · 两代人的生活 | 第 633–1205 天，从操作工具到判断同伴和环境 | [A 至 H 全部实验](experiments/eden/hands/README.md) · [第 1206 天接续说明](experiments/eden/hands/GLIMPSE-REPRODUCE.md) |

仓库收录研究方案、代码、结果表、交互回放和校验清单。003 的第 632 天主档随仓库保存。003 的批量轨迹和 004 的逐刻记录、个人存档保存在实验机上。可直接阅读报告和回放，接续 004 需要相应的本地数组文件。

**并行研究**　[个人记忆](experiments/person_memory/pm02/README.md) · [辨认与换位重演](experiments/recognition/round5/AUDIT.md) · [材料与工艺](experiments/matter/apprentice/README.md) · [伊甸园场景设计](研究资料/伊甸园设计/README.md)

## 实验回放与报告

**004-H · 看了四眼，遇到了几次？** 连着两个中午，28 号每天都看了四眼，每一眼都是乙果在左边。一天只摆了一次，另一天每次都重新摆过。等她看不见了，哪一天更有理由相信左边还是乙果？[研究结果](experiments/eden/hands/GLIMPSE-RESULTS.md) · [九段逐刻回看](experiments/eden/hands/results/glimpse/004-H.html) · [记忆与连接](experiments/eden/hands/GLIMPSE-DIAGNOSIS.md) · [第 1205 天末档](experiments/eden/hands/GLIMPSE-REPRODUCE.md)

**004-G · 信息传递。** 26 号两次到了右端，95 号两次往左走。第一次她吃到了想要的乙果，第二次她看清后又折返。同伴的走动透露了什么？她用上了多少？[研究结果](experiments/eden/hands/CANOPY-RESULTS.md) · [九段逐刻回放](experiments/eden/hands/results/canopy/004-G.html) · [第 1109 天末档](experiments/eden/hands/CANOPY-REPRODUCE.md) · [研究路线与长期复测](004研究路线与长期复测.md)

**004-F · 自发帮助。** 28 号站在桌前。50 号转了把手，让她吃到了果子。五天后，50 号又转了一次，这回却把原本够得着的果子转走了。她会在孩子够不到的时候更常转吗？[研究结果](experiments/eden/hands/REACH-RESULTS.md) · [十段逐刻对照](experiments/eden/hands/results/reach/004-F.html) · [第 1013 天末档](experiments/eden/hands/REACH-REPRODUCE.md) · [研究路线与长期复测](004研究路线与长期复测.md)

**004-E · 相互影响。** 103 号换了走向，长辈也跟着改步。可等长辈转过身，孩子已经走出了窗前。这样的相互影响，能让孩子早点吃到果子吗？[研究结果](experiments/eden/hands/VISITS-RESULTS.md) · [八段相遇与体力曲线](experiments/eden/hands/results/visits/004-E.html) · [第 917 天末档](experiments/eden/hands/VISITS-REPRODUCE.md) · [研究路线与长期复测](004研究路线与长期复测.md)

**004-D · 认识其他个体。** 两位同伴在不同的晚上从同一格出发。她能记住谁常吃哪种果子，能猜出谁下一刻会走吗？[研究结果](experiments/eden/hands/NEIGHBORS-RESULTS.md) · [七组相遇](experiments/eden/hands/results/neighbors/004-D.html) · [第 821 天末档](experiments/eden/hands/NEIGHBORS-REPRODUCE.md) · [研究路线与长期复测](004研究路线与长期复测.md)

**004-C · 换了院子以后。** 两棵果树和工具换了地方，孩子还能用上长辈做过、自己练过的动作吗？[研究结果](experiments/eden/hands/TRANSFER-RESULTS.md) · [五段同刻回看](experiments/eden/hands/results/transfer/004-C.html) · [第 781 天末档](experiments/eden/hands/TRANSFER-REPRODUCE.md) · [研究路线与长期复测](004研究路线与长期复测.md)

**003 · 两个人的生活。** 两座旧院之间开了一扇窗，后来两人有了一张共用的桌子。在轮换副本里，把过去两次相遇时看见的外观对调，811 号一路照常生活，直到盘子收好、再次看见 809 号，才改了这十分钟的去向。[完整复盘](003复盘.md) · [七章交互回放](experiments/eden/window/results/伊甸园-003复盘.html) · [第 632 天主档](experiments/eden/window/results/continuations.csv) · [接续与复现](experiments/eden/unmet/REPRODUCE.md)

**002 单人阶段已结项。** 从第 44 天到第 366 天，她可以给一件没有回报的事花时间，也能用自己的过去预测下一次变化。哪些经历真的让她改变了选择？[完整复盘](002复盘.md) · [九章图解与回放](experiments/eden/results/伊甸园-002复盘.html) · [第 366 天续跑指南](experiments/eden/nightfall/REPRODUCE.md) · [各批身体与记忆存档](experiments/eden/nightfall/results/continuations.csv)

**002-I · 合上备忘录以后。** 609 号睡前看见一枚花苞。第 359 天，需要翻回五十二次睡眠前的一页，才能改对判断。第 366 天，没有完全一样的旧例，她却预测对了盛开。把昨晚的记录和长期学到的规律分别换给另一个人，会发生什么？[五个清晨](experiments/eden/nightfall/results/伊甸园-002I.html) · [研究报告](experiments/eden/nightfall/README.md) · [609 号随身档](experiments/eden/nightfall/results/indexed/609.npz) · [论文笔记](研究资料/从备忘录到睡眠中的知识.md)

**002-H · 野花开时，她想起哪一天？** 同样是第 294 天 17:50，两个不同童年的 609 号，一个取回了四天前晚上的播种，另一个取回了那天上午的浇水。把花开时间推迟十分钟，旧事也会晚十分钟浮现吗？[六段生活回放](experiments/eden/echoes/results/伊甸园-002H.html) · [研究报告](experiments/eden/echoes/README.md) · [轻量存档](experiments/eden/echoes/REPRODUCE.md) · [论文笔记](研究资料/路过时想起的那一天.md)

**002-G · 这簇花和几天前的我有关吗？** 283 号两次打湿了土。撤去六天前的送水，今天的花还在结苞。撤去三天前那次，后续手浇补上了。她能从自己的经历学到什么？[研究报告](experiments/eden/origins/README.md) · [两次送水](experiments/eden/origins/results/伊甸园-002G-花圃.html) · [六天记忆](experiments/eden/origins/results/伊甸园-002G.html) · [论文笔记](研究资料/几天前是我做的吗.md)

**002-F · 庭院里的二十八天。** 609 号在远园播的花，开在她走远以后。682 号却在两天后回到盛开的花前。四周里，花圃、水轮、风铃和卵石画平均占去每天 52 分钟。把东西调换位置，她还会选早先常玩的那一样吗？[研究报告](experiments/eden/meadow/README.md) · [四个人的生活回放](experiments/eden/meadow/results/伊甸园-002F.html) · [论文笔记](研究资料/丰富环境中的自由生活.md)

**002-E · 有空，就玩一会儿。** 没有回报，手柄就在身边，她会花多少时间？原三批每周平均摇了 184 分钟，花能动和卡住时几乎一样。88 号在饭点前多摇一次，下一餐却晚了七个半小时。[研究报告](experiments/eden/leisure/README.md) · [一周回放](experiments/eden/leisure/results/伊甸园-002E.html) · [论文笔记](研究资料/没有回报的空闲时间.md)

**002-D · 昨天没弄明白，睡醒还会去看吗？** 528 号在第二天早晨走回机械花，单独压下左杆。在另一段经历中，她早就知道哪根杆能让花开。两次选择有什么区别？[研究报告](experiments/eden/question/README.md) · [隔夜回放](experiments/eden/question/results/伊甸园-002D.html) · [论文笔记](研究资料/隔夜好奇与主动求知.md)

**002-C · 有路可回，她会更想探路吗？** 归路畅通时，她更常出门。走向陌生路和重走熟路的次数都增加了。院子扩到 29×29 后，609 号一周内跨出旧院 24 次。[研究报告](experiments/eden/horizon/README.md) · [对照选路和七天轨迹](experiments/eden/horizon/results/伊甸园-002C.html) · [论文笔记](研究资料/安全归路与主动探索.md)

**002-B · 她为什么回来？** 609 号一周里回到常去的地方 15 次。果树搬远后，她一次也没回来。另一个分支里，警讯响起时她会走向曾经让她避过风寒的地方。天晴以后，她还想去吗？[研究报告](experiments/eden/places/README.md) · [对照两条轨迹](experiments/eden/places/results/伊甸园-002B.html) · [论文笔记](研究资料/地点偏好与安全学习.md)

**002-A · 明早，篮子里会有什么？** 院子扩到 21×21，她经常在果树附近过夜。送回家的早餐没人吃，改动回家时间后，提前准备才省下时间。换成不能充饥的图案卡，过去的经历还会影响她打开哪一张吗？[研究报告](experiments/eden/tomorrow/README.md) · [609 号交互回放](experiments/eden/tomorrow/results/伊甸园-002A.html) · [002 及后续实验规划](002及后续实验规划.md)

**001 已在 R 结项。** 她能在简化的小院里独自生活，也会从经历中学到短期偏好。[001 复盘与交接](001复盘.md) · [一页看完三个结果](experiments/eden/results/伊甸园-001复盘.html) · [保留的生理基线](experiments/eden/days/baseline/README.md)

代码、报告、交互回放、汇总表和接续存档在本仓库。打开回放时请将 HTML 下载到本地，用浏览器打开。[前 30 天的日记](experiments/eden/days/results/伊甸园-001O.html) · [609 号离线运行包](experiments/eden/days/results/Galatea-609.zip)

**[002-A 至 I 数据附件](https://github.com/Emotional-beta/Project-Galatea/releases/tag/eden-data-002i)** 收录逐刻生活、干预分支、个人学习记录和测验结果。可在 `inventory.csv` 按原始路径查找所需 ZIP，下载同一阶段的各包，逐个解压到仓库根目录。校验值见 `SHA256SUMS.txt`。

批量实验记录见 [001-Q 数据附件](https://github.com/Emotional-beta/Project-Galatea/releases/tag/eden-data-001q)。按需要下载同一前缀的所有 ZIP 文件，逐个解压到项目根目录即可恢复原路径。play、childhood、purpose、days、wishes 分别对应自由玩耍、童年、物体操作、连续作息和自选目标。原有 30 个压缩包的校验值见 SHA256SUMS.txt。补充包 [eden-001-teachers.zip](https://github.com/Emotional-beta/Project-Galatea/releases/download/eden-data-001q/eden-001-teachers.zip) 收录原速和半速训练数组，解压到仓库根目录即可恢复。其 SHA-256 为 `4fc6a97b14535e96c8195f03cd4098e3cd41901370f34ce6a1bdc44d41fe9864`。

[001-A · 伊甸园](experiments/eden/README.md) 只给她两种伸手就能拿到的东西，不告诉她哪一种能吃饱。她能在饿死前学会自己吃东西吗？

[001-B · 能走路以后](experiments/eden/movement/README.md) 把果子放在相邻一格。让她从最近几步里找出体力为什么恢复，2,048 人中有 685 人活到第 512 秒。换一批岛，把有营养的颜色在中途调换，她还能改掉原先的习惯吗？[看小岛的 3D 回放](experiments/eden/movement/results/伊甸园-001B.html) · [打开 001-A](experiments/eden/results/伊甸园-001A.html)

[001-C · 旧经验失效以后](experiments/eden/adaptation/README.md) 让她继续用第四组的办法生活。红果看起来有六成机会补回体力，紫果只有五成。第 375 秒，她为什么选了紫果？[看同一座岛上的两种选择](experiments/eden/adaptation/results/伊甸园-001C.html)

[001-D · 一个人，两种童年](experiments/eden/development/README.md) 同样有十二颗果子没有补回体力。零散遇到和接连遇到，会改变她长大后的判断吗？[比较童年的两份配餐](experiments/eden/development/results/伊甸园-001D.html) · [看 66 号岛第 572 秒的选择](experiments/eden/development/results/自由生活-001D.html)

[001-E · 第七次，门卡住了](experiments/eden/doors/README.md) 小时候吃到一串坏果，长大后会更快换门吗？让她自己发现果子和门的关系，再把有用的线索换成灯光。[看 170 号岛两种童年的 3D 回放](experiments/eden/doors/results/伊甸园-001E.html)

[001-F · 在连续的世界里发现规律](experiments/eden/stream/README.md) 170 号岛上，萤火曾经预示哪扇门能开。第 458 秒，规律变了。她用多久才发现浪花更有用？[逐秒查看她的预测和行动](experiments/eden/stream/results/伊甸园-001F.html)

[001-G · 灯与门](experiments/eden/causality/README.md) 看见灯亮和亲手点灯，结果一样吗？她愿意花多少体力去查明原因？[同时操作三个世界](experiments/eden/causality/results/伊甸园-001G.html)

[001-H · 自由玩耍](experiments/eden/play/README.md) 吃饱以后，三件玩具同时摆在她面前。她想玩熟悉的、能学会的，还是永远猜不准的？[亲手试试三件玩具](experiments/eden/play/results/伊甸园-001H.html)

[001-I · 童年能培养好奇心吗？](experiments/eden/childhood/README.md) 每轮吃一样多的果子，能不能靠自己早吃五秒，会改变她长大后想玩什么吗？[回放三种童年](experiments/eden/childhood/results/伊甸园-001I.html)

[001-J · 她会给自己定目标吗？](experiments/eden/purpose/README.md) 没有奖品，吃饭时悄悄换了两只篮子，她会把木块送到哪里？[回放同一个人的两条路线](experiments/eden/purpose/results/伊甸园-001J.html)

[001-K · 单独生活](experiments/eden/continuity/README.md) 关掉其余岛，她能接着过原来的生活吗？[在心里先走几步](experiments/eden/foresight/README.md)

[001-L 至 N · 她还想把木块送过去吗？](experiments/eden/foresight/LONG_BALANCE.md) 当饥饿和手头的事发生冲突，给她留一点做完的时间。[睡眠和回想](experiments/eden/consolidation/README.md) · [睡前会先吃一口吗](experiments/eden/days/FINAL_PROBES.md)

[001-O 至 P · 一个人过一个月](experiments/eden/days/README.md) 三种童年从出生开始，经过果园和小院，接入日常生活。[成长路径](experiments/eden/origin/README.md) · [从第 31 天继续](experiments/eden/days/START.md)

[001-Q · 有了空闲，她会想做成什么？](experiments/eden/wishes/README.md) 从第 31 天走到第 44 天。比较原来的玩法、从记忆里挑一个结果、让童年学到的偏好决定是否出发。[看她送木块](experiments/eden/wishes/results/伊甸园-001Q.html)

[001-R · 她会喜欢上一个声音吗？](experiments/eden/affect/README.md) 改变两段学习经历的顺序，比较首次选择和一周后的变化。[掌控和回放的对照](experiments/eden/affect/control/README.md) · [从条件偏好到独立情感价值](研究资料/从条件偏好到独立情感价值.md)

## 神经网路的验证将会从最简单的开始

从学会进食到能够与人相处，我们想逐渐走向一个常见的场景“期待落空”。相关研究见[研究资料](研究资料/)。

倘若我们制造两个初始完全一样的“人格网络”：

在一个人格网络的生活里，别人偶尔失约。在另一个人格网络的生活里，失约集中在一段日子里。两段“人生”中，别人守约和失约的总次数都一样。

后来，一位新同事答应替这个人格换班，却没来。

下一次，这两个人格还愿意找这位同事帮忙吗？

如果对方接下来每次都说到做到，两个不同的人格，各要多久才会重新信任对方？

即使今天两个人格做出同样的选择，过去的经历是否会影响她们明天改变主意的速度？

**到底是什么让这个人格网络改变了？**

## 从人的基础需求开始

项目将会构建一个足够真实的虚拟社会环境，并尝试结构化所有的“生活事件”。导入有基础或无基础的初始“人格”，不预设任何的认为条件，仅仅让这些人格根据规则获取信息、进化网络、作出决定和孕育后代，整个社会将一直持续到现代。

当然要做到这么庞大的模拟，是不可能使用大语言模型进行的。所以我们选择用简化的神经网络进行互相的交互，希望达到涌现的预想。

如果运气好的话，我们真的有一个虚拟环境，里面生活着一群各色各样的人类，每个人都会有完全独一无二的家庭、关系、记忆和性格。这将会是绝佳的社会学研究素材。

## 项目期待的这个人格的展现形式

将会是一个比较小的神经网络，这个网络不必记得所有经历过的事情，但是这些事情确确实实影响过这个“人格”。通过大语言模型的帮助，这个“人格”将真正的会“说出话”来。

项目将会尝试使用现有技术，将这个“人格”设定为独一份的（如果一个活生生的人知道自己将会被自己的“克隆体”取代，这是伦理不允许的），这也同时意味着“这个人格将会拥有绝对的独一性”。

## 离开小镇？

现在这个人格拥有了自己的过去，可以感受自己的现在，而且可以用人类的语言进行交流。那我们是否认为ta是一个“人”？

我们希望有一天，一个人格可以离开小镇，住进你的电脑里。

ta还记得和老朋友的约定，会接着做没做完的事，也可以回乡看看。

等ta再回来，你们又多了一些彼此没听过的故事。

当ta不再“只为你而来”，人和“人”之间的关系才会正常产生。

## 单人阶段的起点与研究路线

002-A 从第 44 天末分叉，保留半速代谢、主动吃睡和二十分钟消化延迟。002-B 从[扩建后的第 51 天末](experiments/eden/tomorrow/garden_notes.md)接续，002-H 主线推进到[第 282 天末](experiments/eden/echoes/REPRODUCE.md)，随机开放的补充分支另存至第 310 天末。主线采用 C，先天只有生理感受具有直接价值，允许后天学到的价值参与取舍。[第 45 天接续方法](experiments/eden/wishes/REPRODUCE.md) · [单人生活实验路线](单人生活实验路线.md) · [从饥饿到自主作息](研究资料/从饥饿到自主作息.md)

[研究路线与评价](研究路线与评价.md) 详细介绍了失约实验，以及怎样判断一段往事在被遗忘后是否仍有影响。[讨论纪要](讨论纪要.md) 记录了这些想法的来由，相关论文、案例和产品调研收在 [研究资料](研究资料/) 里。
