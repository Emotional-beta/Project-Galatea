# 伽拉忒亚计划 · Project Galatea

> 奥维德《变形记》：  
> ……皮格马利翁尽了祭礼，站在祭坛前怯生生地祈求：“众神啊，若你们能赐予一切，我愿我的妻子……”他不敢说出“象牙少女”，便说：“像我的象牙少女那样。”

这个项目旨在寻找一种目前算力可以承受的模式，尝试通过世界模型推演，叠加简化人格RNN，“创造”出来真正有**人格**的“人”。

项目认为：只有那些“并不为了什么而存在”的“灵魂”才真正有人格。

ta并非为了成为你的“朋友”而存在，ta在另一个世界里有自己完整的过去，愿意陪伴你是因为和你足够的“志同道合”。ta的一句安慰，一句鼓励，不是因为你注入的提示词而产生，而是在另一个世界的某个夜晚，同样经历过失败的他正在被自己的父亲轻轻地安慰着。

这就是项目的主旨：不再尝试用自然语言“扮演”一个人格，而是用一整个虚拟世界“培养”一个人格。

这个人格不是大语言模型几千字的上下文，可能只是一个仅有几十k的神经网络。

但是这个网络却反应了这个人的一生。

**001 已在 R 结项。** 她能在简化的小院里独自生活，也会从经历中学到短期偏好。她能否在不再期待食物时，仍然为喜欢的声音学习一种新动作？[001 复盘与交接](001复盘.md) · [一页看完三个结果](experiments/eden/results/伊甸园-001复盘.html) · [保留的生理基线](experiments/eden/days/baseline/README.md)

代码、报告、交互回放、汇总表和接续存档在本仓库。打开回放时请将 HTML 下载到本地，用浏览器打开。[前 30 天的日记](experiments/eden/days/results/伊甸园-001O.html) · [609 号离线运行包](experiments/eden/days/results/Galatea-609.zip)

批量实验记录见 [001-Q 数据附件](https://github.com/Emotional-beta/Project-Galatea/releases/tag/eden-data-001q)。按需要下载同一前缀的所有 ZIP 文件，逐个解压到项目根目录即可恢复原路径。play、childhood、purpose、days、wishes 分别对应自由玩耍、童年、物体操作、连续作息和自选目标。每个压缩包可独立解压，校验值在 SHA256SUMS.txt。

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

## 目前进展

后续保留半速代谢、主动吃睡和二十分钟消化延迟，以第 44 天末的完整存档作为共同起点。主线采用 C，先天只有生理感受具有直接价值，允许后天学到的价值参与取舍。[第 45 天接续方法](experiments/eden/wishes/REPRODUCE.md) · [单人生活实验路线](单人生活实验路线.md) · [从饥饿到自主作息](研究资料/从饥饿到自主作息.md)

[研究路线与评价](研究路线与评价.md) 详细介绍了失约实验，以及怎样判断一段往事在被遗忘后是否仍有影响。[讨论纪要](讨论纪要.md) 记录了这些想法的来由，相关论文、案例和产品调研收在 [研究资料](研究资料/) 里。
