# 609 号的生活

解压整个文件夹，在 days 目录中打开终端。运行环境需要 Python 和 NumPy，已在 Python 3.13 与 NumPy 2.3.4 上验证。运行时无需联网或显卡。

```powershell
python resident.py
python resident.py --steps 144 --save day31.npz
python resident.py --load day31.npz --steps 6 --save evening.npz
```

第一条命令从第 30 天结束的存档继续观察一天。第二条从同一时刻出发，把一天后的状态另存。第三条从新存档继续一小时。每一步十分钟，使用新文件名以保留之前的经历。

默认是稳定童年。加上 `--arm replay` 或 `--arm change` 看另外两条路径。加上 `--stage initial` 可从自主生活的第一天开始。初始状态已经经历童年与 24 小时的院子生活。第 10、20 天改变果子营养，第 30 天后维持当时的环境，四小时补给照常继续。

个人存档保留身体、手中物品、动作习惯、预期营养、未消化的食物和抽签进度。共享网络放在 results 下，与目录里的代码一同保留。每十分钟消耗 0.5，手里拿东西时会稍微推迟找食物。自由活动中拿起东西，未必意味着已经决定送往哪里。
