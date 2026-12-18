"""Render the Chinese storybook using checked cohort tables and paired episode logs."""
import json
from pathlib import Path
from analyze import load_rows
from gallery import FILM
from islands import RESULTS,PREV,HERE

REPORT = RESULTS / "伊甸园-001C.html"


def pack():
    table = {(r["suite"], r["mode"], r["label"]):r for r in load_rows(RESULTS/"pooled.csv")}
    def row(s,m,l,name,detail):
        item=table[s,m,l]
        return dict(name=name,detail=detail,total=int(item["eligible"]),value=int(item["alive"]))
    def group(s,m,labels):
        return [row(s,m,*l) for l in labels]
    def script(name,text,rows,foot):
        return dict(name=name,text=text,rows=rows,foot=foot)

    plan=[
        ("single","只看眼前这一口","选目前估计更有用的果子。"),
        ("blind6","往后想，先把选择定好","这次试吃的结果不参与眼下对后五次选择的安排。"),
        ("look6","往后想，试过再决定","分别想一想吃完有用和没用，后五次会怎么选。"),
    ]
    trigger=[
        ("original","按原来的办法生活","她有时也会随机试别的。"),
        ("one","落空一次就多试","要拿果子时，多试过去拿得少的颜色。"),
        ("two","等两次落空再试","等同一个做法接连失灵两次。"),
        ("three","等三次落空再试","要求更多证据，再改变习惯。"),
    ]
    forget=[
        ("count","旧记录一直同样重要","每一次经历都记一票。"),
        ("slow","旧记录保留八成","一有新结果，旧证据的分量就减去两成。"),
        ("half","旧记录保留一半","新结果比前几次经历更有分量。"),
        ("fast","旧记录保留四分之一","最近几次经历很快就能扭转判断。"),
    ]
    def multi(title,intro,suite,labels,choices):
        return dict(title=title,intro=intro,choices=[script(name,text,group(suite,m,labels),foot)
                    for name,m,text,foot in choices])
    look=multi("试一口，到底有什么用？",
        "左边先想好后面吃什么。右边多想一步，假如试了紫果，有用就继续吃，没用就回去选红果。两边真正吃完都会继续学。下面看看有多少人能再活 256 秒。","evidence",plan,[
        ("永久换色","reverse","4,096 人出生，1,685 人活到第 256 秒。之后每座岛各自悄悄换色。",
         "右边有 827 人至少一次为了后面的选择，拿了眼下估计更差的果子。我们给了她推演的能力，判断哪种果子管用的经验来自她自己。"),
        ("偶尔漏一颗","once","只让第一颗本该有用的果子失效，之后照常。","这回，三种做法活下来的人一样多。"),
        ("一直不变","stable","一直由同一种果子提供能量。","没有人因为考虑后面的选择，特意改拿眼前估计更差的果子。"),
        ("每十颗约漏一颗","loss","营养颜色一直没变。有营养的果子每次有一成机会没效果。","如果坏果子只是偶尔出现，频繁尝试就要付出代价。")])
    alarm=multi("一次没吃饱，就该换吗？",
        "再看 001-B 里活到了第 256 秒的 824 人。这里把推演拿掉，改用一个简单的办法。过去常能恢复体力的做法接连落空，就在接下来的 42 秒多试另一种颜色。","classic",trigger,[
        ("只有一颗例外","once","第一颗本应补回体力的果子没有效果，以后的果子都正常。",
         "只等一次就改变习惯，少活下来了 230 人。等第二次落空，就没把偶然当成永久改变。"),
        ("从此换色","reverse","从第 257 秒开始，原来有用的颜色一直没再起效。","这时早点尝试才有利。另有一组在警觉后连走路和等待都选得更随机，只有 15 人活下来。"),
        ("一直不变","stable","两种果子的作用始终不变。","在这组消化时间固定的岛上，没人发出警报。")])
    memory=multi("把什么忘掉，才有帮助？",
        "走路和吞咽照旧学。另用一份小记录，记住每种颜色过去有多少次帮上了忙。这里都只看眼前这一口，只改变旧记录的分量。另四批岛一共 1,701 人进入比较。","predict",forget,[
        ("永久换色","reverse","换色后一直没有换回来。","一直把旧经历和新经历看得同样重，她就很难放弃过去有效的选择。"),
        ("偶尔漏一颗","once","只有一颗本应补回体力的果子没效果。","过快忘记以前吃对的经历，这一次反而吃亏。"),
        ("两次换色","return","换色后过了 128 秒，又换回原来的颜色。","环境再次改变，旧习惯要再调整一次。"),
        ("一直不变","stable","果子的作用始终不变。","稳定环境里，四种做法的存活人数相同。")])
    replica=load_rows(HERE/"cycle"/"replica"/"summary.csv")
    sleep_rows=[]
    for a,name,detail in [("none_awake","保持清醒","照常走路、拿果、进食。"),
                          ("fixed_rest","到点就睡","每隔 64 秒停下来睡 6 秒，哪怕肚子还饿。"),
                          ("deadline_rest","先等一等","先等体力回到 80 点，最多等 32 秒就睡。"),
                          ("fed_rest","吃饱再睡","等不到 80 点，就跳过这一次。")]:
        r=next(t for t in replica if t["seed"]=="all" and t["mode"]=="reverse" and t["arm"]==a)
        sleep_rows.append(dict(name=name,detail=detail,total=int(r["n"]),value=int(r["alive"])))
    sleep=dict(title="睡一觉，能帮她改变习惯吗？",
        intro="睡着时不能拿果子，时间照走，胃里吃过的东西仍会消化。这里睡着和醒着一样消耗体力。用新一批岛复测，下面是营养颜色调换后活到最后的人数。",
        choices=[script("换色后","",sleep_rows,
        "吃饱再睡比强制定时睡多活了 101 人。和一直清醒相比，只多了 17 人，这个差距还不能确定。")])
    def budget(label):
        return group("joint","reverse",[
            (label,"照常生活","身体消耗和学习方式都和以前一样。"),
            (label+"_soft","失败时，少记一点坏印象","连续 24 秒，把学习时的负反馈减为四分之一。"),
            (label+"_sleep","省力，睡 6 秒","每秒只用四分之一点体力，暂停行动。"),
            (label+"_awake6","同样省力，继续活动 6 秒","每秒也只用四分之一点体力，还能找吃的。"),
            (label+"_awake24","同样省力，继续活动 24 秒","有时间多尝试几次，最多省下 18 点体力。")])
    grace=dict(title="失败时，怎样帮她争取一点时间？",
        intro="又有 1,711 人参加了这次比较。曾经管用的做法接连两次失效后，每人只有一次得到帮助的机会。下面是永久换色后活到终点的人数。",
        choices=[script("会想后面几口","她保留八成旧经验，也会考虑试吃带来的线索。",budget("slow6"),
                        "同样少消耗六秒的体力，继续活动比睡着多活了 103 人。"),
                 script("很快淡忘旧经验","她只保留四分之一旧经验，选择眼前更有把握的果子。",budget("fast"),
                        "这组继续活动比睡着多活了 69 人。身体省力，让她有机会赶在体力耗尽前找到下一口。")])
    info=load_rows(HERE/"information"/"results"/"pooled.csv")
    rates=[next(x for x in info if x["case"]==key) for key in ("cost0","early","cost2","cost3","cost4","cost5")]
    smell=dict(title="她肯花体力，先闻一闻吗？",
        intro="又做了一个小实验。每一口有营养的颜色都重新抽取，气味有九成机会给出有效线索。她自己学习闻不闻、怎么根据气味选。闻本身没有奖励。",
        cost=[dict(cost=int(r["cost"]),early=100*float(r["early_rate"]),late=100*float(r["late_rate"])) for r in rates],
        choices=[],foot="每闻一次花 1 点体力时，气味有用，她后来在 71.5% 的机会里选择闻。气味没有用，这个数字降到 40.3%。在另一批岛上，气味中途失去用处，她愿意闻的平均概率从 66.8% 降到 42.3%。",
        extra="如果只是想早点知道呢？已经吞下果子，接下来三秒什么也做不了。她可以看一个准确信号，或一个随意闪动的信号。两个都免费，42,522 次选择里，她有 49.9% 选了准确信号。这一版只从身体感受里学偏好，提前知道本身没给她带来好处。")
    notes=[
        "每个人只活一次。两个小岛展示相同起点的两种生活。选入回放的是便于看出差异的案例，下面各组数字来自整批岛。",
        "她能看到方向、手里的东西，能感觉自己的体力。不知道营养在哪一边，也没人通知她哪一秒换了颜色。上方有营养的颜色是给观察者看的。",
        "时间按每秒一次选择计算。体力为零时生命结束。除特别说明外，吃对后 3 秒补 10 点，前 60 秒每秒用半点，之后每秒用 1 点。活到最后指换色或其对照时刻后再活 256 秒。",
        "第一组在第 256 秒分组，之后每座岛在第 288 至 383 秒之间随机选一个时刻。60 号岛上，做出选择前，她估计红果有约 60% 的机会帮上忙，紫果约 50%。实际吃完之前，她无法知道这次猜得准不准。",
        "她先从以往经历中找出哪一种持物动作常在体力恢复前发生。比较两种果子时，试过再决定的版本估算这一口和后面五口的收获。每次新结果到来，都保留八成旧证据。",
        "警觉后的休息也单独试过。在 824 人里，两次落空就多试有 210 人存活。警觉后立即睡六秒、只用平常四分之一的体力，有 202 人存活。保持清醒，享受相同六秒的低消耗，有 215 人存活。",
        "闻气味的实验保留了原来的移动习惯，另加闻取和选色两项可学习的选择，简化了拿取和消化过程。每次闻都扣除相应体力。滑条中的百分比按前后各 64 秒内的实际机会统计。",
        "提前知情的实验里，单独学预测的记录能用可靠提示猜对 93.4% 的身体回报正负。这个预测没有参与下一步选择，选择只看身体回报。"
    ]
    return dict(title="她为什么选了没那么有把握的紫果？",
                lead="第 375 秒，两边都估计红果有六成机会补回体力，紫果只有五成。右边却拿起了紫果。试一口，能帮她决定接下来吃什么。",
                stories=json.loads(FILM.read_text(encoding='utf-8')),sections=[look,alarm,smell,memory,sleep,grace],notes=notes)


def build():
    payload=json.dumps(pack(),ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("</",r"<\/")
    three=(PREV/"vendor/three.min.js").read_text(encoding="utf-8")
    license_text=(PREV/"vendor/THREE-LICENSE.txt").read_text(encoding="utf-8")
    scene=(PREV/"scene.js").read_text(encoding="utf-8")
    assert "</script" not in (three+scene).lower()
    html=(HERE/"viewer.txt").read_text(encoding="utf-8")
    for k,src in [("__THREE__","/*\n"+license_text+"\n*/\n"+three+"\n"),("__SCENE__",scene),("__DATA__",payload)]:
        assert html.count(k)==1
        html=html.replace(k,src)
    REPORT.write_text(html,encoding="utf-8")
    print(REPORT,REPORT.stat().st_size)


if __name__=="__main__":
    build()
