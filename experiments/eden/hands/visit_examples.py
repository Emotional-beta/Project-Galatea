"""Read paired frames from the sealed 004-E visits. No simulated trajectories here."""
import json
from visit_base import *
from visit_kernel import G,D,KEY,SITE,KID_KEY
from visit_probe import field
from visit_retrace import load_probe
from visit_paths import key
from frames import CENTERS

NAMES = {"initial":"初测","replication":"复测"}
ARM = {"stable":"稳定","replay":"回放","change":"改变"}
DIR = ["向左","向右","向上","向下"]
ACT = DIR + ["放下物件","向左推","向右推","向上推","向下推","拿起物件",
             "留在原地","吃甲果","吃乙果","睡觉","走向甲果","走向乙果"]


def stamp(t):
    day,slot = divmod(int(t),DAY)
    hr,minute = divmod((slot*10+480)%1440,60)
    return f"第 {day+1} 天 {hr:02d}:{minute:02d}"


def who(r):
    return (f'{NAMES[r["group"]]}　{r["seed"]} 批的 {r["id"]} 号孩子与 '
            f'{r["elder_seed"]} 批的 {r["elder_id"]} 号长辈 · {ARM[r["arm"]]}童年')


def grid(pos,site):
    if site is None:
        assert 0<=pos<25
        return int(pos)
    if not 0<=pos<len(G.X):
        return -1
    x = int(G.X[pos]-CENTERS[site,0])+2
    y = int(G.Y[pos]-CENTERS[site,1])+2
    return 5*y+x if 0<=x<5 and 0<=y<5 else -1


def place(k):
    if k==9:
        return "这一刻看不见对方"
    assert 0<=k<9
    return f"对方投影在九格的第 {int(k)//3+1} 行第 {int(k)%3+1} 列"


def board(title,who,start,end,act,k,prob=None,site=None,description=None):
    a,b = grid(int(start),site),grid(int(end),site)
    if prob is not None:
        assert 0<float(prob)<=1
    return dict(title=title,start=a,end=b,action=who+" · "+ACT[int(act)],
                probability=None if prob is None else float(prob),
                caption=description or place(k)+"。")


def pair(label,time,detail,panels):
    return dict(label=label,stamp=stamp(time),tick=int(time),detail=detail,size=5,
                left=panels[0],right=panels[1])


def read_window(r):
    z = readnp(visitor_file(int(r["elder_seed"]),r["arm"],int(r["block"])))
    i, = np.flatnonzero(z["ids"]==int(r["elder_id"]))
    assert (int(z["seed"][i]),int(z["child"][i]))==(int(r["seed"]),int(r["id"]))
    return {k:v[i] for k,v in z.items() if k!="begin"}


def read_child(r,tag):
    ident = int(r["id"])
    name = token(int(r["seed"]),r["arm"])
    root = folder(tag,int(r["block"]))
    out = {}
    for part,keys in (("window",("key","chance","raw_dir")),("raw",("trace","pos","eat","op"))):
        with np.load(root/part/name) as v:
            assert int(v["begin"])==int(r["begin"])
            for k in keys:
                out[k] = v[k][ident]
    return out


def story(r,title,note,steps):
    return dict(title=title,who=who(r),note=note,steps=steps,
                source={k:r[k] for k in ("seed","arm","id","block","elder_seed","elder_id")})


def changes(mass,action):
    if action>=4:
        return ""
    return (f"两边{DIR[int(action)]}的概率分别为 {100*mass[0]:.2f}% 和 {100*mass[1]:.2f}%。")


def three(raw):
    r = {k:int(v) if k in ("seed","elder_seed","elder_id","id","block","begin","j","probe") else v
         for k,v in raw.items()}
    v = read_window(r)
    a,c = field(v,"live"),field(v,"child")
    data = load_probe(r)
    j = r["j"]
    t = r["begin"]+j
    site = int(SITE[a["pos"][j]])
    assert site>=0
    panels = []
    for num,action in enumerate((data["initial"],data["alternative"])):
        start = a["pos"][j]
        end = G.D[start,action]
        panels.append(board(("长辈原路","另一个可行落点")[num],"长辈",start,end,action,
                            a["gaze"][j],a["p"][j,action],site))
    steps = [pair("长辈先走",t,"长辈已决定迈步。右图取同一扇窗内的另一条合法走法，只用来给孩子看。",panels)]
    panels = []
    for num,pos in enumerate((a["pos"][j+1],data["dest"])):
        code = int(data["child"+str(num)])
        start = c["pos"][j+1]
        panels.append(board(("看见原落点","看见另一落点")[num],"孩子",start,D[start,code],code,
                            KEY[pos],data["mass_child"][num*3]))
    detail = "只换眼前这一格，孩子选的方向变了。"+changes(data["mass_child"],data["child0"])
    steps.append(pair("孩子回应",t+1,detail,panels))
    panels = []
    for num,pos in enumerate((c["pos"][j+2],data["child_alt_pos"])):
        code = int(data["elder"+str(num)])
        start = a["pos"][j+2]
        movable = a["raw_dir"][j+2]>=0
        end = G.D[start,code] if movable else int(a["trace"][j+2,0])
        seen = int(KID_KEY[pos]) if a["sky"][j+2]<9 and code!=13 else 9
        panels.append(board(("看见孩子原来的反应","看见孩子另一种反应")[num],"长辈",start,end,code,
                            seen,data["mass_elder"][num*3] if movable else None,site))
    detail = ("让长辈沿原路走到这一步。固定她自己的经历和抽值，把孩子的两个落点分别给她看。"
              +changes(data["mass_elder"],data["elder0"]))
    if data["strict"]:
        label = "长辈改步"
        note = "两个落点都看得见，长辈随之改了方向。"
        if key(r)==(46503,"change",103):
            note += "这时孩子也走出了中央九格。切到「整段相处」，可以接着看这一对后来怎样了。"
    elif data["elder_dist"]:
        label = "长辈仍走原路"
        note = "两个落点都看得见，选向的概率变了。这一次抽值仍落在同一方向。"
    elif data["returned"]:
        label = "走向没有改变"
        note = "两种反应都看得见，长辈的实际动作相同。"
    else:
        label = "没能看清两边"
        note = "第三刻无法同时比较两个可见的落点。"
    steps.append(pair(label,t+2,detail,panels))
    title = NAMES[r["group"]]+" · "+str(r["id"])+" 号 · "+label
    return story(r,title,note,steps)


def picked(rows):
    # Select illustrations after scoring. Favor examples with simultaneous views.
    for sign in (1,-1,0):
        if sign:
            matches = [r for r in rows if int(r["matched_meals"]) and int(r["early_minutes"])*sign>0]
        else:
            matches = [r for r in rows if int(r["matched_meals"]) and not int(r["early_minutes"])]
        if matches:
            def rank(r):
                direct = sum(r[k]=="positions" for k in ("elder_view","return_view"))
                return (-direct,-int(r["feedback_now"])-int(r["now"]),
                        -int(float(r["gain"])*sign>0),-int(r["original"]),int(r["delay_total"]),
                        int(r["begin"]),*key(r))
            yield min(matches,key=rank)
    missing = [r for r in rows if int(r["adjusted"]) and not int(r["feedback"])]
    if missing:
        yield min(missing,key=lambda r:(r["elder_view"]!="positions",-int(r["now"]),
                                        int(r["delay_elder"]),int(r["begin"]),*key(r)))


def panel(c,j,title,elder=False,meal=False):
    act = int(c["trace"][j,5])
    here = int(c["pos"][j])
    agent = "长辈" if elder else "孩子"
    site = int(SITE[here]) if elder else None
    if elder:
        assert site>=0
    chance = c["p" if elder else "chance"][j,act] if c["raw_dir"][j]>=0 else None
    desc = None
    if meal:
        e = float(c["trace"][j,6])
        dose = float(c["trace"][j,12])
        desc = f"这一步结束时体力 {e:.1f}，本刻消化得到 {dose:.0f}。"
    k = c["gaze" if elder else "key"][j]
    out = board(title,agent,here,c["trace"][j,0],act,k,chance,site,desc)
    if not elder and c["op"][j]>=0:
        out["action"] = "孩子 · "+("转轮","拉柄")[int(c["op"][j])]
    return out


def route(r,record):
    j0 = int(r["begin"])
    v = read_window(r)
    a,b,c = (field(v,k) for k in ("live","fixed","child"))
    blind,replay = (read_child(r,k) for k in ("blind","replay"))
    first = int(record["first_child"])
    elder = int(record["first_elder"])
    child = int(record["first_return"])
    assert j0<=first<elder<j0+OPEN
    j = first-j0
    steps = [pair("孩子先改步",first,"同一个孩子，分别见到和没有见到长辈。这是两条路线第一次分开。",
                  [panel(c,j,"双向相见"),panel(blind,j,"没有这次相见")])]
    j = elder-j0
    detail = "左边的长辈看见孩子当下的路线，右边的长辈看孩子没见到她时走的路。这是长辈第一次走向不同的格子。"
    if not int(r["now"]):
        detail += "只换这一刻的画面无法重现分歧，先前积累的走路记录也有影响。"
    steps.append(pair("长辈改步",elder,detail,[panel(a,j,"双向相见",True),panel(b,j,"固定输入",True)]))
    if child<0:
        after = "比较双向相见与固定回放，孩子在 24 天里的动作相同。"
        if key(r)==(46503,"change",103):
            assert c["pos"][j]==6 and c["pos"][j+1]==1 and c["key"][j+1]==replay["key"][j+1]==9
            steps.append(pair("孩子已走出窗前",elder+1,
                 "长辈改步的同时，孩子从第 2 行走到第 1 行。现在两条路线上的孩子都看不见长辈。",
                 [panel(c,j+1,"双向相见"),panel(replay,j+1,"固定回放")]))
            seen = int(record["first_reply"])
            t = seen-j0
            assert c["key"][t]!=replay["key"][t]
            steps.append(pair("再看见差别",seen,
                 "两边的孩子第一次看见长辈站在不同格。她们都留在了原地。",
                 [panel(c,t,"双向相见"),panel(replay,t,"固定回放")]))
            eq(c["trace"],replay["trace"])
            diff = int((c["key"]!=replay["key"]).sum())
            after = f"见面期有 {diff} 刻，孩子看见的画面不同。双向相见和固定回放下，她 24 天的动作和身体轨迹完全相同。"
        label = "没有传回孩子"
        assert float(r["gain"])==0
    else:
        assert elder<child<j0+OPEN
        j = child-j0
        detail = "现在让孩子看同一位长辈在两种情形下走的路。两边的孩子直到这一步才选了不同方向。"
        if not int(r["feedback_now"]):
            detail += "单换眼前的画面还不够。"
        steps.append(pair("传回孩子",child,detail,[panel(c,j,"双向相见"),panel(replay,j,"固定回放")]))
        ta,tb = int(r["live_next"]),int(r["replay_next"])
        assert child<min(ta,tb)
        low = min(ta,tb)
        early = int(r["early_minutes"])
        label = "下一餐"+(f"早 {early} 分钟" if early>0 else f"晚 {-early} 分钟" if early<0 else "同刻")
        for tick in sorted({ta,tb}):
            j = tick-j0
            detail = "两边在这一刻同时进食。" if ta==tb else (
                    "双向相见的孩子开始吃这一餐。" if tick==ta else "看固定回放的孩子开始吃这一餐。")
            detail += "食物的补给在两刻后到达。"
            caption = "下一餐" if ta==tb else "先吃的一边" if tick==low else "后吃的一边"
            steps.append(pair(caption,tick,detail,
                              [panel(c,j,"双向相见",meal=True),panel(replay,j,"固定回放",meal=True)]))
        def change(x):
            return "较少" if x>0 else "较多" if x<0 else "相同"
        first_cost = float(r["replay_first_cost"])-float(r["live_first_cost"])
        after = (f"从第一次传回孩子算起，接下来 24 小时内，双向相见时的不适{change(first_cost)}。"
                 f'比较整段 24 天，双向相见时的不适{change(float(r["gain"]))}。')
    out = story(r,NAMES[r["group"]]+" · "+r["id"]+" 号 · "+label,after,steps)
    if child>=0:
        k = child-j0
        profile = []
        for tag,body,where in (("live",c,"双向相见"),("replay",replay,"固定回放")):
            ticks = body["trace"][k-1:k+DAY,6].astype(float)
            assert len(ticks)==DAY+1 and ticks[0]==float(r[tag+"_before"])
            low = int(r[tag+"_first_low"])
            assert low==10*int((ticks[1:]<34).sum())
            t = int(r[tag+"_next"])
            dose = float(r[tag+"_dose"])
            assert body["trace"][t-j0+2,12]==dose
            profile.append(dict(name=where,energy=ticks.tolist(),meal=t-child+1,low=low,
                                cost=float(r[tag+"_first_cost"]),
                                caption=f"{stamp(t)} 进食，{stamp(t+2)} 得到 {dose:.0f} 单位补给。"))
        out["profile"] = profile
    return out


def run():
    check_snapshot(SCORED)
    paths = read(OUT/"path_details.csv")
    people = {key(r):r for r in read(OUT/"people.csv")}
    counts = {r["group"]:r for r in read(OUT/"paths.csv")}
    rules = {r["group"]:r for r in read(OUT/"gates.csv")}
    rates = read(OUT/"rates.csv")
    effects = read(OUT/"effects.csv")
    rows = []
    for g in ("initial","replication"):
        raw = counts[g]
        v = {r["metric"]:int(r["count"]) for r in rates if r["group"]==g and r["subset"]=="all"}
        c, = [r for r in effects if r["group"]==g and r["metric"]=="all_cost" and
              r["subset"]=="all" and r["comparison"]=="replay"]
        rows.append(dict(group=NAMES[g],n=int(c["n"]),opportunity=int(raw["eligible"]),
                         strict=int(raw["strict"]),strictPeople=v["strict"],adjusted=v["adjusted"],
                         feedback=v["feedback"],low=float(c["lo"]),high=float(c["hi"]),gain=float(c["diff"])))
    names = [("长辈在窗内迈步，双方可见","eligible"),("孩子次刻仍看得见","received"),
             ("孩子决定走且可换方向","child_options"),("孩子的方向概率改变","child_dist"),
             ("孩子实际会改步","changed"),("两种落点长辈都看得见","returned"),
             ("长辈也决定走普通一步","elder_walk"),("长辈的方向概率改变","elder_dist"),
             ("长辈也会改步，形成严格回传","strict")]
    funnel = [[label]+[int(counts[g][k]) for g in ("initial","replication")] for label,k in names]
    trio = OUT/"retrace.csv"
    cases = [three(x) for x in read(trio)] if trio.exists() else []
    cases.sort(key=lambda r:(r["source"]["id"]!=103,"长辈改步" not in r["title"]))
    visits = [route(r,people[key(r)]) for r in picked(paths)]
    visits.sort(key=lambda r:int(r["source"]["id"])!=103)
    groups = [dict(title="连续三刻",intro="每次只换当下看到的落点，查看接收者会怎样选择。右侧是同一起点的比较。",cases=cases),
              dict(title="整段相处",intro="这里按事情发生的顺序，跳到各自首次改步和下一餐的时刻。不同片段展示不同后果。",
                   cases=visits)]
    g = rules["pooled"]
    lead = ("长辈会随孩子的反应改变走向。" if int(g["response"]) else
            "整段相处中可以看见长辈改步，连续三刻的严格回传没有达到两批的预定要求。")
    lead += ("这种改变也让孩子的身体更舒服。" if int(g["helped"]) else "双向互动没有显示出稳定的额外生理帮助。")
    note = "每条成长经历只计一次。同一个人的三种童年和同一邻里一起重抽。片段按结果选取，统计包含全部 1,152 条经历。一天从 08:00 开始。"
    out = dict(lead=lead,rows=rows,note=note,funnel=funnel,groups=groups)
    (OUT/"examples.json").write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
    print([len(g["cases"]) for g in groups])


if __name__=="__main__":
    run()
