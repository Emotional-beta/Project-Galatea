"""当代小镇居民的成年外观试样。运行本文件可重写同目录的 residents.json。"""
import hashlib
import json
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean


# 分区内按列配对，数值均为美术控制量。身高映射到 146～196 cm。
ZONES = (
    ("身高", "肩宽", "腿长比", "胯宽", "足长"),
    ("脸宽", "脸长"),
    ("额弧", "眶深", "鼻根深", "眼尾上扬", "眼裂长宽比"),
    ("颧高", "鼻翼宽", "鼻尖前突"),
    ("唇厚", "下颌宽", "颏宽", "颌角圆度"),
    ("肤色深度", "肤色暖度"),
    ("发色深度", "卷曲", "发量"),
    ("虹膜深度",),
)
KEYS = sum(ZONES, ())
TARGET = {
    "adam": (.60,.68,.48,.44,.65, .64,.52, .42,.66,.62,.46,.44, .47,.75,.55,
             .61,.71,.66,.56, .65,.56, .92,.82,.85, .83),
    "eve":  (.40,.43,.55,.59,.42, .47,.54, .63,.45,.44,.61,.72, .77,.49,.48,
             .56,.40,.29,.67, .48,.74, .88,.47,.71, .76),
}
STYLE = {"adam": "短密卷发", "eve": "低髻"}
JACKETS = {"adam": "深蓝绿色短款拉链翻领夹克", "eve": "陶橙短款立领拉链夹克"}
PANTS = {"adam": "浅卡其直筒九分裤", "eve": "深靛蓝阔腿牛仔裤"}


def draw(n, *key):
    data = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest(), "big") % n


def source(uid):
    """两份滑杆以指定目标为中心。独立来源也走同一接口。"""
    left, right = {}, {}
    for i, k in enumerate(KEYS):
        center = TARGET[uid][i] if uid in TARGET else (20 + draw(61, uid, "中心", k)) / 100
        delta = (5 + draw(11, uid, "差值", k)) / 100
        delta = min(delta, center - .03, .97 - center) * (-1 if draw(2, uid, "方向", k) else 1)
        left[k], right[k] = round(center - delta, 2), round(center + delta, 2)
    return left, right


def sample(uid, pair, side):
    result = {}
    for zone in ZONES:
        key = (uid, "分区", side, zone[0])
        index = draw(2, *key)
        cut = len(zone)
        if len(zone) > 1 and draw(10, *key, "重组") == 0:
            cut = 1 + draw(len(zone) - 1, *key, "位置")
        for i, k in enumerate(zone):
            x = pair[index ^ (i >= cut)][k]
            if draw(20, *key, k, "变化") == 0:
                x += .02 if draw(2, *key, k, "方向") else -.02
            result[k] = round(max(0, min(1, x)), 2)
    return result


def inherit(uid, first, second):
    """输入两组双份字典，每份按 KEYS 提供归一化参数。"""
    return sample(uid, first, 0), sample(uid, second, 1)


def sibling(uid):
    return inherit(uid, *FOUNDERS)


FOUNDERS = source("adam"), source("eve")


def body(pair):
    a, b = pair
    return {k: round((a[k] + b[k]) / 2, 3) for k in KEYS}


def hairstyle(uid, revision=0):
    if revision == 0 and uid in STYLE:
        return STYLE[uid]
    cuts = ("侧分短发", "低马尾", "低髻", "齐耳发", "侧分层次短发", "短鲍勃", "高髻", "圆寸")
    return cuts[draw(len(cuts), uid, "发式", revision)]


# 颜色与剪裁分开，跟片等小面积细节不算主色。每行生成一件库存。
ALL = "暖凉雨冷"
# 图版的出场顺序与展示年龄，独立于外貌和衣橱的抽取。
LINEUP = (("new-0", 32), ("new-3", 70), ("new-4", 45),
          ("new-7", 26), ("new-11", 23), ("new-18", 68))
CUTS = {
    "内搭": ("圆领T", "翻领针织衫", "宽松条纹T", "亨利领上衣"),
    "外套": ("落肩牛仔夹克", "翻领工装夹克", "罗纹棒球夹克", "V领开衫",
           "立领短夹克", "宽松衬衫外套", "短款西装", "连帽拉链卫衣"),
    "下装": ("直筒九分裤", "阔腿牛仔裤", "锥形工装裤", "百褶长裙", "A字中长裙"),
    "鞋": ("低帮运动鞋", "帆布鞋", "系带皮鞋", "厚底板鞋"),
    "配饰": ("棒球帽", "斜挎包", "渔夫帽"),
}
COLORS = ("深蓝绿", "陶橙", "雾蓝", "橄榄绿", "芥末黄", "酒红", "灰紫", "深靛蓝")
BASE = ("米白", "炭灰", "浅卡其", "深靛蓝")
AXES = {"内搭": "肩宽", "外套": "肩宽", "下装": "胯宽", "鞋": "足长", "配饰": None}


def wardrobe(uid):
    """固定编号与版型。首两人的默认款式由画稿指定。"""
    def pick(options, tag):
        return options[draw(len(options), uid, "库存", tag)]

    accent = pick(COLORS, "主色")
    base = pick(BASE, "底色")
    items = []

    def add(slot, weather, color, cut, priority=0):
        axis = AXES[slot]
        fit = [axis, .15, .85] if axis else None
        items.append({"编号": f"{uid}-{len(items)}", "持有者": uid, "部位": slot,
                      "款式": color + cut, "主色": color, "剪裁": cut, "适用": weather,
                      "版型": fit, "状态": "完好", "顺序": priority})

    if uid in TARGET:
        adam = uid == "adam"
        accent = "深蓝绿色" if adam else "陶橙"
        base = "浅卡其" if adam else "深靛蓝"
        add("内搭", ALL, "白", "T")
        add("外套", "凉", accent, JACKETS[uid].removeprefix(accent))
        add("外套", "冷", "深靛蓝" if adam else "陶橙",
            "横绗缝短棉服" if adam else "菱格绗缝中长棉服")
        add("下装", ALL, base, PANTS[uid].removeprefix(base))
        add("鞋", "暖凉", "米白", "低帮运动鞋（深绿跟片）" if adam else "低帮运动鞋（陶橙跟片）")
        add("外套", "雨", "深蓝绿" if adam else "芥末黄",
            "连帽防泼水短风衣" if adam else "连帽防泼水中长风衣")
        add("配饰", "冷", "砂色" if adam else "米白", "围巾")
    else:
        inside = pick(("白", "炭灰", "米白", "砂色", "雾蓝", accent), "内搭色")
        shoes = pick(("米白", "炭灰", "砂色", "深灰"), "鞋色")
        for slot, weather, color in (("内搭", ALL, inside), ("外套", "凉", accent),
                                     ("下装", ALL, base), ("鞋", "暖凉", shoes)):
            add(slot, weather, color, pick(CUTS[slot], slot))
        add("外套", "雨", pick(COLORS, "雨衣色"), pick(("连帽防泼水短风衣", "连帽防泼水中长风衣",
                                               "带帽套头雨披", "高领防雨骑行夹克"), "雨"))
        add("外套", "冷", pick(COLORS, "冬衣色"), pick(("横绗缝短棉服", "菱格绗缝中长棉服",
                                               "翻领毛呢大衣", "连帽长款棉服"), "冷"))
        add("配饰", "冷", base, "围巾")
        if draw(2, uid, "配饰"):
            add("配饰", "暖凉", accent, pick(CUTS["配饰"], "配饰"))
    add("鞋", "雨", "深灰", "防水短靴")
    add("鞋", "冷", "深灰", "保暖短靴")
    for slot, weather, color in (("内搭", ALL, base), ("外套", "凉", pick(COLORS, "换色")),
                                 ("下装", ALL, "炭灰"), ("鞋", "暖凉", "炭灰")):
        others = [cut for cut in CUTS[slot] if all(i["剪裁"] != cut for i in items)]
        add(slot, weather, color, pick(others, "替换" + slot), 1)
    return items


def dress(uid, shape, stock, weather, revision=0):
    """先穿齐，再偏好少量主色。颜色相冲时仍保留合身且必要的衣物。"""
    if weather not in tuple(ALL):
        raise ValueError(weather)
    slots = ["外套", "下装", "鞋", "内搭"] if weather != "暖" else ["下装", "鞋", "内搭"]
    options, missing = {}, {}
    for slot in slots + ["配饰"]:
        pool = [x for x in stock if x["持有者"] == uid and x["部位"] == slot]
        reason = "无库存"
        for reason_if_empty, check in (
            ("天气不符", lambda x: weather in x["适用"]),
            ("待修补", lambda x: x["状态"] in ("完好", "已修补")),
            ("版型不合", lambda x: not x["版型"] or
             x["版型"][1] <= shape[x["版型"][0]] <= x["版型"][2]),
        ):
            if not pool:
                break
            pool = list(filter(check, pool))
            reason = reason_if_empty
        if pool:
            pool.sort(key=lambda x: (x["顺序"], draw(2**64, uid, "换装", weather, slot, x["编号"]), x["编号"]))
            start = revision % len(pool)
            pool = pool[start:] + pool[:start]
        elif slot in slots:
            missing[slot] = reason
        options[slot] = pool + [None] if slot == "配饰" else (pool or [None])

    # 不因撞色漏掉必要的衣物。白、灰等基础色不占彩色主色名额。
    def extra_colors(combo):
        colors = {x["主色"].removesuffix("色") for x in combo if x}
        colors -= {"米白", "白", "炭灰", "深灰", "砂", "浅卡其"}
        return max(0, len(colors) - 2)

    best = min(product(*options.values()), key=extra_colors)
    outfit = {k: x["编号"] if x else None for k, x in zip(options, best)}
    return {**outfit, "缺件": missing}


def clothing_stats(weather, n=256):
    coats, upper, looks = Counter(), Counter(), Counter()
    gaps = 0
    for i in range(n):
        uid = f"new-{i}"
        stock = wardrobe(uid)
        chosen = dress(uid, body(source(uid)), stock, weather)
        gaps += len(chosen["缺件"])
        if chosen["缺件"]:
            continue
        by_id = {x["编号"]: x for x in stock}
        look = tuple((by_id[chosen[k]]["剪裁"], by_id[chosen[k]]["主色"])
                     for k in ("外套", "下装", "鞋", "内搭") if k in chosen)
        coats[look[0]] += 1
        upper[look[0], hairstyle(uid)] += 1
        looks[look] += 1

    def count(repeats):
        return {"组合": len(repeats), "重复组": sum(v > 1 for v in repeats.values()),
                "重复人数含首人": sum(v for v in repeats.values() if v > 1),
                "相同对数": sum(v*(v-1)//2 for v in repeats.values())}

    return {"人数": n, "缺件数": gaps, "最外层上衣": count(coats),
            "上衣加发式": count(upper), "整套主衣": count(looks)}


def transfer_demo():
    jacket = wardrobe("adam")[1]
    events = []
    for uid, state in (("adam", "破损"), ("adam", "已修补"), ("eve", "已修补")):
        jacket.update(持有者=uid, 状态=state)
        result = dress(uid, body(source(uid)), [jacket], "凉")
        events.append({"编号": jacket["编号"], "持有者": uid, "状态": state,
                       "试穿外套": result["外套"] or result["缺件"]["外套"]})
    return events


def stats(make, prefix, n=256):
    rows = [body(make(f"{prefix}-{i}")) for i in range(n)]
    gaps = [mean(abs(a[k] - b[k]) for k in KEYS) for a, b in zip(rows[::2], rows[1::2])]
    return {"人数": n, "不重复组合": len({tuple(x.values()) for x in rows}),
            "成对平均绝对差": round(mean(gaps), 5),
            "身高范围_cm": [round(146 + 50 * f(x["身高"] for x in rows), 2) for f in (min, max)],
            "各列不同值数": {k: len({x[k] for x in rows}) for k in KEYS},
            "端点数": sum(x[k] in (0, 1) for x in rows for k in KEYS)}


def report():
    people, stock = [], []
    for uid, age, pair in [("adam", 29, FOUNDERS[0]), ("eve", 28, FOUNDERS[1]),
                           *[(f"sib-{i}", None, sibling(f"sib-{i}")) for i in range(2)],
                           ("new-1", None, source("new-1")),
                           *[(uid, age, source(uid)) for uid, age in LINEUP]]:
        shape = body(pair)
        stock.extend(wardrobe(uid))
        people.append({"编号": uid, "年龄": age, "双份": [list(x.values()) for x in pair],
                       "成年外观": shape, "身高_cm": round(146 + 50 * shape["身高"], 2),
                       "发式": hairstyle(uid), "穿搭": {w: dress(uid, shape, stock, w) for w in ALL},
                       "凉天换装": dress(uid, shape, stock, "凉", 1)})
    return {"版本": "riverbend-1", "列序": KEYS, "街坊图顺序": [u for u, _ in LINEUP],
            "试样": people, "库存": stock,
            "单件试穿": transfer_demo(), "穿搭统计": {w: clothing_stats(w) for w in ALL},
            "同胞": stats(sibling, "sib"), "独立来源": stats(source, "new")}


def gallery(data):
    """选型页离线读取一份精简目录，保存编号以供与完整库存对照。"""
    stock = {item["编号"]: item["款式"] for item in data["库存"]}
    cards = {}
    for p in data["试样"]:
        outfits = {**p["穿搭"], "换": p["凉天换装"]}
        cards[p["编号"]] = {
            "age": p["年龄"], "hair": p["发式"], "height": p["身高_cm"],
            "shape": p["成年外观"],
            "outfits": {w: {k: stock.get(look.get(k)) for k in ("外套", "内搭", "下装", "鞋", "配饰")}
                        for w, look in outfits.items()}}
    preview = {"cards": cards, "lineup": data["街坊图顺序"], "counts": data["穿搭统计"]}
    return "const riverbend = " + json.dumps(preview, ensure_ascii=False, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    data = report()
    output = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    Path(__file__).with_name("residents.json").write_text(output, encoding="utf-8", newline="\n")
    Path(__file__).with_name("图鉴.js").write_text(gallery(data), encoding="utf-8", newline="\n")


