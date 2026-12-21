"""复算规则的关键约束。"""
import json
import unittest
from pathlib import Path

import residents as r


class ResidentTests(unittest.TestCase):
    def test_founders(self):
        for uid, height in (("adam", 176), ("eve", 166)):
            shape = r.body(r.source(uid))
            self.assertEqual(tuple(shape.values()), r.TARGET[uid])
            self.assertEqual(146 + 50 * shape["身高"], height)
            self.assertEqual(r.wardrobe(uid)[1]["款式"], r.JACKETS[uid])

    def test_blocks_and_variation(self):
        changed = mixed = intact = False
        for i in range(256):
            for copy, pair in zip(r.sibling(f"sib-{i}"), r.FOUNDERS):
                for zone in r.ZONES:
                    sides = []
                    for k in zone:
                        self.assertTrue(0 <= copy[k] <= 1)
                        delta = [abs(p[k] - copy[k]) for p in pair]
                        self.assertIn(round(min(delta), 3), (0, .02))
                        changed |= min(delta) > 0
                        sides.append(delta.index(min(delta)))
                    switches = sum(a != b for a, b in zip(sides, sides[1:]))
                    self.assertLessEqual(switches, 1)
                    if len(zone) > 1:
                        mixed |= switches == 1
                        intact |= switches == 0
        self.assertTrue(changed and mixed and intact)

    def test_arbitrary_pairs(self):
        a, b = r.sibling("sib-1"), r.source("new-1")
        pair = r.inherit("next", a, b)
        self.assertEqual(pair, (r.sample("next", a, 0), r.sample("next", b, 1)))
        self.assertEqual(r.inherit("sib-1", *r.FOUNDERS), a)

    def test_outfits(self):
        for uid in ("adam", "eve", "new-0", "new-1"):
            shape, stock = r.body(r.source(uid)), r.wardrobe(uid)
            items = {x["编号"]: x for x in stock}
            for w in r.ALL:
                outfit = r.dress(uid, shape, stock, w)
                self.assertFalse(outfit["缺件"])
                if w == "雨":
                    self.assertIn("雨", items[outfit["外套"]]["适用"])
                    if uid in r.TARGET:
                        self.assertIn("防泼水", items[outfit["外套"]]["款式"])
                if w == "冷":
                    self.assertIn("冷", items[outfit["外套"]]["适用"])
                    if uid in r.TARGET:
                        self.assertIn("棉服", items[outfit["外套"]]["款式"])
                    self.assertIn("围巾", items[outfit["配饰"]]["款式"])
                if uid in r.TARGET and w == "凉":
                    self.assertEqual([items[outfit[k]]["款式"] for k in ("内搭", "外套", "下装")],
                                     ["白T", r.JACKETS[uid], r.PANTS[uid]])
                    self.assertIn("米白低帮运动鞋", items[outfit["鞋"]]["款式"])
            self.assertEqual(len(items), len(stock))

    def test_shortage_and_colors(self):
        shape = r.body(r.FOUNDERS[0])
        stock = r.wardrobe("adam")[:5]
        self.assertEqual(r.dress("adam", shape, stock, "雨")["缺件"]["外套"], "天气不符")
        self.assertEqual(len(r.dress("adam", shape, [], "凉")["缺件"]), 4)
        stock[0]["主色"], stock[3]["主色"] = "橘红", "松绿"
        result = r.dress("adam", shape, stock, "凉")
        self.assertEqual(result["缺件"], {})
        self.assertEqual(result["内搭"], "adam-0")
        # 有合身的中性色内搭时，优先配成两种主色。
        alternate = dict(stock[0], 编号="白T", 主色="白", 顺序=1)
        self.assertEqual(r.dress("adam", shape, stock + [alternate], "凉")["内搭"], "白T")
        self.assertEqual(len(stock), 5)

    def test_seasons_and_transfer(self):
        a, e = map(r.body, r.FOUNDERS)
        stock = r.wardrobe("adam")[:5]
        jacket = stock[1]
        self.assertNotIn("外套", r.dress("adam", a, stock, "暖"))
        self.assertEqual(r.dress("adam", a, stock, "冷")["外套"], "adam-2")
        jacket["状态"] = "破损"
        self.assertIsNone(r.dress("adam", a, stock, "凉")["外套"])
        jacket.update(持有者="eve", 状态="已修补")
        self.assertIsNone(r.dress("adam", a, stock, "凉")["外套"])
        self.assertEqual(r.dress("eve", e, stock, "凉")["外套"], "adam-1")
        jacket["版型"] = ["肩宽", .50, .70]
        self.assertIsNone(r.dress("eve", e, stock, "凉")["外套"])
        self.assertEqual((a, e), tuple(map(r.body, r.FOUNDERS)))

    def test_independent_streams(self):
        uid = "sib-0"
        shape, stock = r.body(r.sibling(uid)), r.wardrobe(uid)

        choices = set()
        for i in range(16):
            r.hairstyle(uid, i)
            outfit = r.dress(uid, shape, stock, "凉", i)
            self.assertEqual(outfit, r.dress(uid, shape, stock[::-1], "凉", i))
            choices.add(outfit["外套"])
        self.assertEqual(len(choices), 2)
        self.assertEqual(stock, r.wardrobe(uid))
        self.assertEqual(shape, r.body(r.sibling(uid)))

    def test_report(self):
        result = r.report()
        self.assertLess(result["同胞"]["成对平均绝对差"], result["独立来源"]["成对平均绝对差"])
        for sample in result["穿搭统计"].values():
            self.assertEqual(sample["缺件数"], 0)
            for field in ("整套主衣", "上衣加发式"):
                self.assertLessEqual(sample[field]["相同对数"], sample["最外层上衣"]["相同对数"])
                self.assertGreaterEqual(sample[field]["组合"], sample["最外层上衣"]["组合"])
        expected = Path(__file__).with_name("residents.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(expected), json.loads(json.dumps(result)))
        page = Path(__file__).with_name("图鉴.js").read_text(encoding="utf-8")
        self.assertEqual(page, r.gallery(result))

