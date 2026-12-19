"""Simulated shop environment for repeatable experiments.

Real shops change every day and block frequent visits, so the learning
experiments run on six simulated shops. They serve real-looking HTML
(JSON-LD, price tags, 89<sup>00</sup> € markup), so the agent's real sensors,
matching and utility code are used unchanged. Only the browser is replaced.

Stochastic parts (new random draw every episode, controlled by the seed):
  * a shop's page fails to load with probability p_fail
  * each product is listed in a shop with probability = shop coverage
  * prices vary +-8 % around the shop's price level
"""
from __future__ import annotations

import random
from urllib.parse import parse_qs, urlparse

from price_agent.models import Store

# ---------------- catalogue: products per category ----------------
CATALOGUE = {
    "монитор": [
        ("Монитор LG UltraGear 27G411A-B 27\" 144Hz IPS", 95), ("Монитор AOC 27G2SPAE 27\" 144Hz IPS", 105),
        ("Монитор Acer KG272P6 27\" 144Hz VA", 89), ("Монитор Samsung Odyssey LS27CG510 27\" 165Hz", 175),
        ("Монитор ASUS VG279Q3A 27\" 180Hz IPS", 150), ("Монитор Philips 27M1N3200ZA 27\" 165Hz", 130),
        ("Монитор Lenovo G27e-20 27\" 120Hz", 115), ("Монитор Dell S2721HGF 27\" 144Hz Curved", 160),
        ("Монитор LG 24GS60F-B 24\" 180Hz", 99), ("Монитор MSI G2412 24\" 170Hz", 110),
        ("Монитор Gigabyte G27F2 27\" 165Hz IPS", 145), ("Монитор BenQ GW2790 27\" 100Hz", 120),
    ],
    "мишка": [
        ("Мишка Logitech M185 безжична", 12), ("Мишка Logitech M720 Triathlon безжична", 39),
        ("Мишка Razer DeathAdder V3 безжична", 89), ("Мишка Trust Yvi безжична", 11),
        ("Мишка HP 220 безжична", 14), ("Мишка Genius NX-7000 безжична", 9),
        ("Мишка Logitech G502 Hero кабелна", 45), ("Мишка Microsoft Bluetooth Mouse безжична", 22),
        ("Мишка Dell MS3320W безжична", 25), ("Мишка A4Tech FG10 безжична", 10),
    ],
    "слушалки": [
        ("Слушалки JBL Tune 520BT bluetooth", 45), ("Слушалки Sony WH-CH520 bluetooth", 49),
        ("Слушалки Sony WH-1000XM5 bluetooth", 330), ("Слушалки Xiaomi Redmi Buds 6 bluetooth", 29),
        ("Слушалки Samsung Galaxy Buds FE bluetooth", 69), ("Слушалки Philips TAH4209 bluetooth", 39),
        ("Слушалки Anker Soundcore Q20i bluetooth", 52), ("Слушалки Logitech H390 USB кабелни", 35),
        ("Слушалки Edifier W600BT bluetooth", 33), ("Слушалки Marshall Major IV bluetooth", 119),
    ],
}
NOISE = ["Кабел HDMI 2.1 2 м", "Стойка за монитор VESA", "Подложка за мишка XL", "Калъф за слушалки",
         "Почистващ комплект за екран", "USB хъб 4 порта", "Батерии AA 4 бр.", "Удължител 3 гнезда"]

# ---------------- shops: coverage per category, price level, failure rate, markup style ----------------
SHOPS = {
    #  name          domain            prio coverage{cat}                                   price  p_fail markup
    "МегаМаркет":  ("megamarket.sim",  1, {"монитор": .25, "мишка": .30, "слушалки": .30}, 1.00, .30, "jsonld"),
    "ОфисПлюс":    ("ofisplus.sim",    2, {"монитор": .15, "мишка": .70, "слушалки": .20}, 1.03, .05, "meta"),
    "ТехМакс":     ("techmax.sim",     3, {"монитор": .85, "мишка": .20, "слушалки": .25}, 0.97, .05, "css"),
    "Периферия":   ("periferia.sim",   4, {"монитор": .20, "мишка": .85, "слушалки": .60}, 0.95, .05, "jsonld"),
    "ЗвукБГ":      ("zvukbg.sim",      5, {"монитор": .00, "мишка": .10, "слушалки": .90}, 0.96, .10, "css"),
    "ДиджиталЕкс": ("digitalx.sim",    6, {"монитор": .60, "мишка": .40, "слушалки": .40}, 1.02, .50, "jsonld"),
}

QUERIES = ["монитор 27 144hz до 200 евро", "мишка безжична до 40 евро", "слушалки bluetooth до 80 евро"]


class SimShops:
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.listing: dict = {}
        self.failed: set = set()
        self.pages_opened = 0

    def stores(self) -> list[Store]:
        return [Store(name=n, domain=d, priority=p, search_url=f"http://{d}/search?q={{query}}")
                for n, (d, p, *_rest) in SHOPS.items()]

    def new_episode(self, category: str) -> None:
        """Draw the random state of the world for one request."""
        self.listing, self.failed, self.pages_opened = {}, set(), 0
        for name, (domain, _p, cov, level, p_fail, markup) in SHOPS.items():
            if self.rng.random() < p_fail:
                self.failed.add(domain)
            items = []
            for i, (title, base) in enumerate(CATALOGUE[category]):
                if self.rng.random() < cov.get(category, 0):
                    price = round(base * level * self.rng.uniform(0.92, 1.08), 2)
                    items.append((f"p{i}", title, price, self.rng.random() < 0.9))
            noise = [(f"n{j}", t, round(self.rng.uniform(5, 40), 2), True)
                     for j, t in enumerate(self.rng.sample(NOISE, 3))]
            self.listing[domain] = {"items": items, "noise": noise, "markup": markup}

    def best_possible(self, goal, match_fn, min_match: float) -> float | None:
        """Cheapest offer in ALL shops that load and fit the goal (for the success metric)."""
        prices = [p for d, shop in self.listing.items() if d not in self.failed
                  for _id, t, p, _s in shop["items"]
                  if (goal.max_price is None or p <= goal.max_price) and match_fn(goal, t) >= min_match]
        return min(prices) if prices else None

    # ----- the browser interface the agent uses -----
    def open(self, url: str) -> str | None:
        self.pages_opened += 1
        u = urlparse(url)
        if u.netloc in self.failed or u.netloc not in self.listing:
            return None
        shop = self.listing[u.netloc]
        if u.path == "/search":
            links = shop["items"] + shop["noise"]
            self.rng.shuffle(links)
            return "<html><body>" + "".join(
                f'<div class="card"><a href="/p/{pid}">{t}</a></div>' for pid, t, _p, _s in links) + "</body></html>"
        pid = u.path.rsplit("/", 1)[-1]
        for item_id, title, price, stock in shop["items"] + shop["noise"]:
            if item_id == pid:
                return product_page(title, price, stock, shop["markup"])
        return None

    def close(self) -> None:
        pass


def product_page(title: str, price: float, stock: bool, markup: str) -> str:
    banner = '<div class="promo">Вземи 5 € отстъпка с приложението</div>'
    if markup == "jsonld":
        avail = "InStock" if stock else "OutOfStock"
        return (f'<html><head><script type="application/ld+json">{{"@type":"Product","name":"{title.replace(chr(34), "")}",'
                f'"offers":{{"price":"{price}","priceCurrency":"EUR","availability":"https://schema.org/{avail}"}}}}'
                f"</script></head><body>{banner}<h1>{title}</h1></body></html>")
    if markup == "meta":
        return (f'<html><body>{banner}<h1>{title}</h1><span itemprop="price" content="{price}">{price} €</span>'
                f'<meta itemprop="priceCurrency" content="EUR"></body></html>')
    whole, cents = f"{price:.2f}".split(".")
    old = f"{price * 1.25:.2f}".split(".")
    return (f'<html><body>{banner}<h1>{title}</h1><p class="product-old-price">{old[0]}<sup>{old[1]}</sup> €</p>'
            f'<p class="product-new-price">{whole}<sup>{cents}</sup> <span>€</span></p>'
            f'<div class="price-installment">от {round(price / 12, 2)} € на месец</div></body></html>')
