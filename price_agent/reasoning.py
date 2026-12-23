"""Decision making: goal formulation, planning, matching (beliefs) and utility."""
from __future__ import annotations

import re
import time

from rapidfuzz import fuzz

from .llm import LocalLLM
from .models import Goal, Offer, ProductGroup, Store

BGN_PER_EUR = 1.95583           # fixed conversion rate (Bulgaria uses the euro since 2026)
STOPWORDS = {"до", "под", "над", "евтин", "евтина", "евтино", "най", "добър", "добра", "искам",
             "търся", "за", "с", "и", "в", "на", "лв", "лева", "евро", "eur", "€", "от", "между",
             "не", "повече", "по-малко", "поне", "максимум", "минимум", "най-много"}


# ---------- 1. Goal formulation ----------

NUM = r"(\d+(?:[.,]\d+)?)"
MAX_RE = re.compile(r"(?:не\s+повече\s+от|най-много|максимум|до|под|max|<)\s*" + NUM)
MIN_RE = re.compile(r"(?:не\s+по-малко\s+от|поне|минимум|над|от|min|>)\s*" + NUM)
CURRENCY = r"\s*(?:лв\.?|лева|bgn|евро|eur|€)?"


def parse_query_rules(query: str) -> Goal:
    """Rule-based parser (used by the baseline agent and when no LLM is running)."""
    q = query.lower()
    max_price = min_price = None
    rest = q
    if m := MAX_RE.search(q):
        max_price = float(m.group(1).replace(",", "."))
        rest = q[:m.start()] + " " + q[m.end():]
    if m := MIN_RE.search(rest):
        min_price = float(m.group(1).replace(",", "."))
    if re.search(r"(?<!\w)(лв|лева|bgn)(?!\w)", q):
        max_price = max_price / BGN_PER_EUR if max_price else max_price
        min_price = min_price / BGN_PER_EUR if min_price else min_price
    cleaned = re.sub(MIN_RE.pattern + CURRENCY, " ", re.sub(MAX_RE.pattern + CURRENCY, " ", q))
    words = [w for w in re.findall(r"[\w\-\"]+", cleaned) if w not in STOPWORDS]
    return Goal(raw_query=query, search_text=" ".join(words), keywords=words,
                max_price=max_price, min_price=min_price)


def parse_query(query: str, llm: LocalLLM) -> Goal:
    """LLM-based goal formulation, with rule-based fallback."""
    data = llm.ask_json(
        "Turn a Bulgarian shopping request into JSON: "
        '{"search_text": str (short text to type in a shop search box, Bulgarian), '
        '"keywords": [str] (important words/specs a matching product title must contain), '
        '"max_price_eur": number|null, "min_price_eur": number|null}. '
        f"If the price is in лв/BGN divide by {BGN_PER_EUR}.",
        query)
    if not isinstance(data, dict) or not data.get("search_text"):
        return parse_query_rules(query)
    return Goal(raw_query=query, search_text=data["search_text"],
                keywords=[str(k).lower() for k in data.get("keywords", [])] or data["search_text"].lower().split(),
                max_price=data.get("max_price_eur"), min_price=data.get("min_price_eur"))


# ---------- 2. Planning ----------

class Planner:
    """Decides the order of shops and when the goal is reached well enough to stop."""

    def __init__(self, stores: list[Store], enough_offers: int = 8, time_budget_s: float = 180,
                 min_shops: int = 1):
        self.stores, self.enough, self.budget, self.min_shops = stores, enough_offers, time_budget_s, min_shops
        self.t0 = time.time()

    def plan(self, goal: Goal) -> list[Store]:
        self.t0 = time.time()
        return sorted(self.stores, key=lambda s: s.priority)

    def should_stop(self, good_offers: list[Offer], shops_visited: int = 1) -> tuple[bool, str]:
        if len(good_offers) >= self.enough and shops_visited >= self.min_shops:
            return True, f"enough good offers ({len(good_offers)})"
        if time.time() - self.t0 > self.budget:
            return True, "time budget exceeded"
        return False, ""


# ---------- 3. Matching: belief that two offers are the same product ----------

MODEL_RE = re.compile(r"\b(?=[a-z0-9\-]*\d)(?=[a-z0-9\-]*[a-z])[a-z0-9\-]{5,}\b", re.I)


SPEC_RE = re.compile(r"^(\d+(hz|gb|tb|mb|mm|cm|w|mah|inch|ms|kg|fps|rpm|mp|nits?|cd|p|k)"
                     r"|hdr\d+|usb\w*|ddr\d\w*|wifi\d\w*|dp\d\w*|hdmi\d\w*|pcie\w*|rtx\d+|gtx\d+"
                     r"|rx\d+|bt\d\w*|ipx?\d+|ip\d+|fhd\d*|qhd\d*|uhd\d*|\d+x\d+)$", re.I)


def model_codes(title: str) -> set[str]:
    """Model codes like 27GP850-B or LS27CG510; specs like 144Hz or HDR10 are not codes."""
    codes = {m.replace("-", "").lower() for m in MODEL_RE.findall(title)}
    return {c for c in codes if len(c) >= 6 and not SPEC_RE.match(c)}


STORAGE_RE = re.compile(r"(?<![\w.,])(\d+)\s*(gb|tb)(?!\w)", re.I)
VARIANT_WORDS = {"max", "plus", "mini", "ultra", "lite", "pro", "fe", "air"}


def storage_sizes(text: str) -> set[int]:
    sizes = set()
    for n, unit in STORAGE_RE.findall(text):
        gb = int(n) * 1000 if unit.lower() == "tb" else int(n)
        sizes.add(gb // 1024 * 1000 if gb >= 1024 and gb % 1024 == 0 else gb)
    return sizes


def variant_words(title: str) -> set[str]:
    return VARIANT_WORDS & set(re.findall(r"[a-z]+", title.lower()))


def same_product_belief(a: Offer, b: Offer) -> float:
    """Probability-like score (0..1) that a and b are the same product."""
    ca, cb = model_codes(a.title), model_codes(b.title)
    if ca and cb:
        return 0.97 if ca & cb else 0.05
    sa, sb = storage_sizes(a.title), storage_sizes(b.title)
    if sa and sb and max(sa) != max(sb):
        return 0.05
    if variant_words(a.title) != variant_words(b.title):
        return 0.05
    return fuzz.token_set_ratio(a.title.lower(), b.title.lower()) / 100


def group_offers(offers: list[Offer], threshold: float = 0.85) -> list[ProductGroup]:
    groups: list[ProductGroup] = []
    for o in offers:
        best, best_p = None, 0.0
        for g in groups:
            p = min(same_product_belief(o, x) for x in g.offers)
            if p > best_p:
                best, best_p = g, p
        if best and best_p >= threshold:
            best.offers.append(o)
            best.confidence = min(best.confidence, best_p)
        else:
            groups.append(ProductGroup(name=o.title, offers=[o]))
    return groups


# ---------- 4. Utility ----------

def match_score(goal: Goal, title: str) -> float:
    if not goal.keywords:
        return 1.0
    t = title.lower()
    sizes = storage_sizes(t)
    wanted = [storage_sizes(k) for k in goal.keywords if STORAGE_RE.fullmatch(k.strip())]
    if sizes and any(not (w & sizes) for w in wanted):
        return 0.0

    def has(k: str) -> bool:
        k = k.lower()
        if STORAGE_RE.fullmatch(k.strip()):
            return bool(storage_sizes(k) & sizes)
        if k.isdigit():                        # "27" must be a whole number, not part of 1270
            return re.search(rf"(?<!\d){k}(?![\d])", t) is not None
        return k in t

    hits = sum(1 for k in goal.keywords if has(k))
    return 0.5 * hits / len(goal.keywords) + 0.5 * fuzz.token_set_ratio(" ".join(goal.keywords), t) / 100


DEFAULT_WEIGHTS = {"price": 0.45, "match": 0.40, "stock": 0.10, "trust": 0.05}
SOURCE_TRUST = {"jsonld": 1.0, "meta": 0.95, "css": 0.8, "llm": 0.7, "regex": 0.3, "unknown": 0.3}


def drop_price_outliers(offers: list[Offer], log=print) -> list[Offer]:
    """Belief check: a price far below the others is more likely a misread
    (voucher, monthly instalment) than a real bargain."""
    reliable = sorted(o.price for o in offers if o.source in ("jsonld", "meta", "css"))
    if len(reliable) < 3:
        return offers
    median = reliable[len(reliable) // 2]
    kept = []
    for o in offers:
        if o.price < 0.3 * median:
            log(f"[belief] {o.store}: {o.price} EUR looks wrong (median {median}), dropped")
        else:
            kept.append(o)
    return kept


def score_offers(goal: Goal, offers: list[Offer], weights: dict | None = None) -> None:
    """U(o) = w_p*cheapness + w_m*match + w_s*in_stock + w_t*trust(source)."""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    prices = [o.price for o in offers if o.price is not None]
    lo, hi = (min(prices), max(prices)) if prices else (0, 1)
    for o in offers:
        cheap = 1.0 if hi == lo else 1 - (o.price - lo) / (hi - lo)
        o.match_score = match_score(goal, o.title)
        stock = {True: 1.0, None: 0.5, False: 0.0}[o.in_stock]
        o.utility = (w["price"] * cheap + w["match"] * o.match_score
                     + w["stock"] * stock + w["trust"] * SOURCE_TRUST.get(o.source, 0.3))
