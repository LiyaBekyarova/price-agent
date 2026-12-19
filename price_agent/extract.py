"""Sensors: turn raw HTML into structured percepts (Offer objects).

Three levels, tried in order:
  1. JSON-LD (schema.org Product): structured data most shops embed for Google.
  2. Local LLM reads the visible page text and returns JSON.
  3. Regex fallback: title from <h1>, first price-looking number.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from rapidfuzz import fuzz

from .llm import LocalLLM
from .models import Goal, Offer

PRICE_RE = re.compile(r"(\d{1,3}(?:[  .]\d{3})*(?:[.,]\d{1,2})?)\s*(€|EUR|евро|лв\.?|BGN)", re.I)


# ---------- search results page -> product links ----------

def find_product_links(html: str, page_url: str, domain: str, goal: Goal, k: int = 5) -> list[str]:
    """Pick the k links whose text best matches the goal (heuristic, no LLM needed)."""
    soup = BeautifulSoup(html, "html.parser")
    scored: dict[str, float] = {}
    query = " ".join(goal.keywords) or goal.search_text
    for a in soup.find_all("a", href=True):
        text = " ".join(a.get_text(" ", strip=True).split()) or a.get("title", "")
        if len(text) < 12:
            continue
        url = urljoin(page_url, a["href"]).split("#")[0]
        if domain not in urlparse(url).netloc or url == page_url or "search" in url:
            continue
        score = fuzz.token_set_ratio(query.lower(), text.lower())
        scored[url] = max(score, scored.get(url, 0))
    best = sorted(scored, key=scored.get, reverse=True)
    return [u for u in best if scored[u] >= 50][:k]


# ---------- product page -> Offer ----------

def parse_price(value) -> float | None:
    if value is None:
        return None
    s = str(value).replace(" ", " ").strip()
    s = re.sub(r"[^\d,. ]", "", s).replace(" ", "")
    if "," in s and "." in s:                      # 1.234,56 or 1,234.56
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _iter_jsonld(soup: BeautifulSoup):
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                if "@graph" in item:
                    stack.extend(item["@graph"])
                yield item
            elif isinstance(item, list):
                stack.extend(item)


def from_jsonld(soup: BeautifulSoup, url: str, store: str) -> Offer | None:
    for item in _iter_jsonld(soup):
        types = item.get("@type")
        types = types if isinstance(types, list) else [types]
        if "Product" not in types:
            continue
        offers = item.get("offers") or {}
        if isinstance(offers, list):
            offers = offers[0] if offers else {}
        price = parse_price(offers.get("price") or offers.get("lowPrice"))
        if price is None:
            continue
        brand = item.get("brand")
        brand = brand.get("name") if isinstance(brand, dict) else brand
        avail = str(offers.get("availability", ""))
        return Offer(store=store, title=item.get("name", "").strip(), price=price, url=url,
                     currency=offers.get("priceCurrency", "EUR"), brand=brand,
                     in_stock=("InStock" in avail) if avail else None, source="jsonld")
    return None


def from_llm(soup: BeautifulSoup, url: str, store: str, llm: LocalLLM) -> Offer | None:
    if not llm.enabled:
        return None
    text = " ".join(soup.get_text(" ", strip=True).split())[:6000]
    data = llm.ask_json(
        "You extract product data from Bulgarian e-shop pages. Answer ONLY with JSON: "
        '{"title": str, "price": number, "currency": "EUR"|"BGN", "in_stock": bool|null}. '
        "Use the current selling price, not the old crossed-out price.",
        f"URL: {url}\nPAGE TEXT:\n{text}")
    if not isinstance(data, dict) or parse_price(data.get("price")) is None:
        return None
    return Offer(store=store, title=str(data.get("title", "")), price=parse_price(data["price"]),
                 url=url, currency=data.get("currency", "EUR"), in_stock=data.get("in_stock"),
                 source="llm")


def _title(soup: BeautifulSoup) -> str:
    h1 = soup.find("h1")
    if h1:
        return " ".join(h1.get_text(" ", strip=True).split())
    og = soup.find("meta", property="og:title")
    return og.get("content", "").strip() if og else ""


def from_meta(soup: BeautifulSoup, url: str, store: str) -> Offer | None:
    """Microdata / Open Graph price tags (itemprop="price", product:price:amount)."""
    tag = (soup.find(attrs={"itemprop": "price"})
           or soup.find("meta", property="product:price:amount")
           or soup.find("meta", property="og:price:amount"))
    if not tag:
        return None
    price = parse_price(tag.get("content") or tag.get_text(" ", strip=True))
    title = _title(soup)
    if price is None or not title:
        return None
    cur_tag = (soup.find(attrs={"itemprop": "priceCurrency"})
               or soup.find("meta", property="product:price:currency"))
    cur = (cur_tag.get("content") if cur_tag else None) or "EUR"
    return Offer(store=store, title=title, price=price, url=url, currency=cur, source="meta")


BAD_PRICE_CLASS = re.compile(r"old|strike|before|initial|was|rrp|regular|month|install|vnoski|"
                             r"credit|leasing|delivery|shipping|voucher|bonus", re.I)


def _price_from_element(el) -> float | None:
    """Handles shop markup like 89<sup>00</sup> €  (eMAG and others)."""
    sup = el.find("sup")
    if sup:
        cents = re.sub(r"\D", "", sup.get_text())
        sup.extract()
        whole = re.sub(r"[^\d]", "", el.get_text())
        return float(f"{whole}.{cents or 0}") if whole else None
    m = PRICE_RE.search(el.get_text(" ", strip=True)) or re.search(r"\d+(?:[.,]\d{1,2})?", el.get_text())
    return parse_price(m.group(1) if m and m.lastindex else (m.group(0) if m else None))


def from_price_class(soup: BeautifulSoup, url: str, store: str) -> Offer | None:
    """First element whose CSS class says 'price' but not 'old price', 'monthly', 'voucher'..."""
    title = _title(soup)
    if not title:
        return None
    for el in soup.find_all(class_=re.compile("price", re.I)):
        classes = " ".join(el.get("class", []))
        if BAD_PRICE_CLASS.search(classes) or el.find_parent(class_=BAD_PRICE_CLASS):
            continue
        price = _price_from_element(el)
        if price and price >= 1:
            return Offer(store=store, title=title, price=price, url=url, source="css")
    return None


def from_regex(soup: BeautifulSoup, url: str, store: str) -> Offer | None:
    """Last resort: first price-looking text. Unreliable, so it gets low trust."""
    title = _title(soup)
    m = PRICE_RE.search(soup.get_text(" ", strip=True))
    if not title or not m:
        return None
    cur = "BGN" if m.group(2).lower().startswith(("лв", "bgn")) else "EUR"
    return Offer(store=store, title=title, price=parse_price(m.group(1)),
                 url=url, currency=cur, source="regex")


def extract_offer(html: str, url: str, store: str, llm: LocalLLM) -> Offer | None:
    """Sensors from most to least reliable."""
    soup = BeautifulSoup(html, "html.parser")
    for sensor in (from_jsonld, from_meta, from_price_class):
        if offer := sensor(soup, url, store):
            return offer
    return from_llm(soup, url, store, llm) or from_regex(soup, url, store)
