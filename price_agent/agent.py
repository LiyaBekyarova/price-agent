"""The agent: perceive -> decide -> act loop over the online shops."""
from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import quote_plus

import yaml

from .browser import HttpBrowser, PageCache, make_browser
from .extract import extract_offer, find_product_links
from .learning import ShopBandit, category_of, shop_reward
from .llm import LocalLLM
from .models import Offer, Result, Store
from .reasoning import (BGN_PER_EUR, Planner, drop_price_outliers, group_offers, parse_query,
                        parse_query_rules, score_offers)


def load_config(folder: str = "config") -> tuple[dict, list[Store]]:
    settings = yaml.safe_load(Path(folder, "settings.yaml").read_text(encoding="utf-8"))
    raw = yaml.safe_load(Path(folder, "stores.yaml").read_text(encoding="utf-8"))
    stores = [Store(**s) for s in raw["stores"] if s.pop("enabled", True)]
    return settings, stores


class PriceAgent:
    def __init__(self, settings: dict, stores: list[Store], use_llm: bool = True):
        self.s = settings
        self.use_llm = use_llm
        self.llm = LocalLLM(settings["llm"]["model"], settings["llm"]["host"],
                            enabled=use_llm and settings["llm"].get("enabled", True))
        cache = PageCache(settings["cache"]["folder"], settings["cache"]["mode"])
        self.browser = make_browser(settings["browser"]["kind"], cache,
                                    settings["browser"]["delay_s"], settings["browser"]["headless"])
        self.http = HttpBrowser(cache, settings["browser"]["delay_s"])
        self.planner = Planner(stores, settings["agent"]["enough_offers"],
                               settings["agent"]["time_budget_s"],
                               settings["agent"].get("min_shops", 1))
        lc = settings["learning"]
        self.learning_on = lc.get("enabled", True)
        self.bandit = ShopBandit(lc["file"], lc["alpha"], lc["epsilon"], lc["epsilon_min"],
                                 lc["epsilon_decay"], lc["q0"])
        if not self.learning_on:
            self.bandit.eps0 = self.bandit.eps_min = 0.0   # fixed order by learned Q / priority
        self.log: list[str] = []

    def say(self, msg: str) -> None:
        self.log.append(msg)
        print(msg)

    # ----- the main loop -----
    def run(self, query: str) -> Result:
        t0 = time.time()
        self.log = []
        goal = parse_query(query, self.llm) if self.use_llm else parse_query_rules(query)
        self.say(f"[goal] search='{goal.search_text}' keywords={goal.keywords} "
                 f"max={goal.max_price and round(goal.max_price, 2)} EUR | LLM={'on' if self.llm.enabled else 'off'}")

        good: list[Offer] = []
        state = category_of(goal)
        order, mode = self.bandit.order(state, self.planner.stores)            # DECIDE where to go
        self.planner.t0 = time.time()
        self.say(f"[plan] state='{state}' {mode}: " + " -> ".join(s.name for s in order))
        visits: dict[str, dict] = {}                                           # per-shop stats for the reward
        for store in order:
            url = store.search_url.format(query=quote_plus(goal.search_text))
            self.say(f"[act] {store.name}: open search {url}")
            browser = self.http if store.browser == "http" else self.browser
            html = browser.open(url)                                           # ACT
            visits[store.name] = {"pages": 1, "failed": not html}
            if not html:
                self.say(f"[perceive] {store.name}: page not available, skipping")
                continue
            links = find_product_links(html, url, store.domain, goal,
                                       self.s["agent"]["products_per_store"])  # PERCEIVE
            self.say(f"[perceive] {store.name}: {len(links)} candidate products")
            for link in links:
                visits[store.name]["pages"] += 1
                page = browser.open(link)
                offer = extract_offer(page, link, store.name, self.llm) if page else None
                if not offer:
                    continue
                if offer.currency.upper() in ("BGN", "ЛВ"):
                    offer.price, offer.currency = round(offer.price / BGN_PER_EUR, 2), "EUR"
                ok = goal.accepts(offer)
                self.say(f"   - {offer.title[:60]} | {offer.price} EUR | via {offer.source} | "
                         f"{'kept' if ok else 'rejected (constraints)'}")
                if ok:
                    good.append(offer)
            stop, why = self.planner.should_stop(good, len(visits))
            if stop:
                self.say(f"[decide] stop: {why}")
                break

        good = drop_price_outliers(good, self.say)
        score_offers(goal, good, self.s["agent"].get("weights"))
        good = [o for o in good if o.match_score >= self.s["agent"]["min_match"]]
        groups = sorted(group_offers(good), key=lambda g: g.best.utility, reverse=True)
        self.learn(state, visits, good, groups)                                # LEARN from reward
        result = Result(goal=goal, groups=groups, log=self.log, seconds=round(time.time() - t0, 1))
        result.explanation = self.explain(result)
        return result

    def learn(self, state: str, visits: dict, good: list[Offer], groups: list) -> float:
        """Reward each visited shop, update its Q-value (if learning is on), return the episode reward."""
        best_shop = groups[0].best.store if groups else None
        total = 0.0
        for shop, v in visits.items():
            n_good = sum(1 for o in good if o.store == shop)
            r = shop_reward(n_good, v["pages"], v["failed"], shop == best_shop, self.s["learning"])
            q = self.bandit.update(state, shop, r) if self.learning_on else self.bandit.q(state, shop)
            total += r
            self.say(f"[reward] {shop}: good={n_good} pages={v['pages']} failed={v['failed']} "
                     f"best={shop == best_shop} -> r={r:+.2f}, Q={q:.2f}")
        self.bandit.end_episode(state, total, len(visits))
        self.say(f"[reward] episode total R={total:+.2f}")
        return total

    def explain(self, r: Result) -> str:
        if not r.groups:
            return "No offers matched the request."
        top = r.groups[0].best
        fallback = (f"Best choice: {top.title} at {top.store} for {top.price:.2f} EUR "
                    f"(utility {top.utility:.2f}).")
        if not self.llm.enabled:
            return fallback
        lines = "\n".join(f"{g.best.title} | {g.best.store} | {g.best.price} EUR | "
                          f"utility {g.best.utility:.2f} | in {len(g.offers)} shops" for g in r.groups[:5])
        return self.llm.ask_text(
            "You are a shopping assistant. In 3 short sentences in Bulgarian, explain which offer "
            "is best for the user's request and why. Use only the data given.",
            f"Request: {r.goal.raw_query}\nOffers (best first):\n{lines}") or fallback

    def close(self) -> None:
        self.browser.close()


def format_table(r: Result, top: int = 10) -> str:
    rows = [f"{'#':>2}  {'Product':<50} {'Shop':<12} {'Price €':>8} {'Utility':>7} {'Shops':>5}"]
    for i, g in enumerate(r.groups[:top], 1):
        b = g.best
        rows.append(f"{i:>2}  {b.title[:50]:<50} {b.store[:12]:<12} {b.price:>8.2f} "
                    f"{b.utility:>7.2f} {len(g.offers):>5}")
    return "\n".join(rows)
