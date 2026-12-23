"""Data models shared by all agent modules."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Goal:
    """What the user wants (result of goal formulation)."""
    raw_query: str
    search_text: str                       # text typed into the shop search box
    keywords: list[str]                    # words a matching product title should contain
    max_price: float | None = None         # hard constraint (budget)
    min_price: float | None = None
    currency: str = "EUR"

    def accepts(self, offer: "Offer") -> bool:
        """Hard constraints: offers that break them are discarded."""
        if offer.price is None:
            return False
        if self.max_price is not None and offer.price > self.max_price:
            return False
        if self.min_price is not None and offer.price < self.min_price:
            return False
        return True


@dataclass
class Store:
    name: str
    search_url: str                        # contains {query}
    domain: str
    priority: int = 1
    browser: str | None = None


@dataclass
class Offer:
    """One product offer seen in one shop (a percept)."""
    store: str
    title: str
    price: float | None
    url: str
    currency: str = "EUR"
    in_stock: bool | None = None
    brand: str | None = None
    source: str = "unknown"                # "jsonld" | "llm" | "regex": which sensor produced it
    match_score: float = 0.0               # how well the title fits the goal (0..1)
    utility: float = 0.0                   # final score


@dataclass
class ProductGroup:
    """Offers that the agent believes are the same product."""
    name: str
    offers: list[Offer] = field(default_factory=list)
    confidence: float = 1.0                # belief that all offers are the same product

    @property
    def best(self) -> Offer:
        return max(self.offers, key=lambda o: o.utility)


@dataclass
class Result:
    goal: Goal
    groups: list[ProductGroup]
    log: list[str]                         # trace of the agent loop, useful for the report
    explanation: str = ""
    seconds: float = 0.0
