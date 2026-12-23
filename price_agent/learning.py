"""Learning component: which shop should the agent visit first?

Each shop is an action of a multi-armed bandit, learned separately for each
product category (the "state", e.g. "монитор", "мишка").

Reward after visiting a shop:
    r = good_offers  -  page_cost * pages_opened  -  fail_penalty * [page failed]
      + best_bonus * [this shop gave the best offer]
(pages, not seconds: cached pages load instantly, pages are a fair cost in every run)

Value update (same incremental rule as Q-learning in Labs 5-6, without a next state):
    Q(s, a) <- Q(s, a) + alpha * (r - Q(s, a))

Action selection: epsilon-greedy over the shop order. Epsilon decays as the
agent gains experience, so it explores early and exploits later.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from .models import Goal, Store


def category_of(goal: Goal) -> str:
    """State = the main product word of the request (first keyword that is not a number/spec)."""
    for k in goal.keywords:
        if k.isalpha() and len(k) > 2:
            return k.lower()
    return "other"


def shop_reward(good_offers: int, pages: int, failed: bool, gave_best: bool,
                cfg: dict) -> float:
    return (good_offers
            - cfg["page_cost"] * pages
            - cfg["fail_penalty"] * failed
            + cfg["best_bonus"] * gave_best)


class ShopBandit:
    def __init__(self, path: str = "learning/q_values.json", alpha: float = 0.2,
                 epsilon: float = 0.3, epsilon_min: float = 0.05, epsilon_decay: float = 0.97,
                 q0: float = 3.0, seed: int | None = None):
        # q0 = initial value of an untried shop; 3.0 is neutral, about 6 would be optimistic
        self.path = Path(path)
        self.alpha, self.eps0, self.eps_min, self.decay, self.q0 = alpha, epsilon, epsilon_min, epsilon_decay, q0
        self.rng = random.Random(seed)
        self.data = {"Q": {}, "N": {}, "episodes": {}, "history": []}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    # ----- helpers -----
    def q(self, state: str, shop: str) -> float:
        return self.data["Q"].get(state, {}).get(shop, self.q0)

    def epsilon(self, state: str) -> float:
        n = self.data["episodes"].get(state, 0)
        return max(self.eps_min, self.eps0 * self.decay ** n)

    # ----- decide -----
    def order(self, state: str, stores: list[Store]) -> tuple[list[Store], str]:
        """epsilon-greedy: explore = random order, exploit = highest Q first."""
        eps = self.epsilon(state)
        if self.rng.random() < eps:
            shuffled = stores[:]
            self.rng.shuffle(shuffled)
            return shuffled, f"explore (eps={eps:.2f})"
        ranked = sorted(stores, key=lambda s: (-self.q(state, s.name), s.priority))
        return ranked, f"exploit (eps={eps:.2f})"

    # ----- learn -----
    def update(self, state: str, shop: str, reward: float) -> float:
        old = self.q(state, shop)
        new = old + self.alpha * (reward - old)
        self.data["Q"].setdefault(state, {})[shop] = round(new, 4)
        self.data["N"].setdefault(state, {})[shop] = self.data["N"].get(state, {}).get(shop, 0) + 1
        return new

    def end_episode(self, state: str, total_reward: float, shops_visited: int) -> None:
        self.data["episodes"][state] = self.data["episodes"].get(state, 0) + 1
        self.data["history"].append({"state": state, "reward": round(total_reward, 3),
                                     "shops_visited": shops_visited})
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    def table(self) -> str:
        lines = []
        for state, shops in self.data["Q"].items():
            lines.append(f"[{state}]  episodes={self.data['episodes'].get(state, 0)}")
            for shop, v in sorted(shops.items(), key=lambda kv: -kv[1]):
                lines.append(f"   {shop:<14} Q={v:6.2f}  visits={self.data['N'][state][shop]}")
        return "\n".join(lines) or "(no experience yet)"
