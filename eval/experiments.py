"""All experiments for the report, on the simulated shops (eval/sim_env.py).

    python eval/experiments.py            # ~ a few minutes, writes results/*.json and results/*.png
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from price_agent.agent import PriceAgent, load_config  # noqa: E402
from price_agent.learning import category_of  # noqa: E402
from price_agent.reasoning import match_score  # noqa: E402
from sim_env import QUERIES, SimShops  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = [1, 2, 3, 4, 5]
EPISODES = 150                       # one episode = one user request; the 3 queries alternate
WINDOW = 15                          # moving average for the curves


def make_agent(cfg_over: dict, seed: int, run_id: str):
    settings, _ = load_config(str(Path(__file__).resolve().parent.parent / "config"))
    settings = copy.deepcopy(settings)
    settings["browser"]["kind"] = "http"
    settings["agent"]["enough_offers"] = 4
    settings["agent"]["min_shops"] = 2
    settings["learning"]["file"] = f"/tmp/sim_q_{run_id}_{seed}.json"
    Path(settings["learning"]["file"]).unlink(missing_ok=True)
    for path, value in cfg_over.items():
        sect, key = path.split(".")
        settings[sect][key] = value
    env = SimShops(seed)
    agent = PriceAgent(settings, env.stores(), use_llm=False)
    agent.browser = env                                   # simulated shops instead of the internet
    agent.bandit.rng = random.Random(seed + 1000)
    agent.bandit.save = lambda: None                      # keep experiments in memory
    return agent, env, settings


def run(name: str, cfg_over: dict, seed: int) -> dict:
    agent, env, settings = make_agent(cfg_over, seed, name)
    rewards, pages, success, t0 = [], [], [], time.time()
    for ep in range(EPISODES):
        q = QUERIES[ep % len(QUERIES)]
        env.new_episode(category_of(agent_goal(q)))
        with contextlib.redirect_stdout(io.StringIO()):
            r = agent.run(q)
        best = env.best_possible(r.goal, match_score, settings["agent"]["min_match"])
        got = min((o.price for g in r.groups for o in g.offers), default=None)
        success.append(best is None or (got is not None and got <= best * 1.05))
        rewards.append(agent.bandit.data["history"][-1]["reward"])
        pages.append(env.pages_opened)
    return {"name": name, "seed": seed, "rewards": rewards, "pages": pages,
            "success": success, "seconds": time.time() - t0}


def agent_goal(q):
    from price_agent.reasoning import parse_query_rules
    return parse_query_rules(q)


def summarise(runs: list[dict], last: int = 50) -> dict:
    per_seed_r = [st.mean(x["rewards"][-last:]) for x in runs]
    per_seed_p = [st.mean(x["pages"][-last:]) for x in runs]
    per_seed_s = [100 * st.mean(x["success"][-last:]) for x in runs]
    m = lambda v: (round(st.mean(v), 2), round(st.stdev(v), 2) if len(v) > 1 else 0.0)  # noqa: E731
    return {"reward": m(per_seed_r), "pages": m(per_seed_p), "success": m(per_seed_s),
            "seconds": round(st.mean(x["seconds"] for x in runs), 1)}


def curve(runs: list[dict], key: str) -> list[float]:
    avg = [st.mean(x[key][i] for x in runs) for i in range(EPISODES)]
    return [st.mean(avg[max(0, i - WINDOW + 1): i + 1]) for i in range(EPISODES)]


AGENTS = {
    "Случаен ред (без обучение)":   {"learning.epsilon": 1.0, "learning.epsilon_min": 1.0},
    "Фиксиран ред по приоритет":    {"learning.enabled": False},
    "Всички магазини (изчерпващо)": {"learning.enabled": False, "agent.enough_offers": 999},
    "Обучаващ се агент (ε-greedy)": {},
}
PARAMS = {
    "α = 0.05": {"learning.alpha": 0.05}, "α = 0.2": {}, "α = 0.5": {"learning.alpha": 0.5},
    "ε₀ = 0.1": {"learning.epsilon": 0.1}, "ε₀ = 0.6": {"learning.epsilon": 0.6},
}


def main():
    OUT.mkdir(exist_ok=True)
    results = {"main": {}, "params": {}, "curves": {}, "pcurves": {}}
    for name, over in AGENTS.items():
        runs = [run(name, over, s) for s in SEEDS]
        results["main"][name] = summarise(runs)
        results["curves"][name] = {"reward": curve(runs, "rewards"), "pages": curve(runs, "pages")}
        print(name, results["main"][name], flush=True)
    for name, over in PARAMS.items():
        runs = [run("p" + name, over, s) for s in SEEDS]
        results["params"][name] = summarise(runs)
        results["pcurves"][name] = curve(runs, "rewards")
        print(name, results["params"][name], flush=True)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    plots(results)


def plots(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 11})
    x = range(1, EPISODES + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, c in res["curves"].items():
        ax[0].plot(x, c["reward"], label=name)
        ax[1].plot(x, c["pages"], label=name)
    ax[0].set(xlabel="Епизод (заявка)", ylabel="Награда за епизод", title="а) Награда")
    ax[1].set(xlabel="Епизод (заявка)", ylabel="Отворени страници", title="б) Отворени страници")
    for a in ax:
        a.grid(alpha=.3)
    ax[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=200)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, c in res["pcurves"].items():
        ax.plot(x, c, label=name)
    ax.set(xlabel="Епизод (заявка)", ylabel="Награда за епизод")
    ax.grid(alpha=.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "params_curve.png", dpi=200)


if __name__ == "__main__":
    main()
