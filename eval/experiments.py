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
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from price_agent.agent import PriceAgent, load_config  # noqa: E402
from price_agent.learning import category_of  # noqa: E402
from price_agent.reasoning import match_score, parse_query_rules  # noqa: E402
from sim_env import QUERIES, SimShops  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
SEEDS = list(range(1, 21))
EPISODES = 150                       # one episode = one user request; the 3 queries alternate
EVAL_EPISODES = 51                   # extra greedy episodes after training (epsilon = 0, no updates)
LAST = 50
WINDOW = 15                          # moving average for the curves
THRESHOLD = 70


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


def truth(env: SimShops, url: str):
    u = urlparse(url)
    shop = env.listing.get(u.netloc, {"items": [], "noise": []})
    pid = u.path.rsplit("/", 1)[-1]
    for kind in ("items", "noise"):
        for item_id, title, price, _stock in shop[kind]:
            if item_id == pid:
                return title, price, kind == "noise"
    return None, None, True


def episode(agent, env, settings, ep: int) -> dict:
    q = QUERIES[ep % len(QUERIES)]
    env.new_episode(category_of(parse_query_rules(q)))
    with contextlib.redirect_stdout(io.StringIO()):
        r = agent.run(q)
    best = env.best_possible(r.goal, match_score, settings["agent"]["min_match"])
    offers = [o for g in r.groups for o in g.offers]
    accessories = sum(1 for o in offers if truth(env, o.url)[2])
    got = min((o.price for o in offers if not truth(env, o.url)[2]), default=None)
    loose = min((o.price for o in offers), default=None)
    misread = sum(1 for o in offers if abs(o.price - (truth(env, o.url)[1] or -1)) > 0.005)
    names = [{truth(env, o.url)[0] for o in g.offers} for g in r.groups]
    mixed = sum(1 for n in names if len(n) > 1)
    seen = [t for n in names for t in n]
    split = len(seen) - len(set(seen))
    return {"reward": agent.bandit.data["history"][-1]["reward"], "pages": env.pages_opened,
            "success": best is None or (got is not None and got <= best * 1.05),
            "success_loose": best is None or (loose is not None and loose <= best * 1.05),
            "offers": len(offers), "accessories": accessories, "misread": misread, "groups": len(r.groups), "badgroups": mixed + split}


def run(name: str, cfg_over: dict, seed: int, greedy_eval: bool = False) -> dict:
    agent, env, settings = make_agent(cfg_over, seed, name)
    t0 = time.time()
    eps = [episode(agent, env, settings, ep) for ep in range(EPISODES)]
    seconds = time.time() - t0
    out = {"name": name, "seed": seed, "seconds": seconds,
           "rewards": [e["reward"] for e in eps], "pages": [e["pages"] for e in eps],
           "success": [e["success"] for e in eps],
           "success_loose": [e["success_loose"] for e in eps],
           "accessories": sum(e["accessories"] for e in eps),
           "offers": sum(e["offers"] for e in eps), "misread": sum(e["misread"] for e in eps),
           "groups": sum(e["groups"] for e in eps), "badgroups": sum(e["badgroups"] for e in eps),
           "Q": copy.deepcopy(agent.bandit.data["Q"]), "N": copy.deepcopy(agent.bandit.data["N"])}
    if greedy_eval:
        agent.bandit.eps0 = agent.bandit.eps_min = 0.0
        agent.learning_on = False
        ev = [episode(agent, env, settings, EPISODES + i) for i in range(EVAL_EPISODES)]
        out["eval"] = {"rewards": [e["reward"] for e in ev], "pages": [e["pages"] for e in ev],
                       "success": [e["success"] for e in ev],
                       "success_loose": [e["success_loose"] for e in ev]}
    return out


def mean_std(v: list[float]) -> tuple[float, float]:
    return round(st.mean(v), 2), round(st.stdev(v), 2) if len(v) > 1 else 0.0


def summarise(runs: list[dict], last: int = LAST) -> dict:
    per_seed_s = [100 * st.mean(x["success"][-last:]) for x in runs]
    return {"reward": mean_std([st.mean(x["rewards"][-last:]) for x in runs]),
            "pages": mean_std([st.mean(x["pages"][-last:]) for x in runs]),
            "success": mean_std(per_seed_s),
            "success_per_seed": [round(s) for s in per_seed_s],
            "seeds_over_threshold": sum(s >= THRESHOLD for s in per_seed_s),
            "seconds": round(st.mean(x["seconds"] for x in runs), 1),
            "success_loose": mean_std([100 * st.mean(x["success_loose"][-last:]) for x in runs]),
            "accessories": sum(x["accessories"] for x in runs),
            "offers": sum(x["offers"] for x in runs), "misread": sum(x["misread"] for x in runs),
            "groups": sum(x["groups"] for x in runs), "badgroups": sum(x["badgroups"] for x in runs)}


def summarise_eval(runs: list[dict]) -> dict:
    return summarise([{**x, **x["eval"]} for x in runs], last=EVAL_EPISODES)


def smooth(v: list[float]) -> list[float]:
    return [st.mean(v[max(0, i - WINDOW + 1): i + 1]) for i in range(len(v))]


def curve(runs: list[dict], key: str) -> dict:
    per_seed = [smooth([float(v) for v in x[key]]) for x in runs]
    return {"mean": [st.mean(c[i] for c in per_seed) for i in range(EPISODES)],
            "std": [st.stdev(c[i] for c in per_seed) for i in range(EPISODES)]}


LEARNER = "Обучаващ се агент (ε-greedy)"
AGENTS = {
    "Случаен ред (без обучение)":   {"learning.epsilon": 1.0, "learning.epsilon_min": 1.0},
    "Фиксиран ред по приоритет":    {"learning.enabled": False},
    "Всички магазини (изчерпващо)": {"learning.enabled": False, "agent.enough_offers": 999},
    LEARNER: {},
}
PARAMS = {
    "α = 0,05": {"learning.alpha": 0.05}, "α = 0,2": {}, "α = 0,5": {"learning.alpha": 0.5},
    "ε₀ = 0,1": {"learning.epsilon": 0.1}, "ε₀ = 0,6": {"learning.epsilon": 0.6},
    "Q₀ = 6": {"learning.q0": 6.0},
    "min_match = 0,6": {"agent.min_match": 0.6},
}


def main():
    OUT.mkdir(exist_ok=True)
    results = {"seeds": SEEDS, "main": {}, "params": {}, "curves": {}, "pcurves": {}}
    for name, over in AGENTS.items():
        runs = [run(name, over, s, greedy_eval=name == LEARNER) for s in SEEDS]
        results["main"][name] = summarise(runs)
        results["curves"][name] = {"reward": curve(runs, "rewards"), "pages": curve(runs, "pages")}
        print(name, results["main"][name], flush=True)
        if name == LEARNER:
            results["greedy_eval"] = summarise_eval(runs)
            results["q_mean"] = {
                c: {shop: {"Q": round(st.mean(r["Q"].get(c, {}).get(shop, 3.0) for r in runs), 2),
                           "N": round(st.mean(r["N"].get(c, {}).get(shop, 0) for r in runs), 1)}
                    for shop in sorted({k for r in runs for k in r["Q"].get(c, {})})}
                for c in runs[0]["Q"]}
            print("greedy eval", results["greedy_eval"], flush=True)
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
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 12})
    comma = FuncFormatter(lambda v, _p: f"{v:g}".replace(".", ","))
    x = list(range(1, EPISODES + 1))

    def band(a, c, label):
        line, = a.plot(x, c["mean"], label=label)
        a.fill_between(x, [m - s for m, s in zip(c["mean"], c["std"])],
                       [m + s for m, s in zip(c["mean"], c["std"])], color=line.get_color(), alpha=.15, lw=0)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, c in res["curves"].items():
        band(ax[0], c["reward"], name)
        band(ax[1], c["pages"], name)
    ax[0].set(xlabel="Епизод (заявка)", ylabel="Награда за епизод", title="а) Награда")
    ax[1].set(xlabel="Епизод (заявка)", ylabel="Отворени страници", title="б) Отворени страници")
    for a in ax:
        a.grid(alpha=.3)
        a.yaxis.set_major_formatter(comma)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "learning_curve.png", dpi=200)

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, c in res["pcurves"].items():
        ax.plot(x, c["mean"], label=name.replace("₀", "$_0$").replace("min_match", "съответствие ≥").replace("≥ =", "≥"))
    ax.set(xlabel="Епизод (заявка)", ylabel="Награда за епизод")
    ax.yaxis.set_major_formatter(comma)
    ax.grid(alpha=.3)
    ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "params_curve.png", dpi=200)


if __name__ == "__main__":
    main()
