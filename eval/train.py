"""Train the shop-order learner: run the test queries for several episodes and
print the reward per episode (the learning curve for the report).

    python eval/train.py --episodes 10           # first run online fills the cache
    python eval/train.py --episodes 30 --offline # then train on the saved pages only
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from price_agent.agent import PriceAgent, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=10)
ap.add_argument("--offline", action="store_true", help="use cached pages only")
ap.add_argument("--reset", action="store_true", help="forget what was learned")
ap.add_argument("--config", default="config")
args = ap.parse_args()

settings, stores = load_config(args.config)
if args.offline:
    settings["cache"]["mode"] = "only"
if args.reset:
    Path(settings["learning"]["file"]).unlink(missing_ok=True)

queries = json.loads(Path(__file__).with_name("queries.json").read_text(encoding="utf-8"))
agent = PriceAgent(settings, stores, use_llm=False)
curve = []
try:
    for ep in range(1, args.episodes + 1):
        rewards, pages = [], []
        for q in queries:
            agent.run(q["query"])
            last = agent.bandit.data["history"][-1]
            rewards.append(last["reward"])
            pages.append(last["shops_visited"])
        curve.append(sum(rewards) / len(rewards))
        print(f"episode {ep:>3}: avg reward {curve[-1]:+.2f} | avg shops visited {sum(pages)/len(pages):.1f}")
finally:
    agent.close()

print("\nLearned Q-values:\n" + agent.bandit.table())
try:
    import matplotlib.pyplot as plt
    plt.plot(range(1, len(curve) + 1), curve, marker="o")
    plt.xlabel("Episode"); plt.ylabel("Average reward"); plt.title("Learning curve")
    plt.grid(alpha=.3); plt.savefig("learning_curve.png", dpi=150)
    print("Saved learning_curve.png")
except ImportError:
    print("(pip install matplotlib to save the learning curve plot)")
