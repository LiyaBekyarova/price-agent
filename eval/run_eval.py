"""Compare the LLM agent with the rule-based baseline on the same test queries.

Run twice on the same pages: first online (fills the cache), then with
cache mode "only" for repeatable numbers.   python eval/run_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from price_agent.agent import PriceAgent, load_config  # noqa: E402

queries = json.loads(Path(__file__).with_name("queries.json").read_text(encoding="utf-8"))
settings, stores = load_config()

for use_llm in (False, True):
    agent = PriceAgent(settings, stores, use_llm=use_llm)
    ok, times, n_offers = 0, [], []
    for q in queries:
        r = agent.run(q["query"])
        top = r.groups[0].best if r.groups else None
        success = bool(top) and top.price <= q["max_price"] and all(
            w.lower() in top.title.lower() for w in q["must_contain"])
        ok += success
        times.append(r.seconds)
        n_offers.append(sum(len(g.offers) for g in r.groups))
    agent.close()
    name = "LLM agent" if use_llm else "Baseline (rules)"
    print(f"{name:<18} success {ok}/{len(queries)} | avg time {sum(times)/len(times):.1f}s "
          f"| avg offers {sum(n_offers)/len(n_offers):.1f}")
