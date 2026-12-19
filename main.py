"""Command line:  python main.py "монитор 27 144hz до 200 евро"   (add --no-llm for the baseline)"""
import argparse

from price_agent.agent import PriceAgent, format_table, load_config

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("--no-llm", action="store_true", help="baseline agent: rules only")
ap.add_argument("--show-browser", action="store_true", help="watch Chromium work")
ap.add_argument("--config", default="config")
args = ap.parse_args()

settings, stores = load_config(args.config)
if args.show_browser:
    settings["browser"]["headless"] = False
agent = PriceAgent(settings, stores, use_llm=not args.no_llm)
try:
    result = agent.run(args.query)
finally:
    agent.close()

print("\n" + format_table(result))
print("\n" + result.explanation)
print(f"\n({result.seconds} s)")
