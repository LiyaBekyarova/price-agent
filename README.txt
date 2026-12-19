PRICE AGENT

An intelligent agent that compares prices in Bulgarian online shops.
You type what you want, it opens the shops, reads the offers and ranks them.
It learns which shops to visit first (reward function + epsilon-greedy).
Free, runs locally. Student project, Intelligent Agents, TU Varna.


MODES

  LLM on        a local Ollama model understands the request and explains the result
  LLM off       rules only, no Ollama needed (--no-llm)
  show browser  watch Chromium open the shops (--show-browser)
  cache         config/settings.yaml, cache.mode: use | off | only (only = offline, repeatable)
  learning      learning.enabled: true learns the shop order, false keeps a fixed order
  simulation    eval/experiments.py runs the agent on 6 simulated shops
  web app       streamlit run app.py


INSTALL (Python 3.10+)

  python3 -m venv .venv
  source .venv/bin/activate
  pip install -r requirements.txt
  playwright install chromium

  optional: install Ollama (ollama.com), then  ollama pull qwen2.5:7b


RUN

  python main.py "монитор 27 144hz до 200 евро"
  python main.py "монитор 27 144hz до 200 евро" --no-llm --show-browser
  streamlit run app.py
  python eval/train.py --episodes 10
  python eval/experiments.py


SETTINGS

  shops       config/stores.yaml
  parameters  config/settings.yaml

For learning purposes only. Respect each shop's terms of use.
