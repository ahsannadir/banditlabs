# BanditLabs

![Bandit Labs](static/img/banditlabs-banner.svg)

A small Flask web app for exploring multi-armed bandit strategies. It walks through the explore/use trade-off, runs live single-bandit episodes, benchmarks four strategies, and tests them when the hidden rewards drift.

## Run

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. Set `BANDITLABS_PORT` to use a different port.

## Test

```sh
python -m unittest discover -s tests
```

## Pages

- `/` — intro and strategy explanations
- `/arena` — step through one bandit episode
- `/benchmark` — compare strategies across many runs
- `/drift` — benchmark with non-stationary rewards
- `/methods` — rules, testbed details, and sources

The simulation math lives in `banditlabs/simulation.py`; `INFO.md` has a deeper code walkthrough and `DESIGN.md` covers the visual design.
