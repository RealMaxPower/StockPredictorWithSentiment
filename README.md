# Stock Predictor With Sentiment

> **Forecast a stock's next 12 months — with honest error bars and a built-in
> reality check on whether the forecast is worth anything.**

[![CI](https://github.com/RealMaxPower/StockPredictorWithSentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/RealMaxPower/StockPredictorWithSentiment/actions/workflows/ci.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python](https://img.shields.io/badge/python-3.11%20to%203.14-blue.svg)](https://www.python.org/downloads/)
[![Status](https://img.shields.io/badge/status-v0.3%20%C2%B7%20educational%20demo-orange.svg)](#)

This tool forecasts the next 12 months of a stock's price from its history **with
prediction intervals**, contextualizes it with recent news sentiment, and —
crucially — **measures whether the forecast actually beats naive baselines** before
you trust it. It then offers an optional paper-trading layer that asks the harder
question: *would trading on this forecast have made money after costs?* (Usually: no.)

![AAPL 12-month forecast with 80%/95% prediction intervals](docs/images/forecast-hero.png)

> ⚠️ **Educational demo — not financial advice.** Monthly price forecasting is hard;
> the honest takeaway from the built-in backtest is usually "treat the wide
> uncertainty band seriously." This tool is for learning, not trading.

**At a glance:** v0.3 · modular Python package · regression tests with mocked network clients ·
CI on Python 3.11 to 3.14 · CLI + Streamlit dashboard · forecasts run with **no API key**.

---

## Contents

- [Why this exists](#why-this-exists)
- [Features](#features)
- [Install](#install)
- [Usage](#usage) · [CLI](#cli) · [Dashboard](#dashboard)
- [Paper trading: does the forecast actually pay?](#simulated-betting--position-sizing-paper-trading)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Stack](#stack)
- [Development](#development)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License & citation](#license)

---

## Why this exists

The original script multiplied the whole forecast by `(1 + sentiment)` — a single
positive headline could inflate every forecast month by 50%, and nothing ever
checked if the forecast was any good. v0.2 fixes the methodology and turns the
script into a small, tested package whose guiding principle is **measuring honestly**:
wide intervals whose real coverage is measured, baselines you have to beat, costs that
are always on, and a "NO" that is reported as proudly as a "YES."

## Features

| Capability | What it does |
| --- | --- |
| **Bounded, decaying sentiment tilt** | The news effect is small by construction: at most ±2% in month 1 at the default scale (with a hard ±5% cap behind it), decaying over the horizon and shrunk by a confidence score (sample size + agreement). "No news" is distinct from "neutral"; `--no-sentiment` disables it entirely. |
| **Prediction intervals** | 80%/95% bands via Monte-Carlo simulation instead of a single deterministic line. The fit is in **log space**, so trend/seasonality scale with price level and bands stay positive. The bands tend to run slightly narrow; the backtest reports how often they actually held. |
| **Baselines + walk-forward backtest** | Every run is scored against naive, seasonal-naive, and drift via rolling-origin cross-validation (36 held-out points by default) — MAE/RMSE/MAPE/**MASE**/directional accuracy **and empirical interval coverage**. The verdict is against the **best** baseline, which for prices is usually plain naive. |
| **Month-end forecasts** | The series is resampled to the month-end close (not the within-month average), so metrics reflect a target you could actually trade. |
| **Adjusted close + data guards** | Splits/dividends no longer read as crashes; seasonal fits require ≥24 months (else a non-seasonal fallback). |
| **Time-aligned news** | The news window is anchored to `--end` (not "now"), and the free-tier 30-day limit is surfaced with a loud warning. |
| **Paper-trading simulator** | Optional, cost-aware, walk-forward book that scores a strategy against buy-and-hold *and* the risk-free rate — out of sample. See [below](#simulated-betting--position-sizing-paper-trading). |
| **Batteries included** | A `stockpredictor/` package, pytest suite (mocked network), `ruff`/`mypy`, GitHub Actions CI, `pyproject.toml`, logging, SQLite caching, a Streamlit dashboard, and interactive Plotly HTML. |

## Install

You need **Python 3.11 or newer**; check with `python3 --version`. The `python3` that
ships with macOS is 3.9, and its old `pip` reports the mismatch as `"setup.py" ... not
found`. Install a newer one from [python.org](https://www.python.org/downloads/) or with
`brew install python`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz,ml,app]"   # core + dev tools + plotly + scikit-learn + streamlit
```

Pick fewer extras if you don't need everything: `viz` (interactive Plotly/HTML),
`ml` (SARIMAX/gradient-boosting via scikit-learn), `app` (the Streamlit dashboard),
`finbert` (finance-tuned sentiment), `dev` (pytest/ruff/mypy).

Or run from a checkout without installing the package (core CLI only — no
dashboard/Plotly/scikit-learn):

```bash
pip install -r requirements.txt
python3 stock_forecast_with_sentiment.py --help
```

Set a (free) NewsAPI key to enable sentiment — **optional**; forecasts run without it:

```bash
export NEWSAPI_KEY="YOUR_KEY"     # get one at https://newsapi.org
```

Neither entry point automatically loads `.env`. The dashboard also accepts
`NEWSAPI_KEY` in `.streamlit/secrets.toml`.

`--end` is exclusive. Use `--end 2025-01-01` to include December 2024. Forecasting
uses completed calendar months only: a mid-month end date excludes that partial
month, and an end date in the future is treated as today, so the month in progress
is never counted as complete. Missing interior months stop the run rather than
shortening elapsed time.
The price cache stores complete request snapshots and refreshes historical data
after its TTL as well, because adjusted prices can change after corporate actions.

## Usage

### CLI

```bash
python3 stock_forecast_with_sentiment.py \
  --tickers AAPL,NVDA,MSFT \
  --start 2015-01-01 \
  --end   2025-08-29 \
  --outdir ./stock_plots \
  --compare-models          # also backtest SARIMAX + gradient boosting
```

After `pip install -e .` the console entry point `stock-forecast ...` works too.

Useful flags: `--no-sentiment`, `--sentiment-model {vader,finbert}`, `--pagesize`
(headlines per ticker), `--no-backtest`,
`--compare-models`, `--seasonal {auto,off}`, `--no-cache`, `--db PATH`,
`--log-level {DEBUG,INFO,WARNING,ERROR}`.
US class shares work with a dot or a hyphen: `BRK.B` is looked up, and its files are
named, as `BRK-B`, which is Yahoo's spelling.
`--compare-models` prints every model's backtest MASE, best first.
`--no-sentiment` turns the tilt off and makes no news request, so it uses no NewsAPI
quota and needs no key; `TICKER_news.json` is then an empty list.
`--seasonal off` fits level + trend only; the default `auto` is unchanged (see
[Is the seasonal term earning its keep?](#is-the-seasonal-term-earning-its-keep)).
`--sentiment-model finbert` needs the `finbert` extra and exits with the install
command if it's missing; it never falls back to VADER.
Paper-trading simulation (see [below](#simulated-betting--position-sizing-paper-trading)):
`--simulate`, `--sizing {vol,kelly}`, `--rf-rate`, `--commission-bps`, `--spread-bps`,
`--slippage-bps`, `--fixed-fee`, `--initial-capital`, `--target-vol`,
`--kelly-fraction`, `--holdout`, and the two opt-in signal corrections
`--calibrate-sigma` and `--return-estimate {median,mean}`
(see [below](#two-opt-in-signal-corrections)). Invalid settings fail before any download.

Each run writes, per ticker, into `stock_plots/YYYY-MM-DD/`:
`TICKER_forecasts.png`, `TICKER_forecast.html` (interactive), `TICKER_news.json`,
and `TICKER_metrics.json` (forecast, intervals, backtest, sentiment). The HTML charts
open offline: they load one shared `plotly.min.js` written next to them, so keep that
file with any chart you move or send. JSON uses `null` for undefined metrics and
records the configuration, input-data fingerprint, and implementation fingerprint.

### Dashboard

```bash
streamlit run app.py     # needs the `app` extra (streamlit)
```

![Streamlit dashboard: interactive forecast, sentiment, and backtest table](docs/images/dashboard.png)

Pick a ticker (or a preset watchlist), date range, and headline count (20 by default);
see the interactive chart with its uncertainty band, the sentiment, the backtest table
with a verdict against the best baseline, and the headlines that informed it. Tick **Paper-trading simulation** to add the
equity-curve overlay and scorecard described below.

## Simulated betting & position sizing (paper trading)

> ⚠️ **Educational demo — not financial advice. Paper trading only.** This layer
> moves *simulated* numbers in memory and SQLite. There is no broker, no order
> execution, and no "buy now" output. Nothing here is a recommendation.

A forecast tells you *where the price might go*. It does **not** tell you whether
*trading on it would have made money after costs* — those are different questions,
and a well-calibrated forecast is not an edge. This optional layer answers the
second question honestly:

```
forecast + intervals  →  signal (μ, σ, confidence)
        signal         →  long-only target weight (threshold over the risk-free rate)
        target weight  →  size (volatility targeting, or fractional Kelly)
        positions      →  simulate the book WITH costs, walk-forward
        equity curve   →  scorecard vs buy-and-hold AND the risk-free rate
```

Run it from the CLI with `--simulate`:

```bash
stock-forecast --tickers AAPL --start 2010-01-01 --end 2025-01-01 \
  --simulate --sizing vol --rf-rate 0.04 \
  --commission-bps 1 --spread-bps 5 --slippage-bps 5
```

![Simulated equity curve: strategy vs buy-and-hold vs risk-free, after costs](docs/images/equity-curve.png)

Each simulated ticker writes `TICKER_SIM_equity.png` / `.html` (strategy vs
buy-and-hold vs risk-free) and `TICKER_SIM_metrics.json` (all metrics + the cost
assumptions + the variant id), and prints a plain-language scorecard:

```
SCORECARD — AAPL (after costs, out-of-sample)
  Beat buy-and-hold?   NO   (excess CAGR: -2.3%, excess Sharpe: -0.18)
  Beat risk-free?      YES  (excess CAGR: +1.1%)
  Strategy CAGR:       +5.1%  | Sharpe +0.41
  Max drawdown:        -22.4%
  Turnover (ann.):     3.2x
  Variants tried:      4    ⚠ best-of-N is likely overfit
  Final-period performance: beat BH=NO, beat RF=YES, CAGR +0.8% over 12 mo
  ⚠ Educational demo — not financial advice.
```

### What keeps it honest (and why a "NO" is the expected answer)

- **No lookahead.** The weight at month *t* is computed only from prices with
  timestamps ≤ *t*; it then earns the realized *t→t+1* return it never saw. The
  test suite includes a *leakage tripwire* (shifting the signal one period into the
  future must markedly improve results — if it didn't, the harness would be leaking).
- **Costs are always on.** Every simulated trade, including rebalancing after price
  drift, pays commission + half-spread + slippage and any fixed fee. Accounting is
  in currency units (`--initial-capital 10000` by default); charts normalize wealth
  to 1. Unaffordable trades are rejected. Missing forecast uncertainty targets cash.
- **Benchmarked against both** buy-and-hold *and* the risk-free rate, out of sample.
  Raw return is never the result; excess over both is.
- **Experiment accounting.** CLI and dashboard log configurations and data/code
  fingerprints to SQLite. The scorecard counts distinct experiments, rather than
  repeated executions; without history it reports `untracked`. The final-period
  slice (`--holdout`) is descriptive, is included in the full scorecard, and can be
  viewed repeatedly. It is **not independent validation**. Freeze a strategy and
  reserve genuinely unseen data before making that claim.
- **No durable edge after costs is the expected, honest outcome** for monthly
  single-name timing — not a bug or a failure of the code. The value of this layer
  is *measuring* that truthfully, including (and especially) when the answer is NO.

To write up a study honestly, use [`docs/RESULTS_TEMPLATE.md`](docs/RESULTS_TEMPLATE.md):
it pre-registers your expectation *before* you look at the curves, requires every ticker
to be reported (no cherry-picking), gates a suspicion checklist behind any good-looking
result, and makes the limitations section non-optional. Historical numerical results
are preserved as superseded archives. Corrected fresh-data runs for all 20 names
are recorded in [`docs/RESULTS.md`](docs/RESULTS.md) and
[`docs/PHASE5_DECISION.md`](docs/PHASE5_DECISION.md), with a reproducible snapshot
workflow. The separate Phase 5 predictability screen remains unvalidated.

### Two opt-in signal corrections

Both are off by default, so the published study still reproduces exactly. Each one is
part of the simulation's `variant_id`, so a run with either is a separate experiment.

**`--calibrate-sigma`.** The signal's σ is read off the model's simulated one-step
band, and that band runs narrow. With this flag, σ is multiplied by the root-mean-square
of the model's last 60 standardized one-step errors: each month's forecast error divided
by the σ the model claimed for it. Every one of those forecasts is fitted and scored
using only prices up to the rebalance date. Until 12 forecasts have been scored, σ is
left as it is. The window is rolling because the model is most overconfident on short
histories, so old errors overstate the correction.

**`--return-estimate mean`.** The fit is on log prices, so its point forecast is the
*median* price, and the median return understates the arithmetic expected return by
about σ²/2. That is roughly 0.25% a month at 7% monthly volatility, against a risk-free
hurdle of 0.33% a month at the default 4% rate. `mean` uses `(1 + μ)·exp(σ²/2) − 1`,
with the calibrated σ when both flags are on. It moves the entry gate and the Kelly
fraction. Volatility targeting sizes on σ alone, so there only the gate moves.

Measured on six series (AAPL, MSFT and NVDA from 2015 to April 2026, plus three
synthetic random walks), with `scripts/evaluate_forecasts.py` for coverage and the
simulator for the rest:

| Signal | Band coverage (nominal 80% / 95%) | Months in market | Average weight (vol) | CAGR / Sharpe (vol) | CAGR / Sharpe (Kelly) |
|---|---|---|---|---|---|
| Default | 75.4% / 92.4% | 60% | 0.22 | 7.4% / 0.35 | 12.8% / 0.32 |
| `--calibrate-sigma` | 81.8% / 95.0% | 60% | 0.19 | 6.7% / 0.33 | 10.2% / 0.26 |
| `--return-estimate mean` | 75.4% / 92.6% | 64% | 0.24 | 7.6% / 0.38 | 13.4% / 0.33 |
| Both | 82.4% / 95.1% | 65% | 0.21 | 7.1% / 0.38 | 11.3% / 0.29 |

Coverage is over 945 one-step forecasts made with at least 24 months of history; the
other columns are averages over the six simulations. By series, the 80% band held
71% to 77% of the time by default and 75% to 88% with calibration.

Read it this way. Calibration raised σ by 18% on average, which means smaller
positions: less volatility and drawdown, and less return. The mean estimate keeps the
strategy in the market a little more often. Neither changed a single verdict against
buy-and-hold or cash on any of the six series, and neither is a source of edge. Two
limits: the window of 60 and the minimum of 12 were chosen on these same six series,
so the calibrated coverage is in-sample for that choice; and calibration cannot act in
the first 18 months of a history. With under two years of history the 80% band held
63% of the time by default and 67% with calibration.

### Known limitation: survivorship bias

yfinance serves only **currently-listed** tickers, so any multi-name or
cross-sectional study is biased upward (the delisted losers are invisible). This
layer does not have a point-in-time, delisting-aware universe, so it **does not
present cross-sectional stock-picking results**. Prefer the single-ticker timing
studies it ships with, which are far less exposed to this bias; treat any
multi-ticker comparison as illustrative only. A point-in-time universe (and
deflated-Sharpe multiple-testing correction) is explicit future work.

## How it works

1. **Data** — daily *adjusted* close from yfinance, validated and resampled to the
   **month-end close** (`monthly_agg="last"`; `"mean"` is available for diagnostics
   but smooths the series and flatters the metrics).
2. **Forecast** — Holt-Winters in log space (seasonal when ≥24 months, unless
   `--seasonal off`) with simulated 80%/95% intervals that stay positive.
3. **Backtest** — rolling-origin folds score the model against naive/seasonal-naive/
   drift, name the strongest of the three, and report the empirical coverage of the
   80%/95% bands with the number of points behind it. Directional accuracy is measured
   from the forecast origin; a flat forecast (naive) makes no directional call and gets
   no score.
4. **News** — NewsAPI articles in the window ending at `--end`, scored with VADER (or
   FinBERT). A known company is searched as "NAME stock", "NAME shares" or "NAME
   earnings", not by its bare symbol (`NOW`, `T` and `V` are ordinary words), and
   syndicated copies of a headline count once.
5. **Sentiment tilt** — a bounded, decaying, confidence-shrunk nudge — not a raw multiplier.
6. **Output** — PNG + interactive HTML + JSON; optionally cached/recorded in SQLite.

### Is the seasonal term earning its keep?

A calendar-month pattern is a strong assumption for a stock price, and one ticker's
backtest (36 held-out points) is too small to test it. `scripts/evaluate_forecasts.py`
asks the question properly: for every month-end with enough history, on every price
snapshot you give it, it compares the shipped model (`--seasonal auto`), the same model
without the seasonal term (`--seasonal off`), a damped-trend candidate, and the three
baselines against the naive forecast at 1, 3, and 12 months, and reports how often the
one-step 80%/95% bands held. It also scores the trading signal's own band, with the
model's σ and with `--calibrate-sigma`, on the same forecasts.

```bash
# One TICKER.csv per symbol with Date and adjusted Close columns; nothing is downloaded.
python -m scripts.evaluate_forecasts --prices-dir /path/to/snapshots --out evaluation.json
```

Scores are relative to naive on identical forecast origins: below 1.00 is better than
carrying the last price forward, above 1.00 is worse. It is a measurement tool and
changes no default. Read the result with the same caution as the trading study: origins
within a series overlap, the tickers you still hold data for are survivors, and a model
picked because it scored best on a sample is fitted to that sample. Switching the
default would also change every simulation's `variant_id`, so the published results
would need regenerating.

## Architecture

```
stockpredictor/
  config.py     constants + AppConfig + logging
  data.py       price fetch (injectable) + validation + monthly resample
  forecast.py   Holt-Winters + intervals + baselines + backtest + metrics
  sentiment.py  scoring (VADER/FinBERT) + structured aggregation + bounded tilt
  news.py       NewsAPI fetch with retry/backoff, window anchored to --end
  plotting.py   matplotlib PNG (shaded intervals) + Plotly HTML + equity overlay
  pipeline.py   run_ticker() / run_simulation() — the shared core for CLI + dashboard
  models.py     SARIMAX / gradient-boosting + backtest-based selection
  costs.py      pure transaction-cost model (commission + spread + slippage)
  signals.py    forecast + intervals → normalized trading Signal (μ, σ, confidence)
  strategy.py   long-only threshold rule + signal→weight composition + variant id
  sizing.py     position sizing: volatility targeting / fractional Kelly
  portfolio.py  point-in-time, cost-aware paper-trading simulator + benchmarks
  evaluation.py equity-curve metrics (Sharpe/Sortino/maxDD/…) + honest scorecard
  store.py      optional SQLite price cache + run history + simulation log
  cli.py        argparse entry point
app.py          Streamlit dashboard
scripts/
  regenerate_results.py   rebuild the published trading study from price snapshots
  evaluate_forecasts.py   offline model-vs-naive comparison across many forecast origins
stock_forecast_with_sentiment.py   backward-compatible shim
```

## Stack

- **Forecasting:** statsmodels (Holt-Winters / SARIMAX), scikit-learn (gradient boosting), NumPy / pandas
- **Sentiment:** VADER, optional FinBERT (transformers)
- **Data:** yfinance (prices), NewsAPI (headlines), SQLite (cache + run log)
- **Interfaces:** argparse CLI, Streamlit dashboard, matplotlib + Plotly charts
- **Tooling:** pytest, ruff, mypy, GitHub Actions CI, pip-audit, Dependabot

## Development

```bash
pytest -q --cov=stockpredictor    # tests (no network — clients are mocked)
ruff check . && ruff format --check .
mypy stockpredictor app.py
```

CI runs lint + types + tests across Python 3.11 to 3.14, plus the real FinBERT model, a
`pip-audit` job and a secret scan. Warnings fail the tests.

`python3 update_readme_date.py` updates the example command's `--end` to the most
recent Friday (hardened against a missing/unwritable README and silent no-ops).

## Troubleshooting

- **News window too old**: NewsAPI's free tier only serves about the last month, and the
  news window is the 30 days before `--end`. If `--end` is a few days back, the run warns
  and uses the part of the window the plan covers. If all of it is too old, the run
  warns and uses no news.
- **Short history**: tickers with <24 monthly points fall back to a non-seasonal fit;
  <6 points are skipped with a clear error. Anything under 36 months carries a warning,
  because the bands are overconfident there: on 36 large US stocks the 95% band held the
  real price a year later only about half the time with 6–12 months of history, against
  about 90% with 48 or more.
- **"No verdict: needs 49 months of prices"**: the comparison with the baselines uses 12
  backtest folds of 3 months, plus more than a year of prices before the first one.
- **No NewsAPI key**: forecasts still run (sentiment is simply disabled). A key the
  provider rejects (invalid, disabled, or out of quota) is reported once per ticker and
  not retried.
- **"WORSE than best baseline"**: common, and not a malfunction. Last month's price
  (naive) and a constant-growth line (drift) are hard to beat on monthly prices; the
  verdict names whichever of the three baselines scored best on the same folds.
- **Naive has no directional accuracy**: a flat forecast predicts no direction, so it
  is left unscored instead of being counted as wrong.
- **"The metrics look modest"**: by design. Forecasting the month-end close (not the
  within-month *average*) removes a low-pass filter that used to inflate the scores —
  especially directional accuracy. The honest, harder-to-game numbers are the point.
- **Sentiment is not in the backtest**: the tilt is applied only to the live forecast.
  NewsAPI's free tier serves ~30 days, so there is no point-in-time historical news to
  backtest the tilt against — treat it as context, not validated signal. Note also the
  backtest horizon (`backtest_horizon`, default 3) is shorter than the 12-month forecast.
- **`stock-forecast: No module named 'stockpredictor'`**: some Python builds don't
  process `.pth` files, so an editable install's console script can't find the package.
  Run from the checkout via `python3 stock_forecast_with_sentiment.py ...` or
  `python -m stockpredictor.cli ...` (both add the repo to the path), or do a regular
  `pip install .` (non-editable) so the package lands in site-packages.
- **Simulation metrics look extreme on a short range**: annualized CAGR/Sharpe need
  enough rebalances to mean anything. Below ~24 months the scorecard prints a
  `SMALL SAMPLE` warning — widen `--start`/`--end` (several years) for a trustworthy read.

## Contributing

Contributions of all sizes — bug reports, docs, tests, or features — are welcome.
Please keep the project's framing intact: this is an **educational demo, not
financial advice**, and contributions shouldn't present forecasts as trading signals.

- **Start here:** [`CONTRIBUTING.md`](CONTRIBUTING.md) — setup, the test/lint/type
  commands CI enforces, and what makes a good PR.
- **Community standards:** [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) ·
  [`SECURITY.md`](SECURITY.md) (how to report a vulnerability).
- **Templates:** [issue templates](.github/ISSUE_TEMPLATE) and a
  [pull-request template](.github/PULL_REQUEST_TEMPLATE.md) are provided.
- **History:** see [`docs/CHANGELOG.md`](docs/CHANGELOG.md).

Before opening a PR:

```bash
pytest -q && ruff check . && ruff format --check . && mypy stockpredictor app.py
```

## License

Copyright © 2025–2026 Marshall Cahill

This program is free software: you can redistribute it and/or modify it under the
terms of the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`) as
published by the Free Software Foundation. It is distributed in the hope that it
will be useful, but **without any warranty**; without even the implied warranty of
merchantability or fitness for a particular purpose. See the full license text in
[LICENSE](LICENSE).

If you reference this project in academic work, citation metadata is provided in
[`CITATION.cff`](CITATION.cff).
