# Stock Predictor With Sentiment — contributor guide

**Follow these instructions first; fall back to searching the code only if something here is incomplete or wrong.**

This project forecasts 12 months of monthly stock prices **with prediction intervals**,
benchmarks the forecast against naive baselines via a walk-forward backtest, and applies a
**bounded, confidence-shrunk** news-sentiment tilt. An optional paper-trading simulator asks
whether trading on the forecast would have paid after costs. It is a small, tested Python
package (`stockpredictor/`) with a CLI shim, a Streamlit dashboard, and optional SQLite caching.

> The headline rule: never reintroduce the old `forecast * (1 + sentiment)` multiplier, and
> never present a point forecast without its uncertainty band. Credibility is the point.

## Environment

- Python **3.11+**.
- Install for development (add `app` for the dashboard; `finbert` for finance-tuned sentiment):
  ```bash
  pip install -e ".[dev,viz,ml,app]"
  ```
  (core deps live in `pyproject.toml`; `requirements.txt` is kept for the no-install path.)
- `NEWSAPI_KEY` is **optional**. Without it, forecasts still run and sentiment degrades to
  "no news" (the tilt becomes a no-op). Export it in the shell or use Streamlit secrets; `.env` is not automatically loaded.

## Running

```bash
# CLI (shim keeps the original invocation working)
python3 stock_forecast_with_sentiment.py --tickers AAPL,NVDA --start 2015-01-01 --end 2025-01-01 --compare-models
# or, after `pip install -e .`
stock-forecast --tickers AAPL --start 2015-01-01 --end 2025-01-01
# dashboard
streamlit run app.py
# offline studies on TICKER.csv price snapshots (see each script's --help)
python -m scripts.regenerate_results --prices-dir DIR --outdir NEW_DIR
python -m scripts.evaluate_forecasts --prices-dir DIR
```

Flags: `--no-sentiment`, `--sentiment-model {vader,finbert}`, `--pagesize`, `--no-backtest`,
`--compare-models`, `--seasonal {auto,off}`, `--no-cache`, `--db PATH`, `--log-level`.
Paper trading: `--simulate`, `--sizing {vol,kelly}`, `--rf-rate`, `--commission-bps`,
`--spread-bps`, `--slippage-bps`, `--fixed-fee`, `--initial-capital`, `--target-vol`,
`--kelly-fraction`, `--calibrate-sigma`, `--return-estimate {median,mean}`, `--holdout`.

## Validation (do this after every change)

```bash
pytest -q --cov=stockpredictor   # the suite mocks yfinance/NewsAPI — NO network needed
ruff check . && ruff format --check .
mypy stockpredictor app.py
```

All three must be green; CI (`.github/workflows/ci.yml`) runs them on Python 3.11 to 3.14, plus
the real FinBERT model, `pip-audit` and a secret scan. Warnings fail the tests. Tests inject fake clients (`tests/conftest.py`), so add tests for new logic
the same way rather than hitting the network.

## Architecture (where things live)

| Module | Responsibility |
| --- | --- |
| `config.py` | constants (no magic numbers), `AppConfig`, `setup_logging` |
| `data.py` | price fetch (injectable `downloader`), adjusted close, validation, monthly resample |
| `forecast.py` | Holt-Winters + simulated intervals, baselines, backtest, metrics (`InsufficientDataError`) |
| `sentiment.py` | `Scorer` (VADER/FinBERT), `aggregate_sentiment` → `SentimentResult`, `apply_sentiment_tilt` |
| `news.py` | NewsAPI fetch with retry/date-fallback, window anchored to `--end` |
| `plotting.py` | matplotlib PNG (shaded intervals) + `build_plotly_figure` / HTML |
| `pipeline.py` | `run_ticker()` — shared core for CLI + dashboard; `persist_outputs`, `metrics_payload` |
| `models.py` | SARIMAX / gradient-boosting + `select_best_model` (Phase-5, optional) |
| `signals.py` | forecast + intervals → point-in-time `Signal` (μ, σ, confidence), with a signal cache |
| `strategy.py` | long-only entry rule, `build_weight_fn`, and `variant_id` (experiment identity) |
| `sizing.py` | position size: volatility targeting or fractional Kelly |
| `costs.py` | transaction costs: commission + half-spread + slippage + fixed fee |
| `portfolio.py` | `simulate()`: walk-forward paper-trading book, buy-and-hold and risk-free benchmarks |
| `evaluation.py` | equity-curve metrics and the plain-language scorecard |
| `store.py` | optional SQLite price cache + run and simulation history |
| `sanitize.py` | ticker validation, log scrubbing, markdown/URL escaping for untrusted text |
| `serialization.py` | `json_safe`: strict JSON, undefined metrics become `null` |
| `reproducibility.py` | fingerprints of the input data and the package source |
| `cli.py` | argparse entry point |
| `app.py` (root) | Streamlit dashboard |
| `scripts/regenerate_results.py` | rebuild the published trading study from price snapshots |
| `scripts/evaluate_forecasts.py` | offline model-vs-naive comparison across many forecast origins |
| `stock_forecast_with_sentiment.py` (root) | backward-compatible shim → `stockpredictor.cli:main` |

## Conventions

- **Inject I/O.** Network clients (yfinance downloader, NewsAPI client, scorer) are passed in
  so logic stays unit-testable. Don't hardwire `yf.download` / `NewsApiClient` into logic.
- **Keep VADER the zero-dependency default.** FinBERT (`transformers`/`torch`) and sklearn
  (GBM) are optional extras, lazy-imported, and must never be needed by the default
  path. But never substitute one sentiment scorer for another: an explicitly
  requested FinBERT that can't load must fail with the install hint, because the run
  would otherwise be recorded with VADER scores under a FinBERT request.
- **Use `logging`, not `print`.** Never log the API key.
- **Modernized typing** (`from __future__ import annotations`, PEP 585/604) — ruff enforces it.
- Outputs per ticker land in `stock_plots/YYYY-MM-DD/`: `*_forecasts.png`, `*_forecast.html`,
  `*_news.json`, `*_metrics.json`; with `--simulate` also `*_SIM_equity.png`/`.html` and
  `*_SIM_metrics.json`.
- **Simulation defaults are frozen.** `docs/RESULTS.md` has to keep reproducing, so a change to
  the signal or the book is a new opt-in setting that is part of `strategy.variant_config`.

## Common pitfalls

- NewsAPI free tier serves ~30 days; an older `--end` triggers a warning; a no-date
  fallback is forbidden: unavailable historical windows return no news.
- Seasonal Holt-Winters needs ≥24 monthly points; below that the code falls back to
  non-seasonal, and below 6 points raises `InsufficientDataError`.
- `update_readme_date.py` is hardened (script-relative path, error handling, no silent no-op);
  keep it that way.
