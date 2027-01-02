# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.4.0] - 2027-01-02

### Changed
- Python 3.11 or newer is required. Python 3.10 reached end of life on 2026-10-01, and
  current releases of pandas, matplotlib and streamlit no longer support it. If you
  need 3.10, stay on `v0.3.1`.
- The `viz` and `app` extras need plotly 7.3.0 or newer.

## [0.3.1] - 2027-01-02

### Changed
- A known company's news is searched as "NAME stock", "NAME shares" or "NAME earnings"
  instead of by name alone. Searching for "Visa" returned passport and immigration
  stories, which then set the sentiment for `V`. Sentiment scores and the forecast tilt
  are therefore not comparable with 0.3.0.

### Fixed
- VADER, the default sentiment scorer, no longer counts "share" and "shares" as positive
  words. "Apple shares fall" used to score +0.30 and now scores 0. FinBERT is unaffected.
- An `--end` date a few days in the past no longer loses all news on NewsAPI's free plan.
  The plan refuses a whole request if only the start of the window is too old. The window
  now starts on the first full day the plan covers, and a warning gives the dates used.
  This costs one extra request per ticker when it happens.

## [0.3.0] - 2027-01-02

> **Forecasts and backtest numbers are not comparable with 0.2.0.** The model is now
> fitted to log prices at each month's close instead of to monthly averages. The default
> fold count, the definition of directional accuracy, and the baseline named in the
> verdict changed too (see below).
>
> The published study in `docs/RESULTS.md` still stands. It was run on a development
> version from October 2026, and forecasts, intervals, and simulated trading results under
> the default settings have been numerically unchanged since. Its recorded `variant_id`
> values identify the code and configuration that produced them, so a fresh run gets
> different ids: the code changed, and the simulation configuration now includes the
> `seasonal`, `calibrate_sigma` and `return_estimate` settings.

### Added

- Paper-trading simulator (`--simulate`, and a checkbox in the dashboard). It walks forward
  month by month, long-only, and charges costs on every trade. Positions are sized by
  volatility targeting or fractional Kelly. The scorecard compares the result with
  buy-and-hold and the risk-free rate, and counts how many variants were tried. No real
  orders are ever placed.
- `--seasonal {auto,off}` (`AppConfig.seasonal`). `auto`, the default, is the existing
  behavior; `off` fits level and trend only. The setting is part of the simulation's
  `variant_id` and of the signal cache key.
- `scripts/evaluate_forecasts.py`: an offline rolling-origin comparison of the seasonal
  and non-seasonal fits, a damped-trend candidate, and the baselines against the naive
  forecast at several horizons, with one-step interval coverage. It reads price
  snapshots and changes no default.
- The backtest reports how many held-out points its interval coverage rests on
  (`coverage_points`), shown in the CLI next to the coverage figures.
- `--calibrate-sigma` (`AppConfig.calibrate_sigma`, off by default). The trading
  signal's σ comes from the model's simulated one-step band, which runs narrow. When
  on, σ is multiplied by the root-mean-square of the model's last 60 standardized
  one-step errors, each forecast fitted and scored on prices up to the rebalance date
  only; it needs 12 scored forecasts before it acts. On six series the signal's
  80% / 95% band coverage moved from 75.4% / 92.4% to 81.8% / 95.0%.
- `--return-estimate {median,mean}` (`AppConfig.return_estimate`, `median` by default).
  The fit is in log space, so the signal's expected return was the median, about σ²/2
  below the arithmetic mean. `mean` applies the log-normal correction, which feeds the
  entry gate and Kelly sizing.
- Both settings are part of the simulation's `variant_id` and of the signal cache key,
  and are accepted by `scripts/regenerate_results.py`. With the defaults, signals,
  weights and equity curves are bit-for-bit what they were.
- `scripts/evaluate_forecasts.py` also reports the coverage of the trading signal's
  band, with the model's σ and with the calibrated σ, on the same forecast origins.

- Complete-request price-cache snapshots with TTL and adjustment-mode isolation.
- Currency-denominated simulation capital and fixed-fee CLI options; rejected
  unaffordable trades are reported without making the portfolio negative.
- Configuration/data/code identities in output JSON and simulation history.
- Offline dashboard interaction coverage in CI and regression tests for temporal
  alignment, self-financing accounting, missing uncertainty, and failed folds.

- Empirical out-of-sample interval coverage (`coverage80` / `coverage95`) in the
  walk-forward backtest, reported in the CLI alongside the live forecast bands.
- Run history records which sentiment scorer produced each run (`sentiment_model`
  in the `runs` table). Existing databases gain the column automatically; their
  earlier rows stay `NULL` because the scorer used for them is unknown.
- Python 3.13 and 3.14 are tested in CI, next to 3.10 to 3.12.
- CI tests the documented `pip install -r requirements.txt` path on every
  supported Python, and runs the real FinBERT model so bumps to that extra are
  verified.

### Changed

- Python 3.10 or newer is required; 3.9 is no longer supported.
- `--no-sentiment` no longer requests or scores news. It used to fetch headlines for
  every ticker and then leave them out of the forecast, which spent NewsAPI quota for
  nothing. Such a run now needs no key and no scorer, and writes an empty
  `TICKER_news.json`. The dashboard's "Apply sentiment tilt" checkbox is unchanged: it
  still shows the headlines.
- The backtest verdict in the CLI and dashboard compares Holt-Winters with the **best**
  of the three baselines on the same folds, and names it. It used to compare against
  seasonal-naive only, the weakest baseline for prices, which made "beats" close to
  automatic.
- Directional accuracy is measured from the forecast origin: did the forecast and the
  realized price move the same way from the last known price? A forecast that predicts
  no move (naive) gets no score instead of a near-zero one. The earlier step-by-step
  definition compared later steps with prices the forecast never saw and scored naive
  well below a coin flip.
- The default backtest uses 12 folds (36 held-out points) instead of 4 (12 points),
  which was too few to judge coverage or a verdict.
- News search uses the quoted company name for known tickers instead of also matching
  the bare symbol, which pulled in unrelated articles for symbols that are ordinary
  words (`NOW`, `T`, `V`). Unknown tickers must appear alongside a finance term.
  Syndicated copies of the same headline are scored once.
- The default headline count is 20 (was 5). Sentiment confidence needs 8 articles to
  reach full weight, so 5 could never get there. One API request either way.
- HTML charts load one shared `plotly.min.js` written next to them instead of each
  embedding a 4.6 MB copy. They still open offline; keep that file with a chart you move.
- Documentation states the sentiment tilt's real size: at most ±2% in month 1 at the
  default scale. The ±5% cap is a backstop that the default settings never reach.
  The intervals are described by their measured coverage, not as "calibrated".

- Study documentation uses UTC acquisition dates without personal timezone metadata.
- Only completed calendar months are analyzed; `--end` is exclusive and missing
  interior months are rejected. Use the first day of the next month to include a
  complete month.
- Final-period performance replaces the unsupported “touched once” holdout claim.
  Repeated runs count as one experiment when configuration, data, and code match.
- Forecasts/signals are reused across interval evaluation and sizing/cost variants;
  dashboard simulations are cached separately from experiment persistence.
- Undefined JSON metrics are `null`; HTML charts open offline.
- Historical trading reports are preserved as superseded archives. All 20 monthly
  studies were regenerated from fresh retained price snapshots; corrected tables,
  JSON evidence, and the equity chart replace their old headline claims.

- `--sentiment-model finbert` without the `finbert` extra now stops before any
  ticker is processed, with the install command, instead of failing per ticker.
  An unknown scorer name raises instead of silently scoring with VADER.
- `requirements.txt` pins numpy per Python band (it was unpinned), since numpy 2.3+
  dropped Python 3.10 and 2.5 needs 3.12.

- Resample to the month-end close (configurable `monthly_agg`, default `"last"`)
  instead of the within-month average, which smoothed the series and inflated the
  skill metrics. Expect lower, more honest numbers.
- Fit Holt-Winters in log space so trend and seasonality scale with the price
  level and the point forecast and interval bounds stay strictly positive.

### Fixed

- A strategy that stays in cash no longer gets a Sharpe or Sortino ratio, or a "Beat
  risk-free? YES", out of floating-point rounding. Cash earns exactly the risk-free
  rate, so its volatility is zero and both ratios are undefined: `n/a` in the scorecard
  and `null` in JSON. Results for strategies that hold the stock are unchanged.
- An `--end` date in the future no longer loses all news. The news window is clamped to
  today, as prices already were, and the run says so.
- An `--end` date in the future is served from the price cache. The same request used to
  download again on every run.
- `--tickers` runs a repeated ticker once (`BRK.B` and `BRK-B` count as the same one), and
  an invalid symbol counts as a failure in the summary and the exit code. It used to be
  logged and then reported as "0 failed".
- The error for a stock whose prices stop before `--end`, such as a delisted one, says when
  they stop and suggests an end date that works, instead of listing every missing month.
- The offline scripts no longer use a `read_csv` option that pandas 4 removes. Prices are
  still read exactly.
- `update_readme_date.py` exits with an error when it cannot write the README.
- `--sentiment-model finbert` no longer fails on a headline that is short in characters but
  long in tokens (emoji, Chinese or Japanese text). One such article used to stop the
  forecast for that ticker.
- The dashboard keeps showing which tickers failed after you change a setting. The error
  used to disappear on the next click. It also says when a simulation is running.
- Forecasts from less than 36 months of prices carry a warning in the CLI, the dashboard
  and `TICKER_metrics.json`. Newly listed stocks used to get a forecast with no caution,
  although their 95% band is badly overconfident: measured on 36 large US stocks, it
  held the real price a year later about half the time with 6-12 months of history and
  about 80% of the time with 24-30. The forecasts themselves are unchanged.
- When there is too little history to compare the model with the baselines, the CLI and
  dashboard say how many months are needed (49 by default) and how many there are,
  instead of "incomplete fold coverage" or nothing at all.
- The dashboard accepts start and end dates back to 1900. It refused anything more than
  ten years before the default date and then ran with the previous date.
- The README states the Python version it needs, and explains the misleading `setup.py`
  error from the Python 3.9 that ships with macOS.
- FinBERT news often had no effect on the forecast. Confidence falls to zero once the
  article scores disagree by more than a set limit, and that limit was tuned to VADER.
  FinBERT's scores spread wider, so one negative headline among nine positive ones was
  usually enough to cancel the tilt. Each scorer now has its own limit: 0.8 for FinBERT,
  still 0.5 for VADER, whose results are unchanged. Evenly split news still gets little
  or no weight. Expect larger tilts from `--sentiment-model finbert` than before.
- US class shares written with a dot (`BRK.B`, `BF.B`) no longer fail with "No data
  fetched". They are converted to Yahoo's spelling (`BRK-B`) everywhere, including
  output file names, so a price snapshot for the offline scripts is `BRK-B.csv`.
  Exchange suffixes such as `VOD.L` are unchanged.
- `--compare-models` prints every model's backtest MASE, best first. The scores used to
  appear only in `TICKER_metrics.json`.
- `--sentiment-model finbert` says that it has no effect when there is no news to score,
  for example without a `NEWSAPI_KEY`. The run used to continue without mentioning it.
- The dashboard no longer shows "no news", neutral news, or simulation turnover with a
  green up arrow.
- The dashboard uses a `NEWSAPI_KEY` stored in `.streamlit/secrets.toml`. It read the
  key from there but decided whether to fetch news from the environment alone, so
  news stayed off.
- An `--end` date in the future no longer treats the month in progress as complete,
  and no longer fails with a misleading "missing monthly prices" error. The run warns
  and uses completed months only.
- Dollar amounts in headlines are shown as text in the dashboard instead of being
  typeset as math.
- The dashboard colors the backtest verdict by its outcome. A "worse than" verdict
  used to appear in green with an up arrow.
- Expired price-cache snapshots are deleted when a new one is stored; the database no
  longer grows with every distinct date range.
- A rejected NewsAPI key (invalid, missing, disabled, or exhausted) stops at once
  instead of waiting through retries for every ticker. Rate limits are still retried.
- JSON output converts NumPy booleans, arrays, and timestamps instead of passing them
  through to fail at write time.
- The one-second pause between tickers is skipped when the previous ticker made no
  network request (prices served from the cache and no news client).

- NewsAPI diagnostics omit raw provider payloads and client-initialization exception
  text while retaining failure and retry information.
- Numbered coverage-file copies are ignored to avoid committing local source paths.
- Cache expansions fetch the requested history and retain exclusive end semantics;
  historical adjusted prices expire instead of being assumed immutable.
- Historical news never falls back to current articles; publication times must be
  within the requested window.
- GBM volatility features exclude their prediction target and update recursively.
- Backtests report actual successful folds and require comparable model coverage.
- Simulation trades use actual drifted holdings and pay self-financing trade costs.
  Missing or invalid intervals no longer imply negligible risk and maximal exposure.
- Dashboard results survive settings changes, requested simulation failures fail
  the CLI, and invalid configuration is rejected before downloads.
- Setup documentation uses shell exports or Streamlit secrets rather than claiming
  that `.env` files are loaded automatically.

- Interactive Plotly chart: the disclaimer no longer overlaps the date axis,
  prediction-band edges no longer render stray marker dots, and legend colors are
  pinned to match the static PNG.
- FinBERT's model loads once per CLI run instead of once per ticker.

## [0.2.0]

### Added

- 80% and 95% Monte-Carlo prediction intervals around every forecast.
- Baseline models plus a walk-forward, rolling-origin backtest reporting MAE, RMSE,
  MAPE, MASE, and directional accuracy.
- The `stockpredictor` package with a mocked-network pytest suite, ruff (lint +
  format), mypy, GitHub Actions CI, `pyproject.toml`, structured logging, and SQLite
  caching.
- Streamlit dashboard and interactive Plotly HTML output.
- Optional SARIMAX and gradient-boosting models, compared on the same backtest.
- Input sanitization: ticker allow-list validation and markdown/link output escaping.

### Changed

- News sentiment is now a bounded, decaying, confidence-shrunk **tilt** (capped at
  roughly ±5% in month 1) instead of multiplying the entire forecast by
  `(1 + sentiment)`.
- `--no-sentiment` disables the sentiment tilt entirely.
- The news window is anchored to `--end` (not "now"), with a loud free-tier 30-day
  warning when the requested window exceeds the NewsAPI free-tier limit.
- Forecasting now uses adjusted close prices.

### Fixed

- Splits and dividends no longer read as price crashes, thanks to using adjusted close.
- Seasonal fitting now requires at least 24 months of data, with a non-seasonal
  fallback; series shorter than 6 months are skipped with a clear error.

## [0.1.0]

- Initial single-script version that multiplied the forecast by `(1 + sentiment)` with no backtest.

[Unreleased]: https://github.com/RealMaxPower/StockPredictorWithSentiment/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/RealMaxPower/StockPredictorWithSentiment/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/RealMaxPower/StockPredictorWithSentiment/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/RealMaxPower/StockPredictorWithSentiment/compare/652c1a9...v0.3.0
[0.2.0]: https://github.com/RealMaxPower/StockPredictorWithSentiment/compare/62189ce...652c1a9
[0.1.0]: https://github.com/RealMaxPower/StockPredictorWithSentiment/tree/62189ce
