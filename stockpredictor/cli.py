"""Command-line entry point: argparse, orchestration, and a per-ticker summary."""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime

from . import config, data, evaluation, forecast, pipeline, sentiment
from .sanitize import sanitize_ticker


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Forecast prices (with uncertainty) and contextualize with news sentiment.",
    )
    p.add_argument(
        "-t", "--tickers", required=True, help="Comma-separated tickers, e.g. AAPL,MSFT,NVDA"
    )
    p.add_argument("-s", "--start", required=True, help="Start date YYYY-MM-DD")
    p.add_argument("-e", "--end", required=True, help="Exclusive end date YYYY-MM-DD")
    p.add_argument("-o", "--outdir", default="stock_plots", help="Output directory")
    p.add_argument(
        "--pagesize", type=int, default=config.PAGE_SIZE, help="News headlines to fetch per ticker"
    )
    p.add_argument(
        "--no-sentiment",
        action="store_true",
        help="Disable the sentiment tilt and skip the news request (raw forecast only)",
    )
    p.add_argument(
        "--sentiment-model",
        choices=["vader", "finbert"],
        default="vader",
        help="Sentiment scorer (finbert needs transformers)",
    )
    p.add_argument(
        "--seasonal",
        choices=["auto", "off"],
        default=config.SEASONAL_MODE,
        help="Holt-Winters seasonal term: auto (once 24+ months exist) or off (level + trend only)",
    )
    p.add_argument("--no-backtest", action="store_true", help="Skip walk-forward backtesting")
    p.add_argument(
        "--compare-models",
        action="store_true",
        help="Also backtest SARIMAX and gradient-boosting against the baselines",
    )
    p.add_argument(
        "--no-cache", action="store_true", help="Disable the SQLite price cache / run history"
    )
    p.add_argument("--db", default="stockpredictor.db", help="SQLite database path")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    sim = p.add_argument_group(
        "simulated betting (paper trading only — educational demo, not financial advice)"
    )
    sim.add_argument(
        "--simulate",
        action="store_true",
        help="Run the cost-aware, out-of-sample paper-trading simulation and print a scorecard",
    )
    sim.add_argument(
        "--sizing", choices=["vol", "kelly"], default="vol", help="Position-sizing method"
    )
    sim.add_argument(
        "--rf-rate",
        type=float,
        default=config.RF_ANNUAL,
        help="Annual risk-free rate (sizing + benchmark)",
    )
    sim.add_argument("--commission-bps", type=float, default=config.COMMISSION_BPS)
    sim.add_argument("--spread-bps", type=float, default=config.SPREAD_BPS)
    sim.add_argument("--slippage-bps", type=float, default=config.SLIPPAGE_BPS)
    sim.add_argument(
        "--fixed-fee", type=float, default=config.FIXED_FEE, help="Fee per trade in currency units"
    )
    sim.add_argument(
        "--initial-capital",
        type=float,
        default=config.INITIAL_CAPITAL,
        help="Starting portfolio value in currency units",
    )
    sim.add_argument(
        "--target-vol", type=float, default=config.TARGET_VOL, help="Annualized vol target (vol)"
    )
    sim.add_argument(
        "--kelly-fraction", type=float, default=config.KELLY_FRACTION, help="Fractional Kelly λ"
    )
    sim.add_argument(
        "--calibrate-sigma",
        action=argparse.BooleanOptionalAction,
        default=config.CALIBRATE_SIGMA,
        help="Scale the signal's σ by the model's recent out-of-sample one-step errors",
    )
    sim.add_argument(
        "--return-estimate",
        choices=["median", "mean"],
        default=config.RETURN_ESTIMATE,
        help="Signal's expected return: median (the log-space point forecast) or log-normal mean",
    )
    sim.add_argument(
        "--holdout",
        type=int,
        default=config.HOLDOUT_PERIODS,
        help="Months in the descriptive final-period slice (not independent validation)",
    )
    return p


def _date_dir(base: str) -> str:
    path = os.path.join(base, datetime.now().strftime("%Y-%m-%d"))
    os.makedirs(path, exist_ok=True)
    return path


def _make_news_client(logger) -> object | None:
    key = os.getenv("NEWSAPI_KEY")
    if not key:
        logger.warning("NEWSAPI_KEY not set — running without news (forecasts only).")
        return None
    try:
        from newsapi import NewsApiClient

        return NewsApiClient(api_key=key)
    except Exception:  # noqa: BLE001
        logger.error(
            "Could not init NewsAPI client; check the newsapi-python installation "
            "and API key configuration; continuing without news."
        )
        return None


def _model_comparison(backtest: dict[str, dict[str, float]]) -> str | None:
    """Every backtested model's MASE, best first; ``None`` unless extra models ran."""
    if not set(backtest) - {"holt_winters", *forecast.BASELINES}:
        return None
    ranked: list[tuple[float, str]] = []
    unranked: list[str] = []
    for name, metrics in backtest.items():
        label = name.replace("_", "-")
        if forecast.comparable_mase(metrics):
            ranked.append((metrics["mase"], label))
        else:
            # A model that failed on some folds was scored on an easier or harder
            # subset, so its average can't be ranked against the others.
            scored = int(metrics.get("mase_folds", 0))
            attempted = int(metrics.get("attempted_folds", 0))
            unranked.append(f"{label} not ranked ({scored} of {attempted} folds scored)")
    return ", ".join([f"{label} {score:.3f}" for score, label in sorted(ranked)] + unranked)


def _summarize(result: pipeline.TickerResult, cfg: config.AppConfig, logger) -> None:
    change = (result.forecast.point.iloc[-1] / result.monthly.iloc[-1] - 1) * 100
    hw = result.backtest.get("holt_winters", {})
    hw_mase = hw.get("mase", float("nan"))
    verdict = ""
    # Judge against whichever baseline did best on the same complete folds. For
    # prices that is normally plain naive; seasonal-naive alone is a soft target.
    rival = forecast.strongest_baseline(result.backtest)
    if rival is not None:
        rival_mase = result.backtest[rival]["mase"]
        outcome = "beats" if hw_mase < rival_mase else "WORSE than"
        verdict = f"{outcome} best baseline ({rival.replace('_', '-')}, MASE {rival_mase:.3f})"
    elif result.backtest:
        needed = forecast.months_needed_for_verdict(cfg)
        if len(result.monthly) < needed:
            verdict = f"no verdict: needs {needed} months of prices, has {len(result.monthly)}"
        else:
            verdict = "incomplete fold coverage; comparison unavailable"
    logger.info(
        "%s: %d-mo change %+.1f%% | news=%s (eff %.3f, n=%d) | backtest MASE=%.3f %s",
        result.ticker,
        len(result.forecast.point),
        change,
        result.sentiment.label(),
        result.sentiment.effective,
        result.sentiment.n_articles,
        hw_mase,
        verdict,
    )

    comparison = _model_comparison(result.backtest)
    if comparison is not None:
        logger.info(
            "%s: backtest MASE by model, best first (lower is better) — %s",
            result.ticker,
            comparison,
        )

    # Out-of-sample interval coverage: does the 80/95% band actually cover that often?
    cov80, cov95 = hw.get("coverage80", float("nan")), hw.get("coverage95", float("nan"))
    if cov80 == cov80 or cov95 == cov95:
        logger.info(
            "%s: backtest interval coverage — 80%%=%.0f%% (target 80), 95%%=%.0f%% (target 95) "
            "over %d held-out points",
            result.ticker,
            cov80 * 100,
            cov95 * 100,
            int(hw.get("coverage_points", 0)),
        )

    # The live forecast's month-by-horizon band (the headline uncertainty).
    band = result.forecast.intervals.get(95)
    if band is not None:
        lo, hi = band
        last = result.forecast.point.index[-1].strftime("%Y-%m")
        logger.info(
            "%s: %s point %.2f, 95%% band [%.2f, %.2f]",
            result.ticker,
            last,
            result.forecast.point.iloc[-1],
            lo.iloc[-1],
            hi.iloc[-1],
        )


def _run_and_print_simulation(ticker, cfg, result, out_dir, store, logger) -> None:
    """Run the paper-trading simulation for one ticker and print its scorecard.

    Reuses the monthly series already computed for the forecast (no refetch), logs
    the variant to the store for multiple-testing accounting, and writes the
    SIM_metrics.json + equity-curve artifacts.
    """
    report = pipeline.run_simulation(ticker, cfg, monthly=result.monthly, store=store)
    for warning in report.warnings:
        if warning != config.DISCLAIMER:
            logger.warning("%s: %s", ticker, warning)
    paths = pipeline.persist_simulation_outputs(report, out_dir, cfg)
    if not {"sim_metrics", "sim_plot"}.issubset(paths):
        raise OSError("Required simulation outputs could not be written")
    print()  # blank line so the scorecard stands apart from the log stream
    print(
        evaluation.format_scorecard(
            report.scorecard,
            ticker=ticker,
            variants_tried=report.variants_tried,
            holdout=report.holdout,
        )
    )


def main(argv: list | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logger = config.setup_logging(args.log_level)

    tickers: list[str] = []
    invalid = 0
    for raw in args.tickers.split(","):
        if not raw.strip():
            continue
        try:
            ticker = sanitize_ticker(raw)
        except ValueError as exc:
            logger.error("%s", exc)
            invalid += 1
            continue
        # Compared after normalizing, so BRK.B and BRK-B are one ticker.
        if ticker not in tickers:
            tickers.append(ticker)

    try:
        cfg = config.AppConfig(
            tickers=tickers,
            start=args.start,
            end=args.end,
            outdir=args.outdir,
            page_size=args.pagesize,
            sentiment_enabled=not args.no_sentiment,
            sentiment_model=args.sentiment_model,
            seasonal=args.seasonal,
            use_cache=not args.no_cache,
            db_path=args.db,
            sizing_method=args.sizing,
            rf_annual=args.rf_rate,
            commission_bps=args.commission_bps,
            spread_bps=args.spread_bps,
            slippage_bps=args.slippage_bps,
            fixed_fee=args.fixed_fee,
            initial_capital=args.initial_capital,
            target_vol=args.target_vol,
            kelly_fraction=args.kelly_fraction,
            calibrate_sigma=args.calibrate_sigma,
            return_estimate=args.return_estimate,
            holdout_periods=args.holdout,
        )
    except ValueError as exc:
        logger.error("Invalid configuration: %s", exc)
        return 2
    if not cfg.tickers:
        logger.error("No valid tickers provided.")
        return 1

    out_dir = _date_dir(cfg.outdir)
    logger.info("Saving outputs to %s", out_dir)
    news_client = None
    if cfg.sentiment_enabled:
        news_client = _make_news_client(logger)
        if news_client is None and cfg.sentiment_model != "vader":
            # The scorer is only loaded when there is news, so say that an explicitly
            # requested one was never used.
            logger.warning(
                "--sentiment-model %s has no effect on this run: there is no news to score.",
                cfg.sentiment_model,
            )
    else:
        # Headlines exist only to feed the sentiment tilt. With the tilt off, fetching
        # and scoring them would spend NewsAPI quota and load a scorer for nothing.
        logger.info("Sentiment is off (--no-sentiment): news is not fetched or scored.")

    # Build the scorer once, before any per-ticker work: a missing FinBERT extra
    # fails fast with the install hint instead of once per ticker inside the loop,
    # and FinBERT's model loads once rather than per ticker.
    scorer = None
    if news_client is not None:
        try:
            scorer = sentiment.get_scorer(cfg.sentiment_model)
        except (ImportError, ValueError) as exc:
            logger.error("%s", exc)
            return 2

    # The pause between tickers exists to be polite to remote services. Track real
    # downloads so a ticker served from the price cache, with no news client, does
    # not wait for a request that was never made.
    base_downloader = data._default_downloader
    network = {"used": False}

    def tracked_downloader(*dl_args, **dl_kwargs):
        network["used"] = True
        return base_downloader(*dl_args, **dl_kwargs)

    # Optional SQLite store: read-through price cache + run history.
    store = None
    downloader: data.Downloader = tracked_downloader
    if cfg.use_cache:
        from .store import Store, make_cached_downloader

        store = Store(cfg.db_path)
        downloader = make_cached_downloader(store, tracked_downloader)

    run_date = datetime.now().strftime("%Y-%m-%d")
    failures = 0
    try:
        for i, ticker in enumerate(cfg.tickers):
            if i > 0 and (network["used"] or news_client is not None):
                time.sleep(cfg.inter_ticker_sleep)
            network["used"] = False
            try:
                result = pipeline.run_ticker(
                    ticker,
                    cfg,
                    price_downloader=downloader,
                    news_client=news_client,
                    scorer=scorer,
                    run_backtest=not args.no_backtest,
                    compare_models=args.compare_models,
                )
                paths = pipeline.persist_outputs(result, out_dir, cfg)
                if not {"news", "metrics", "plot"}.issubset(paths):
                    raise OSError("Required forecast outputs could not be written")
                if store is not None:
                    store.save_run(result, run_date, cfg)
                _summarize(result, cfg, logger)
                if args.simulate:
                    _run_and_print_simulation(ticker, cfg, result, out_dir, store, logger)
            except (ValueError, forecast.InsufficientDataError) as exc:
                logger.error("%s: skipped — %s", ticker, exc)
                failures += 1
            except Exception as exc:  # noqa: BLE001 - last-resort guard, logged with trace
                logger.exception("%s: unexpected failure — %s", ticker, exc)
                failures += 1
    finally:
        if store is not None:
            store.close()

    # A rejected symbol was asked for and produced nothing, so it is a failure too.
    failed = failures + invalid
    logger.info("Done: %d ok, %d failed.", len(cfg.tickers) - failures, failed)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
