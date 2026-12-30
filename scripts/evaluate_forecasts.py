"""Rolling-origin comparison of forecast models against the naive forecast.

Run from the checkout root: ``python -m scripts.evaluate_forecasts --help``.

The in-run backtest scores a few dozen held-out points for one ticker, which is too
few to decide a modelling default. This script asks the same question with every
available forecast origin and as many tickers as you supply: at each horizon, is a
model more accurate than simply carrying the last price forward?

Offline by design: it reads ``TICKER.csv`` snapshots (``Date``, adjusted ``Close``),
the same input format as ``scripts.regenerate_results``, and never downloads. It is
a measurement tool only. It does not change any default, and a result on a handful
of surviving large-caps is not evidence about stocks in general.

Method. For every month-end ``t`` with at least ``--min-history`` months of history,
each model is fitted on prices up to ``t`` and forecasts ``t+h`` for each requested
horizon. The error is the absolute difference of log prices, so it is comparable
across price levels. Scores are reported relative to the naive forecast on the
identical origins: below 1.00 is better than naive, above 1.00 is worse. The two
production Holt-Winters variants also report how often their one-step 80% and 95%
bands contained the realized price, and how often the trading signal's own band
(expected return ± z·σ) did, with σ as shipped and with ``--calibrate-sigma``.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import warnings
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from scripts.regenerate_results import _read_snapshot, _versions, _write_json
from stockpredictor import config, data, forecast, signals
from stockpredictor.reproducibility import code_version, data_fingerprint
from stockpredictor.sanitize import sanitize_ticker

REFERENCE = "naive"
# Production models report one-step interval coverage; the rest are point-only.
INTERVAL_MODELS = ("hw_seasonal_auto", "hw_seasonal_off")
# The simulated-trading signal sizes positions from σ. Its band is scored with the
# model's σ (the default) and with the calibrated σ, on the same origins.
SIGNAL_SIGMAS = {"model": False, "calibrated": True}
_Z = {coverage: NormalDist().inv_cdf(0.5 + coverage / 200) for coverage in (80, 95)}
MODELS = {
    "hw_seasonal_auto": "Holt-Winters as shipped: log space, seasonal once history allows",
    "hw_seasonal_off": "Holt-Winters with --seasonal off: log space, level + trend only",
    "hw_damped_trend": "Candidate, not in the package: log space, damped trend, no seasonal",
    "naive": "Last observed price carried forward (the reference)",
    "seasonal_naive": "Price from the same month one year earlier",
    "drift": "Random walk with drift: last price grown at the mean historical log return",
}
CAVEATS = (
    "Descriptive only. Origins within a series overlap and are not independent, "
    "user-supplied tickers are usually survivors, and a model chosen because it "
    "scored best here is fitted to this sample. Not financial advice."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--prices-dir",
        type=Path,
        required=True,
        help="Directory of TICKER.csv files with Date and adjusted Close",
    )
    parser.add_argument("--tickers", help="Comma-separated; default is every CSV in --prices-dir")
    parser.add_argument("--start", default="", help="Inclusive start date YYYY-MM-DD (optional)")
    parser.add_argument("--end", default="", help="Exclusive end date YYYY-MM-DD (optional)")
    parser.add_argument("--horizons", default="1,3,12", help="Forecast horizons in months")
    parser.add_argument(
        "--min-history",
        type=int,
        default=config.MIN_MONTHS_FOR_SEASONAL,
        help="Months of history required before the first forecast origin",
    )
    parser.add_argument("--out", type=Path, help="Write the full results as JSON to a new file")
    return parser


def _damped_trend(history: pd.Series, horizon: int) -> np.ndarray:
    """Log-space additive damped-trend forecast. A candidate, evaluated here only."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(
            np.log(history.to_numpy(dtype=float)),
            trend="add",
            damped_trend=True,
            initialization_method="estimated",
        ).fit(optimized=True)
    return np.exp(np.asarray(fit.forecast(horizon), dtype=float))


def _log_drift(history: pd.Series, horizon: int) -> np.ndarray:
    """Last price compounded at the mean historical log return per month."""
    logs = np.log(history.to_numpy(dtype=float))
    slope = (logs[-1] - logs[0]) / (len(logs) - 1)
    return np.exp(logs[-1] + slope * np.arange(1, horizon + 1))


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def _coverage(inside: dict[int, list[bool]]) -> dict[str, Any]:
    return {
        "80": _mean([float(v) for v in inside[80]]),
        "95": _mean([float(v) for v in inside[95]]),
        "points": len(inside[95]),
    }


def _pool(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Coverage over every ticker's points; a ticker with more points weighs more."""
    points = sum(cell["points"] for cell in cells)
    pooled: dict[str, Any] = {"points": points}
    for coverage in ("80", "95"):
        hits = sum(cell[coverage] * cell["points"] for cell in cells if cell["points"])
        pooled[coverage] = hits / points if points else float("nan")
    return pooled


def evaluate_series(
    monthly: pd.Series, cfg: config.AppConfig, horizons: list[int], min_history: int
) -> dict[str, Any]:
    """Score every model at every eligible origin of one validated monthly series."""
    cfg_auto = replace(cfg, seasonal="auto")
    cfg_off = replace(cfg, seasonal="off")
    n = len(monthly)
    max_h = max(horizons)
    logs = np.log(monthly.to_numpy(dtype=float))
    prices = monthly.to_numpy(dtype=float)
    errors: dict[str, dict[int, list[float]]] = {m: {h: [] for h in horizons} for m in MODELS}
    inside: dict[str, dict[int, list[bool]]] = {m: {80: [], 95: []} for m in INTERVAL_MODELS}
    signal_fn = signals.make_signal_fn(cfg)
    signal_cfgs = {
        model: {
            label: replace(model_cfg, calibrate_sigma=on) for label, on in SIGNAL_SIGMAS.items()
        }
        for model, model_cfg in zip(INTERVAL_MODELS, (cfg_auto, cfg_off), strict=True)
    }
    signal_inside: dict[str, dict[str, dict[int, list[bool]]]] = {
        m: {label: {80: [], 95: []} for label in SIGNAL_SIGMAS} for m in INTERVAL_MODELS
    }
    skipped = 0

    for i in range(min_history - 1, n - 1):
        history = monthly.iloc[: i + 1]  # prices with timestamps <= origin only
        try:
            fitted = {
                "hw_seasonal_auto": forecast.forecast_with_intervals(history, cfg_auto, max_h),
                "hw_seasonal_off": forecast.forecast_with_intervals(history, cfg_off, max_h),
            }
            points: dict[str, np.ndarray] = {
                name: result.point.to_numpy(dtype=float) for name, result in fitted.items()
            }
            points["hw_damped_trend"] = _damped_trend(history, max_h)
            points["naive"] = forecast.naive_forecast(history, max_h).to_numpy(dtype=float)
            points["seasonal_naive"] = forecast.seasonal_naive_forecast(
                history, max_h, cfg.seasonal_periods
            ).to_numpy(dtype=float)
            points["drift"] = _log_drift(history, max_h)
            if any(not (np.isfinite(p).all() and (p > 0).all()) for p in points.values()):
                raise ValueError("a model produced a non-finite or non-positive forecast")
        except Exception:  # noqa: BLE001 - drop the origin for every model, keep the rest
            skipped += 1
            continue
        # Every model is scored on the same origins, so ratios to naive are fair.
        for h in horizons:
            if i + h >= n:
                continue
            for name, point in points.items():
                errors[name][h].append(abs(math.log(point[h - 1]) - logs[i + h]))
        for name, result in fitted.items():
            for coverage in (80, 95):
                band = result.intervals.get(coverage)
                if band is not None:
                    lower, upper = float(band[0].iloc[0]), float(band[1].iloc[0])
                    inside[name][coverage].append(lower <= prices[i + 1] <= upper)
        # The signal sees the same history. Calibration scores earlier one-step
        # forecasts inside it, never the month being predicted here.
        realized = prices[i + 1] / prices[i] - 1.0
        for name, by_sigma in signal_cfgs.items():
            try:
                found = {label: signal_fn(history, c) for label, c in by_sigma.items()}
            except Exception:  # noqa: BLE001, S112 - unscored for both σ; "points" shows it
                continue
            for label, signal in found.items():
                miss = abs(realized - signal.expected_return)
                for coverage, z in _Z.items():
                    signal_inside[name][label][coverage].append(miss <= z * signal.uncertainty)

    mean_error = {m: {str(h): _mean(errors[m][h]) for h in horizons} for m in MODELS}
    relative = {
        m: {
            str(h): mean_error[m][str(h)] / mean_error[REFERENCE][str(h)]
            if errors[REFERENCE][h] and mean_error[REFERENCE][str(h)] > 0
            else float("nan")
            for h in horizons
        }
        for m in MODELS
    }
    return {
        "origins": {str(h): len(errors[REFERENCE][h]) for h in horizons},
        "skipped_origins": skipped,
        "mean_abs_log_error": mean_error,
        "relative_to_naive": relative,
        "one_step_coverage": {m: _coverage(inside[m]) for m in INTERVAL_MODELS},
        "signal_band_coverage": {
            m: {label: _coverage(signal_inside[m][label]) for label in SIGNAL_SIGMAS}
            for m in INTERVAL_MODELS
        },
    }


def _summarize(entries: list[dict[str, Any]], horizons: list[int]) -> dict[str, Any]:
    ok = [entry for entry in entries if entry["status"] == "ok"]

    def ratios(model: str, horizon: int) -> list[float]:
        values = [entry["relative_to_naive"][model][str(horizon)] for entry in ok]
        return [value for value in values if math.isfinite(value)]

    pooled_coverage = {
        model: _pool([entry["one_step_coverage"][model] for entry in ok])
        for model in INTERVAL_MODELS
    }
    pooled_signal = {
        model: {
            label: _pool([entry["signal_band_coverage"][model][label] for entry in ok])
            for label in SIGNAL_SIGMAS
        }
        for model in INTERVAL_MODELS
    }
    return {
        "tickers_scored": len(ok),
        "mean_of_ticker_ratios": {
            model: {str(h): _mean(ratios(model, h)) for h in horizons} for model in MODELS
        },
        "tickers_better_than_naive": {
            model: {str(h): sum(value < 1.0 for value in ratios(model, h)) for h in horizons}
            for model in MODELS
        },
        "one_step_coverage_pooled": pooled_coverage,
        "signal_band_coverage_pooled": pooled_signal,
    }


def _print_report(
    entries: list[dict[str, Any]], summary: dict[str, Any], horizons: list[int]
) -> None:
    ok = [entry for entry in entries if entry["status"] == "ok"]
    names = [name for name in MODELS if name != REFERENCE]
    width = max([len(entry["ticker"]) for entry in entries] + [len("mean of tickers")])
    print("\nMean absolute log error relative to naive (below 1.00 beats naive)")
    for h in horizons:
        print(f"\n  horizon = {h} month(s)")
        print("  " + "ticker".ljust(width) + "".join(name.rjust(18) for name in names))
        for entry in ok:
            cells = (f"{entry['relative_to_naive'][name][str(h)]:.3f}".rjust(18) for name in names)
            print("  " + entry["ticker"].ljust(width) + "".join(cells))
        means = (
            f"{summary['mean_of_ticker_ratios'][name][str(h)]:.3f}".rjust(18) for name in names
        )
        print("  " + "mean of tickers".ljust(width) + "".join(means))
    print("\nOne-step band coverage, pooled over tickers (nominal 80% / 95%)")
    for model, row in summary["one_step_coverage_pooled"].items():
        print(f"  {model.ljust(18)} {row['80']:.1%} / {row['95']:.1%} over {row['points']} points")
    print("\nTrading-signal band coverage, expected return ± z·σ (nominal 80% / 95%)")
    for model, by_sigma in summary["signal_band_coverage_pooled"].items():
        for label, row in by_sigma.items():
            cells = [entry["signal_band_coverage"][model][label] for entry in ok]
            by_ticker = [cell["80"] for cell in cells if cell["points"]]
            spread = f"{min(by_ticker):.1%} to {max(by_ticker):.1%}" if by_ticker else "n/a"
            print(
                f"  {model.ljust(18)} {(label + ' σ').ljust(13)} {row['80']:.1%} / {row['95']:.1%}"
                f" over {row['points']} points (80% by ticker: {spread})"
            )
    for entry in entries:
        if entry["status"] != "ok":
            print(f"\n  {entry['ticker']}: FAILED - {entry['error']['message']}")
    print(f"\n{CAVEATS}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        horizons = sorted({int(part) for part in args.horizons.split(",") if part.strip()})
        if not horizons or horizons[0] <= 0:
            raise ValueError("horizons must be positive integers")
        if args.min_history < config.MIN_MONTHS_FOR_ANY_FIT:
            raise ValueError(f"min-history must be at least {config.MIN_MONTHS_FOR_ANY_FIT}")
        if not args.prices_dir.is_dir():
            raise ValueError(f"prices directory not found: {args.prices_dir}")
        # Remember each snapshot's real path: a discovered "aapl.csv" is ticker AAPL.
        if args.tickers:
            named = [sanitize_ticker(t) for t in args.tickers.split(",") if t.strip()]
            sources = [(ticker, args.prices_dir / f"{ticker}.csv") for ticker in named]
        else:
            found = sorted(args.prices_dir.glob("*.csv"))
            sources = [(sanitize_ticker(path.stem), path) for path in found]
        tickers = [ticker for ticker, _ in sources]
        if not tickers or len(tickers) != len(set(tickers)):
            raise ValueError("provide at least one ticker, without duplicates")
        # Validates the dates; forecasts here are price-only, with no cache or news.
        cfg = config.AppConfig(
            start=args.start, end=args.end, sentiment_enabled=False, use_cache=False
        )
        if args.out is not None and args.out.exists():
            raise ValueError(f"refusing to overwrite existing output: {args.out}")
    except ValueError as exc:
        parser.error(str(exc))

    entries: list[dict[str, Any]] = []
    for ticker, source in sources:
        entry: dict[str, Any] = {"ticker": ticker}
        try:
            contents = source.read_bytes()
            entry["source_sha256"] = hashlib.sha256(contents).hexdigest()
            frame = _read_snapshot(contents).sort_index()
            if cfg.start:
                frame = frame.loc[frame.index >= cfg.start]
            if cfg.end:
                frame = frame.loc[frame.index < cfg.end]
            if frame.empty:
                raise ValueError("no price observations in the requested window")
            monthly, notes = data.to_monthly(frame, ticker, end=cfg.end or None)
            if len(monthly) < args.min_history + 1:
                raise ValueError(
                    f"need at least {args.min_history + 1} complete months, got {len(monthly)}"
                )
            entry.update(
                {
                    "monthly_observations": len(monthly),
                    "monthly_range": [
                        monthly.index[0].strftime("%Y-%m-%d"),
                        monthly.index[-1].strftime("%Y-%m-%d"),
                    ],
                    "data_fingerprint": data_fingerprint(monthly),
                    "warnings": notes,
                }
            )
            entry.update(evaluate_series(monthly, cfg, horizons, args.min_history))
            entry["status"] = "ok"
            print(f"{ticker}: {entry['origins'][str(horizons[0])]} origins scored")
        except Exception as exc:  # noqa: BLE001 - report every ticker, including failures
            entry.update(
                {"status": "error", "error": {"type": type(exc).__name__, "message": str(exc)}}
            )
            print(f"{ticker}: failed - {exc}")
        entries.append(entry)

    summary = _summarize(entries, horizons)
    _print_report(entries, summary, horizons)
    failed = sum(entry["status"] == "error" for entry in entries)
    if args.out is not None:
        _write_json(
            args.out,
            {
                "schema_version": 1,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "code_version": code_version(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "dependencies": _versions(),
                "settings": {
                    "start": cfg.start,
                    "end": cfg.end,
                    "horizons": horizons,
                    "min_history": args.min_history,
                    "seasonal_periods": cfg.seasonal_periods,
                    "min_months_seasonal": cfg.min_months_seasonal,
                    "sigma_calibration_window": config.SIGMA_CALIBRATION_WINDOW,
                    "sigma_calibration_min_errors": config.SIGMA_CALIBRATION_MIN_ERRORS,
                },
                "metric": (
                    "Mean absolute log-price error, relative to the naive forecast on the "
                    "same origins. Below 1 is better than naive."
                ),
                "models": MODELS,
                "attempted": len(entries),
                "failed": failed,
                "results": entries,
                "summary": summary,
                "caveats": CAVEATS,
                "disclaimer": config.DISCLAIMER,
            },
        )
        print(f"Wrote {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
