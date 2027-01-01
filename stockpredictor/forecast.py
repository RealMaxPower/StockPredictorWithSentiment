"""
Forecasting: Holt-Winters point forecasts WITH prediction intervals, simple
baselines to benchmark against, walk-forward backtesting, and error metrics.

The model is never trusted blind: ``backtest`` measures out-of-sample skill and
compares Holt-Winters against naive / seasonal-naive / drift baselines, so the
plan's "does this beat guessing?" question gets an honest answer.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from . import config
from .data import validate_monthly

logger = logging.getLogger("stockpredictor.forecast")

# A model function maps (training series, horizon) -> point-forecast series.
ModelFn = Callable[[pd.Series, int], pd.Series]

_SIM_REPS = 1000
_SIM_SEED = 12345  # fixed so prediction intervals are reproducible


class InsufficientDataError(ValueError):
    """Raised when there is not enough history to fit any forecast model."""


@dataclass
class ForecastResult:
    point: pd.Series
    # coverage (e.g. 80, 95) -> (lower series, upper series)
    intervals: dict[int, tuple[pd.Series, pd.Series]] = field(default_factory=dict)
    seasonal_used: bool = False


def short_history_warning(n_months: int) -> str | None:
    """
    A caution for a forecast fitted on too little history, or ``None`` if there is enough.

    A few months of prices cannot show how far a stock really moves, so both the trend
    and the simulated bands come out overconfident. The stated rates are the measured
    ones documented at ``config.MIN_RELIABLE_HISTORY_MONTHS``.
    """
    if n_months >= config.MIN_RELIABLE_HISTORY_MONTHS:
        return None
    if n_months <= 12:
        held = "about half the time"
    elif n_months < 24:
        held = "about 70% of the time"
    else:
        held = "about 80% of the time"
    return (
        f"only {n_months} months of prices, so this forecast is unreliable: in tests on real "
        f"stocks with this little history, the 95% range held the actual price {held} "
        f"(use {config.MIN_RELIABLE_HISTORY_MONTHS}+ months if the stock has them)"
    )


def _future_index(index: pd.Index, horizon: int) -> pd.DatetimeIndex:
    """Build the next ``horizon`` month-end timestamps after ``index``."""
    freq = getattr(index, "freq", None) or "ME"
    return pd.date_range(index[-1], periods=horizon + 1, freq=freq)[1:]


def _fit_holt_winters(monthly: pd.Series, cfg: config.AppConfig):
    """
    Fit Holt-Winters, using seasonality only when there is enough history and
    ``cfg.seasonal`` allows it.

    Fitting is done in *log* space (``log(price)``) whenever every value is
    positive. Additive trend/seasonal on logs is multiplicative in price, so both
    components scale with the price level — the right assumption for a series that
    can run $20 -> $200 — and exponentiating the forecast/simulated paths keeps the
    point and all interval bounds strictly positive. Falls back to level space if
    any value is non-positive (which should not happen after ``validate_close``).
    Returns ``(fit, seasonal_used, log_space)``.
    """
    log_space = bool((monthly > 0).all())
    work = np.log(monthly) if log_space else monthly
    # ``cfg.seasonal == "off"`` fits level + trend only, whatever the history length.
    seasonal = cfg.seasonal == "auto" and len(monthly) >= cfg.min_months_seasonal
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            work,
            trend="add",
            seasonal="add" if seasonal else None,
            seasonal_periods=cfg.seasonal_periods if seasonal else None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)
    return fit, seasonal, log_space


def forecast_with_intervals(
    monthly: pd.Series, cfg: config.AppConfig, horizon: int | None = None
) -> ForecastResult:
    """
    Point forecast plus prediction intervals via Monte-Carlo simulation of the
    fitted model (robust across statsmodels versions and the seasonal/non-seasonal
    split). Intervals widen with the horizon, communicating real uncertainty.

    ``horizon`` defaults to ``cfg.horizon``; the backtest passes a shorter horizon
    so it can measure empirical out-of-sample coverage of these same bands.
    """
    cfg.validate()
    if len(monthly) < config.MIN_MONTHS_FOR_ANY_FIT:
        raise InsufficientDataError(
            f"need >= {config.MIN_MONTHS_FOR_ANY_FIT} monthly points, got {len(monthly)}"
        )
    validate_monthly(monthly)

    h = cfg.horizon if horizon is None else horizon
    if not isinstance(h, int) or isinstance(h, bool) or h <= 0:
        raise ValueError("forecast horizon must be a positive integer")
    fit, seasonal, log_space = _fit_holt_winters(monthly, cfg)
    point = fit.forecast(h)
    if log_space:
        point = np.exp(point)
    point.index = _future_index(monthly.index, h)
    _prediction_values(point, h)

    intervals: dict[int, tuple[pd.Series, pd.Series]] = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sims = fit.simulate(
                nsimulations=h,
                repetitions=_SIM_REPS,
                anchor="end",
                random_state=_SIM_SEED,
            )
        sims = np.asarray(sims)  # shape (horizon, repetitions)
        if log_space:
            sims = np.exp(sims)  # back to price space -> bounds stay positive
        if sims.shape != (h, _SIM_REPS) or not np.isfinite(sims).all():
            raise ValueError("simulation returned invalid or nonfinite price paths")
        for alpha in config.INTERVAL_ALPHAS:
            coverage = int(round((1 - alpha) * 100))
            lower = np.quantile(sims, alpha / 2, axis=1)
            upper = np.quantile(sims, 1 - alpha / 2, axis=1)
            intervals[coverage] = (
                pd.Series(lower, index=point.index),
                pd.Series(upper, index=point.index),
            )
    except Exception as exc:  # noqa: BLE001 - intervals are best-effort
        logger.warning("Prediction-interval simulation failed (%s); point only.", exc)

    return ForecastResult(point=point, intervals=intervals, seasonal_used=seasonal)


# --- Baselines ---------------------------------------------------------------
def naive_forecast(train: pd.Series, horizon: int) -> pd.Series:
    """Carry the last observed value forward."""
    return pd.Series([train.iloc[-1]] * horizon, index=_future_index(train.index, horizon))


def seasonal_naive_forecast(train: pd.Series, horizon: int, m: int = 12) -> pd.Series:
    """Repeat the value from m periods ago (falls back to naive if too short)."""
    idx = _future_index(train.index, horizon)
    if len(train) < m:
        return pd.Series([train.iloc[-1]] * horizon, index=idx)
    vals = [train.iloc[-m + (h % m)] for h in range(horizon)]
    return pd.Series(vals, index=idx)


def drift_forecast(train: pd.Series, horizon: int) -> pd.Series:
    """Last value plus the average per-step slope over the training series."""
    idx = _future_index(train.index, horizon)
    if len(train) < 2:
        return pd.Series([train.iloc[-1]] * horizon, index=idx)
    slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
    last = train.iloc[-1]
    return pd.Series([last + slope * (h + 1) for h in range(horizon)], index=idx)


@dataclass(frozen=True)
class _HoltWintersModel:
    """Callable adapter whose intervals can reuse the same fit during evaluation."""

    cfg: config.AppConfig

    def __call__(self, train: pd.Series, horizon: int) -> pd.Series:
        self.cfg.validate()
        fit, _, log_space = _fit_holt_winters(train, self.cfg)
        out = fit.forecast(horizon)
        if log_space:
            out = np.exp(out)
        out.index = _future_index(train.index, horizon)
        return out

    def with_intervals(self, train: pd.Series, horizon: int) -> ForecastResult:
        return forecast_with_intervals(train, self.cfg, horizon=horizon)


def holt_winters_model_fn(cfg: config.AppConfig) -> ModelFn:
    """Adapt the Holt-Winters fit into a (train, horizon) -> point-series fn."""
    return _HoltWintersModel(cfg)


def default_models(cfg: config.AppConfig) -> dict[str, ModelFn]:
    """The standard panel: the model plus the baselines it must beat."""
    return {
        "holt_winters": holt_winters_model_fn(cfg),
        "naive": naive_forecast,
        "seasonal_naive": lambda t, h: seasonal_naive_forecast(t, h, cfg.seasonal_periods),
        "drift": drift_forecast,
    }


# --- Metrics -----------------------------------------------------------------
def comparable_mase(*summaries: dict[str, float]) -> bool:
    """Whether every model's MASE covers the same complete set of attempted folds."""
    if not summaries:
        return False
    attempted = summaries[0].get("attempted_folds", 0)
    return attempted > 0 and all(
        summary.get("attempted_folds") == attempted
        and summary.get("folds") == attempted
        and summary.get("mase_folds") == attempted
        and np.isfinite(summary.get("mase", float("nan")))
        for summary in summaries
    )


# The reference forecasts a model has to beat. For prices the hard one is plain
# ``naive`` (last value): a price from 12 months ago is a far weaker predictor, so
# beating ``seasonal_naive`` alone says very little.
BASELINES = ("naive", "seasonal_naive", "drift")


def months_needed_for_verdict(cfg: config.AppConfig) -> int:
    """
    Months of prices needed before the model can be compared with the baselines.

    Every fold must yield a MASE, and MASE is scaled by a one-season-back error, so the
    earliest training window needs more than one season in front of all the folds.
    """
    return cfg.backtest_folds * cfg.backtest_horizon + cfg.seasonal_periods + 1


def strongest_baseline(
    summary: dict[str, dict[str, float]], model: str = "holt_winters"
) -> str | None:
    """The lowest-MASE baseline scored on the same complete folds as ``model``.

    A verdict against a hand-picked baseline is only as honest as the pick, so the
    comparison is always against whichever baseline did best. Returns ``None`` when
    no baseline is comparable (missing, failed folds, or undefined MASE).
    """
    target = summary.get(model, {})
    comparable = {
        name: summary[name]["mase"]
        for name in BASELINES
        if name in summary and comparable_mase(target, summary[name])
    }
    if not comparable:
        return None
    return min(comparable, key=lambda name: comparable[name])


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, train: np.ndarray, m: int = 1) -> float:
    """MASE scaled by the in-sample seasonal-naive MAE (< 1 beats that baseline)."""
    if len(train) <= m:
        return float("nan")
    denom = np.mean(np.abs(train[m:] - train[:-m]))
    if denom == 0:
        return float("nan")
    return float(mae(y_true, y_pred) / denom)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, anchor: float) -> float:
    """Fraction of directional calls, measured from the forecast origin, that were right.

    Both directions are taken relative to ``anchor``, the last price known when the
    forecast was made: did the forecast say "above the origin" and did the price end
    up above it? Comparing a multi-step forecast against *later realized* prices
    instead would score it on information it never had.

    A step where the forecast equals the anchor makes no directional call and is
    left out; a forecast with no calls at all (the naive baseline) scores NaN
    rather than a misleading 0. The old step-to-step definition counted every flat
    step as a miss, so naive landed near 0.3 instead of the 0.5 of a coin flip,
    which flattered any model that merely had a slope.
    """
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    predicted_direction = np.sign(pred - anchor)
    called = predicted_direction != 0
    if not called.any():
        return float("nan")
    actual_direction = np.sign(truth - anchor)
    return float(np.mean(predicted_direction[called] == actual_direction[called]))


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical coverage: the fraction of actuals that fall within [lower, upper].

    A well-calibrated 95% band should cover ~95% of held-out points; reporting the
    realized rate is the honest check on the project's headline uncertainty bands.
    """
    if len(y_true) == 0:
        return float("nan")
    inside = (y_true >= lower) & (y_true <= upper)
    return float(np.mean(inside))


def _prediction_values(prediction: pd.Series, horizon: int) -> np.ndarray:
    """Reject malformed predictions before they can enter evaluation metrics."""
    values = prediction.to_numpy(dtype=float)
    if values.shape != (horizon,) or not np.isfinite(values).all():
        raise ValueError(f"expected {horizon} finite forecast values")
    return values


def backtest(
    monthly: pd.Series,
    cfg: config.AppConfig,
    models: dict[str, ModelFn] | None = None,
) -> dict[str, dict[str, float]]:
    """
    Rolling-origin (expanding-window) backtest. Slides the origin backward in
    ``backtest_horizon`` steps, fits each model on the prefix, scores the held-out
    window, and averages metrics across successful folds. ``folds`` reports actual
    successes; ``attempted_folds`` and ``failed_folds`` expose missing evaluations.
    Model selection must require complete, matching fold coverage.
    """
    cfg.validate()
    validate_monthly(monthly)
    models = default_models(cfg) if models is None else models
    n = len(monthly)
    h = cfg.backtest_horizon
    m = cfg.seasonal_periods
    per_model: dict[str, dict[str, list[float]]] = {
        name: {"mae": [], "rmse": [], "mape": [], "mase": [], "directional": []} for name in models
    }
    # Empirical out-of-sample coverage of the Holt-Winters prediction intervals.
    coverage: dict[str, dict[int, list[float]]] = {
        name: {80: [], 95: []} for name, fn in models.items() if isinstance(fn, _HoltWintersModel)
    }
    # Held-out points behind each coverage figure: a rate over a dozen points moves
    # in steps of ~8%, so the count has to travel with the number.
    coverage_points: dict[str, int] = dict.fromkeys(coverage, 0)
    folds_run = 0
    for k in range(cfg.backtest_folds):
        test_end = n - k * h
        test_start = test_end - h
        if test_start < config.MIN_MONTHS_FOR_ANY_FIT:
            break
        train = monthly.iloc[:test_start]
        test = monthly.iloc[test_start:test_end]
        if len(test) == 0:
            break
        folds_run += 1
        y_true = test.to_numpy()
        anchor = float(train.iloc[-1])
        train_arr = train.to_numpy()
        for name, fn in models.items():
            try:
                interval_result = (
                    fn.with_intervals(train, len(test))
                    if isinstance(fn, _HoltWintersModel)
                    else None
                )
                point = (
                    interval_result.point if interval_result is not None else fn(train, len(test))
                )
                pred = _prediction_values(point, len(test))
                if not point.index.equals(test.index):
                    raise ValueError("forecast dates must match held-out month-end dates")
            except Exception as exc:  # noqa: BLE001 - skip a model that fails a fold
                logger.warning("Model %s failed on fold %d: %s", name, k + 1, exc)
                continue
            per_model[name]["mae"].append(mae(y_true, pred))
            per_model[name]["rmse"].append(rmse(y_true, pred))
            per_model[name]["mape"].append(mape(y_true, pred))
            per_model[name]["mase"].append(mase(y_true, pred, train_arr, m))
            per_model[name]["directional"].append(directional_accuracy(y_true, pred, anchor))
            # The point and interval metrics come from the same fitted model.
            # An injected callable named "holt_winters" is never substituted with
            # the built-in model, nor assigned another model's interval coverage.
            if interval_result is not None:
                scored = False
                for cov, band in interval_result.intervals.items():
                    if cov not in coverage[name]:
                        continue
                    lo, hi = band[0].to_numpy(), band[1].to_numpy()
                    coverage[name][cov].append(interval_coverage(y_true, lo, hi))
                    scored = True
                if scored:
                    coverage_points[name] += len(y_true)

    summary: dict[str, dict[str, float]] = {}
    for name, metrics in per_model.items():
        summary[name] = {
            metric: (float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan"))
            for metric, vals in metrics.items()
        }
        successes = len(metrics["mae"])
        summary[name]["folds"] = float(successes)
        summary[name]["attempted_folds"] = float(folds_run)
        summary[name]["failed_folds"] = float(folds_run - successes)
        summary[name]["mase_folds"] = float(np.isfinite(metrics["mase"]).sum())
        for cov, values in coverage.get(name, {}).items():
            summary[name][f"coverage{cov}"] = float(np.mean(values)) if values else float("nan")
        if name in coverage_points:
            summary[name]["coverage_points"] = float(coverage_points[name])
    return summary
