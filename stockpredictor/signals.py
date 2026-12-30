"""
Signal extraction: turn a forecast (point path + prediction intervals + sentiment)
into a normalized trading ``Signal``. This module is *translation only* — there is
deliberately no trading logic here (that lives in ``strategy.py`` / ``sizing.py``).

A ``Signal`` carries three numbers and a timestamp:

- ``expected_return`` (μ): the one-rebalance-ahead forecast return, i.e. the
  horizon-1 point forecast expressed as a return off the last observed price. The
  fit is in log space, so that point is the *median* of the model's price
  distribution, which sits below its mean. ``return_estimate="mean"`` reports the
  arithmetic mean instead, ``(1 + μ)·exp(s²/2) − 1`` for log-space σ ``s``: the
  quantity the entry gate and Kelly sizing are defined on.
- ``uncertainty`` (σ): a per-period return standard deviation *derived from the
  existing prediction interval*, not invented. Under a normal approximation an 80%
  two-sided band spans ±1.2816σ, so σ ≈ (upper₈₀ − lower₈₀) / (2 · 1.2816). Wider
  bands ⇒ larger σ ⇒ (downstream) smaller positions. The normal approximation is an
  assumption; the bands themselves come from Monte-Carlo simulation of the fit, and
  out of sample they run narrow. ``calibrate_sigma=True`` scales σ by how large the
  model's own recent one-step errors were against the σ it claimed at the time (see
  ``_calibration_scale``).
- ``confidence``: the existing sentiment sample-size + agreement score in [0, 1]
  (0 when there is no news). It is reused here unchanged so the strategy can
  optionally gate on it; with the default ``confidence_floor`` of 0 it is non-binding.

The ``SignalFn`` seam mirrors ``portfolio.WeightFn``: given the point-in-time price
history (timestamps ≤ t), produce the Signal valid as-of t. The real implementation
fits the forecast on that history; tests inject cheap synthetic signal functions.

Both settings are opt-in. With the defaults (``calibrate_sigma=False``,
``return_estimate="median"``) the signal is exactly the one the published study used.

⚠ Educational demo — not financial advice.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock

import pandas as pd

from . import config, forecast
from .forecast import ForecastResult
from .sentiment import SentimentResult

# Two-sided normal z-scores: an 80% band is ±1.2816σ, a 95% band ±1.9600σ. Used to
# back out σ from a prediction-interval half-width (norm.ppf(0.90) / norm.ppf(0.975)).
_Z80 = 1.2815515594
_Z95 = 1.9599639845

# Floor on σ so downstream sizing never divides by ~0 (a vanishing band would imply
# infinite conviction, which is never warranted from an estimated model).
_MIN_SIGMA = 1e-6

# Values are immutable (μ, σ, log-space σ), not mutable Series/ForecastResult objects.
# The key names the data, the model and the signal settings. Include implementation
# identity so injected/replaced forecasters never reuse a production result. The
# bound prevents long-running dashboards growing forever.
_SIGNAL_CACHE_LIMIT = 1024
_SIGNAL_CACHE: OrderedDict[tuple[object, ...], tuple[float, float, float]] = OrderedDict()
_CACHE_LOCK = RLock()

# The model's own one-step estimate: uncalibrated σ, median return. Calibration scores
# these, and with the default settings they are the signal.
_RAW_SETTINGS = (False, "median")


class UnavailableSignalError(ValueError):
    """The forecast lacks a finite point or usable uncertainty estimate."""


def clear_signal_cache() -> None:
    """Clear reusable one-step signals (also useful for isolated tests)."""
    with _CACHE_LOCK:
        _SIGNAL_CACHE.clear()


@dataclass(frozen=True)
class Signal:
    """A normalized, point-in-time trading signal (no position logic attached)."""

    expected_return: float  # μ: one-period-ahead expected return (decimal, e.g. 0.01)
    uncertainty: float  # σ: per-period return standard deviation (> 0)
    confidence: float  # [0, 1]; reused sentiment sample-size + agreement score
    as_of: pd.Timestamp  # the timestamp this signal may be acted on

    def __post_init__(self) -> None:
        if not math.isfinite(self.expected_return):
            raise ValueError("expected return must be finite")
        if not math.isfinite(self.uncertainty) or self.uncertainty <= 0:
            raise ValueError(f"uncertainty (σ) must be finite and positive, got {self.uncertainty}")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")


# A signal function maps (point-in-time price history, config) -> Signal.
SignalFn = Callable[[pd.Series, config.AppConfig], Signal]


def _band_sigmas(fc: ForecastResult, last_price: float) -> tuple[float, float]:
    """Back out the horizon-1 σ from the prediction interval, as a return and in logs.

    Prefers the 80% band (most points fall inside it, so it is the better-estimated
    half-width), falling back to the 95% band. Missing or invalid bands make the
    signal unavailable. The band is in price space; dividing the
    return-space half-width by the normal z-score recovers σ. The same band's width
    in log price gives the σ of the log-space fit, which the log-normal mean needs.
    """
    for coverage, z in ((80, _Z80), (95, _Z95)):
        band = fc.intervals.get(coverage)
        if band is None:
            continue
        lower, upper = band
        if lower.empty or upper.empty:
            continue
        lo, hi = float(lower.iloc[0]), float(upper.iloc[0])
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
            continue
        half_width_price = (hi - lo) / 2.0
        sigma = (half_width_price / z) / last_price
        if math.isfinite(sigma) and sigma > 0:
            return sigma, (math.log(hi) - math.log(lo)) / (2.0 * z)
    raise UnavailableSignalError("no usable prediction interval; uncertainty is unavailable")


def _model_estimate(fc: ForecastResult, last_price: float) -> tuple[float, float, float]:
    """The model's one-step (median return, σ, log-space σ), before any setting."""
    if not math.isfinite(last_price) or last_price <= 0:
        raise UnavailableSignalError("last price must be finite and positive")
    if fc.point.empty:
        raise UnavailableSignalError("point forecast is empty")
    point0 = float(fc.point.iloc[0])
    if not math.isfinite(point0) or point0 <= 0:
        raise UnavailableSignalError("point forecast must be finite and positive")
    mu = point0 / last_price - 1.0
    sigma, log_sigma = _band_sigmas(fc, last_price)
    return mu, max(sigma, _MIN_SIGMA), log_sigma


def _apply_settings(
    mu: float, sigma: float, log_sigma: float, sigma_scale: float, return_estimate: str
) -> tuple[float, float, float]:
    """Apply the opt-in settings to the model's (median return, σ, log-space σ).

    ``sigma_scale=1`` and ``return_estimate="median"`` return the inputs untouched.
    The mean uses the scaled log-space σ: if the model's errors are ``k`` times what
    it claimed, the variance behind the log-normal mean is ``k²`` times larger too.
    """
    if return_estimate not in ("median", "mean"):
        raise ValueError("return_estimate must be 'median' or 'mean'")
    if not math.isfinite(sigma_scale) or sigma_scale < 0:
        raise ValueError("sigma_scale must be finite and non-negative")
    if sigma_scale != 1.0:
        sigma = max(sigma * sigma_scale, _MIN_SIGMA)
        log_sigma *= sigma_scale
        if not math.isfinite(sigma):
            raise UnavailableSignalError("calibrated uncertainty is not finite")
    if return_estimate == "mean":
        try:
            growth = math.exp(0.5 * log_sigma * log_sigma)
        except OverflowError:
            growth = math.inf
        mu = (1.0 + mu) * growth - 1.0
        if not math.isfinite(mu):
            raise UnavailableSignalError("mean expected return is not finite")
    return mu, sigma, log_sigma


def signal_from_forecast(
    fc: ForecastResult,
    last_price: float,
    *,
    sentiment: SentimentResult | None = None,
    as_of: pd.Timestamp | None = None,
    sigma_scale: float = 1.0,
    return_estimate: str = "median",
) -> Signal:
    """Translate a ``ForecastResult`` into a ``Signal`` (μ, σ, confidence, as-of).

    μ is the horizon-1 forecast return; σ comes from the interval width; confidence
    is the sentiment score (0 when no news / sentiment unavailable). ``sigma_scale``
    multiplies σ (the calibration factor) and ``return_estimate="mean"`` turns the
    median return into the log-normal mean; the defaults change nothing.
    """
    mu, sigma, _ = _apply_settings(
        *_model_estimate(fc, last_price), sigma_scale=sigma_scale, return_estimate=return_estimate
    )
    confidence = sentiment.confidence if (sentiment is not None and sentiment.has_news) else 0.0
    as_of = as_of if as_of is not None else fc.point.index[0]
    return Signal(expected_return=mu, uncertainty=sigma, confidence=float(confidence), as_of=as_of)


def _fingerprint(history: pd.Series) -> bytes:
    """Identity of a price history: every date and value, in order."""
    return hashlib.sha256(pd.util.hash_pandas_object(history, index=True).values.tobytes()).digest()


def _cache_key(
    fingerprint: bytes, cfg: config.AppConfig, settings: tuple[object, ...]
) -> tuple[object, ...]:
    """Data, then everything that determines the forecast, then the signal settings."""
    return (
        fingerprint,
        cfg.seasonal_periods,
        cfg.min_months_seasonal,
        cfg.seasonal,
        forecast._SIM_SEED,
        forecast._SIM_REPS,
        tuple(config.INTERVAL_ALPHAS),
        forecast.forecast_with_intervals,
        forecast._fit_holt_winters,
        *settings,
        config.SIGMA_CALIBRATION_WINDOW,
        config.SIGMA_CALIBRATION_MIN_ERRORS,
    )


def _cache_get(key: tuple[object, ...]) -> tuple[float, float, float] | None:
    with _CACHE_LOCK:
        cached = _SIGNAL_CACHE.get(key)
        if cached is not None:
            _SIGNAL_CACHE.move_to_end(key)
    return cached


def _cache_put(key: tuple[object, ...], value: tuple[float, float, float]) -> None:
    with _CACHE_LOCK:
        _SIGNAL_CACHE[key] = value
        _SIGNAL_CACHE.move_to_end(key)
        if len(_SIGNAL_CACHE) > _SIGNAL_CACHE_LIMIT:
            _SIGNAL_CACHE.popitem(last=False)


def _raw_estimate(
    history: pd.Series, cfg: config.AppConfig, fingerprint: bytes
) -> tuple[float, float, float]:
    """The model's one-step estimate for ``history``, fitted once per data and model."""
    key = _cache_key(fingerprint, cfg, _RAW_SETTINGS)
    cached = _cache_get(key)
    if cached is None:
        fc = forecast.forecast_with_intervals(history, cfg, horizon=1)
        cached = _model_estimate(fc, last_price=float(history.iloc[-1]))
        _cache_put(key, cached)
    return cached


def _calibration_scale(history: pd.Series, cfg: config.AppConfig) -> float:
    """How large the model's recent one-step errors were against the σ it claimed.

    For each of the last ``SIGMA_CALIBRATION_WINDOW`` months in ``history``, the model
    is fitted on the prices *before* that month only, and its error on that month's
    return is divided by the σ it gave. The scale is the root-mean-square of those
    ratios: 1 when the claimed σ matched the errors, above 1 when the bands were too
    narrow. Nothing outside ``history`` is read, so the scale at a rebalance date
    depends on no later price; the newest error scored is the forecast made one month
    earlier for the rebalance date itself.

    Returns 1 (no scaling) until ``SIGMA_CALIBRATION_MIN_ERRORS`` forecasts have been
    scored, because a scale from a handful of errors is noise. In a walk-forward
    simulation the fits needed here are the ones earlier rebalances already cached.
    """
    n = len(history)
    start = max(config.MIN_MONTHS_FOR_ANY_FIT, n - config.SIGMA_CALIBRATION_WINDOW)
    if n - start < config.SIGMA_CALIBRATION_MIN_ERRORS:
        return 1.0
    prices = history.to_numpy(dtype=float).tolist()
    # Rows hash independently, so one pass yields every prefix's fingerprint: the
    # same key that prefix was cached under when it was the whole history.
    rows = pd.util.hash_pandas_object(history, index=True).values
    hasher = hashlib.sha256(rows[: start - 1].tobytes())
    squares: list[float] = []
    for length in range(start, n):  # history[:length] forecasts row ``length``
        hasher.update(rows[length - 1 : length].tobytes())
        try:
            mu, sigma, _ = _raw_estimate(history.iloc[:length], cfg, hasher.digest())
        except UnavailableSignalError:
            continue  # that month's forecast had no usable band, so nothing to score
        ratio = (prices[length] / prices[length - 1] - 1.0 - mu) / sigma
        squares.append(ratio * ratio)
    if len(squares) < config.SIGMA_CALIBRATION_MIN_ERRORS:
        return 1.0
    # fsum is exactly rounded, so the scale is the same on every Python version
    # (the built-in sum is compensated from 3.12 on, and plain before).
    scale = math.sqrt(math.fsum(squares) / len(squares))
    if not math.isfinite(scale):
        raise UnavailableSignalError("calibrated uncertainty is not finite")
    return scale


def make_signal_fn(
    cfg: config.AppConfig,
    *,
    sentiment: SentimentResult | None = None,
) -> SignalFn:
    """Build the production ``SignalFn`` that fits the forecast on point-in-time data.

    Fits on supplied history (timestamps ≤ t), reusing the immutable one-step
    return/uncertainty for identical data and forecasting settings across sizing
    and cost variants. Optional sentiment confidence is applied after caching.

    ``cfg.calibrate_sigma`` and ``cfg.return_estimate`` are part of the cache key, so
    a signal built with one setting is never served for another. Both derive from the
    model's own estimate, which is what the default settings return unchanged.
    """

    def _fn(history: pd.Series, cfg_in: config.AppConfig) -> Signal:
        fingerprint = _fingerprint(history)
        settings = (cfg_in.calibrate_sigma, cfg_in.return_estimate)
        if settings == _RAW_SETTINGS:
            cached = _raw_estimate(history, cfg_in, fingerprint)
        else:
            key = _cache_key(fingerprint, cfg_in, settings)
            hit = _cache_get(key)
            if hit is None:
                raw = _raw_estimate(history, cfg_in, fingerprint)
                scale = _calibration_scale(history, cfg_in) if cfg_in.calibrate_sigma else 1.0
                hit = _apply_settings(*raw, sigma_scale=scale, return_estimate=settings[1])
                _cache_put(key, hit)
            cached = hit
        confidence = sentiment.confidence if sentiment is not None and sentiment.has_news else 0.0
        return Signal(cached[0], cached[1], confidence=float(confidence), as_of=history.index[-1])

    return _fn
