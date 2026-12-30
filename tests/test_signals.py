"""Tests for signal extraction: μ from the point forecast, σ from the intervals."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockpredictor import signals
from stockpredictor.forecast import ForecastResult
from stockpredictor.sentiment import aggregate_sentiment
from stockpredictor.signals import Signal, signal_from_forecast


def _forecast(point0: float, lo80: float, hi80: float, lo95=None, hi95=None) -> ForecastResult:
    idx = pd.date_range("2025-01-31", periods=1, freq="ME")
    intervals = {80: (pd.Series([lo80], index=idx), pd.Series([hi80], index=idx))}
    if lo95 is not None:
        intervals[95] = (pd.Series([lo95], index=idx), pd.Series([hi95], index=idx))
    return ForecastResult(point=pd.Series([point0], index=idx), intervals=intervals)


def test_mu_is_horizon1_return():
    fc = _forecast(point0=110.0, lo80=105.0, hi80=115.0)
    sig = signal_from_forecast(fc, last_price=100.0)
    assert sig.expected_return == pytest.approx(0.10)  # 110/100 - 1


def test_sigma_from_80_band_uses_normal_z():
    # Half-width in price = (115-105)/2 = 5; σ_price = 5/1.2816; σ_ret = σ_price/100.
    fc = _forecast(point0=110.0, lo80=105.0, hi80=115.0)
    sig = signal_from_forecast(fc, last_price=100.0)
    expected = (5.0 / signals._Z80) / 100.0
    assert sig.uncertainty == pytest.approx(expected)


def test_sigma_falls_back_to_95_band_when_80_absent():
    idx = pd.date_range("2025-01-31", periods=1, freq="ME")
    fc = ForecastResult(
        point=pd.Series([110.0], index=idx),
        intervals={95: (pd.Series([100.0], index=idx), pd.Series([120.0], index=idx))},
    )
    sig = signal_from_forecast(fc, last_price=100.0)
    expected = (10.0 / signals._Z95) / 100.0  # half-width 10 over z95
    assert sig.uncertainty == pytest.approx(expected)


def test_missing_intervals_make_signal_unavailable():
    idx = pd.date_range("2025-01-31", periods=1, freq="ME")
    fc = ForecastResult(point=pd.Series([110.0], index=idx), intervals={})
    with pytest.raises(signals.UnavailableSignalError, match="uncertainty is unavailable"):
        signal_from_forecast(fc, last_price=100.0)


def test_confidence_comes_from_sentiment_else_zero():
    fc = _forecast(point0=110.0, lo80=105.0, hi80=115.0)
    assert signal_from_forecast(fc, 100.0).confidence == 0.0  # no sentiment
    sent = aggregate_sentiment([0.3, 0.4, 0.35, 0.5])  # agreeing, positive
    sig = signal_from_forecast(fc, 100.0, sentiment=sent)
    assert sig.confidence == pytest.approx(sent.confidence)
    assert sig.confidence > 0.0


def test_signal_rejects_bad_values():
    ts = pd.Timestamp("2025-01-31")
    with pytest.raises(ValueError):
        Signal(expected_return=0.0, uncertainty=0.0, confidence=0.5, as_of=ts)
    with pytest.raises(ValueError):
        Signal(expected_return=0.0, uncertainty=0.1, confidence=1.5, as_of=ts)


def test_make_signal_fn_runs_real_forecast(monthly, cfg):
    sig_fn = signals.make_signal_fn(cfg)
    sig = sig_fn(monthly, cfg)
    assert isinstance(sig, Signal)
    assert sig.uncertainty > 0.0
    assert sig.as_of == monthly.index[-1]
    assert np.isfinite(sig.expected_return)


@pytest.mark.parametrize(
    "bounds", [(110, 100), (100, 100), (np.nan, 110), (100, np.inf), (-10, 110)]
)
def test_invalid_interval_is_unavailable(bounds):
    fc = _forecast(105.0, *bounds)
    with pytest.raises(signals.UnavailableSignalError):
        signal_from_forecast(fc, last_price=100.0)


@pytest.mark.parametrize("field", ["expected_return", "uncertainty", "confidence"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_signal_rejects_nonfinite_fields(field, value):
    values = {
        "expected_return": 0.01,
        "uncertainty": 0.1,
        "confidence": 0.5,
        "as_of": pd.Timestamp("2025-01-31"),
    }
    values[field] = value
    with pytest.raises(ValueError):
        Signal(**values)


def test_signal_cache_reuses_forecasts_across_sizing_but_not_data_or_model_changes(
    monthly, cfg, monkeypatch
):
    signals.clear_signal_cache()
    calls = []

    def predict(history, settings, horizon):
        calls.append((len(history), settings.min_months_seasonal))
        return _forecast(110, 100, 120)

    monkeypatch.setattr(signals.forecast, "forecast_with_intervals", predict)
    fn = signals.make_signal_fn(cfg)
    original = fn(monthly, cfg)
    assert fn(monthly, replace(cfg, sizing_method="kelly", commission_bps=50)) == original
    assert len(calls) == 1
    fn(monthly, replace(cfg, min_months_seasonal=36))
    changed = monthly.copy()
    changed.iloc[-1] += 1
    fn(changed, cfg)
    assert len(calls) == 3
    # A different model must never be served the seasonal fit's cached signal.
    fn(monthly, replace(cfg, seasonal="off"))
    assert len(calls) == 4
    monkeypatch.setattr(
        signals.forecast, "forecast_with_intervals", lambda *args, **kw: _forecast(115, 100, 120)
    )
    assert fn(monthly, cfg).expected_return != original.expected_return


def test_unavailable_signal_is_not_cached(monthly, cfg, monkeypatch):
    signals.clear_signal_cache()
    calls = []

    def predict(*args, **kwargs):
        calls.append(1)
        result = _forecast(110, 100, 120)
        if len(calls) == 1:
            result.intervals = {}
        return result

    monkeypatch.setattr(signals.forecast, "forecast_with_intervals", predict)
    fn = signals.make_signal_fn(cfg)
    with pytest.raises(signals.UnavailableSignalError):
        fn(monthly, cfg)
    assert fn(monthly, cfg).uncertainty > 0
    assert len(calls) == 2


# --- Opt-in settings: σ calibration and the mean expected return ------------------
def _walk(n: int, seed: int, scale: float = 0.06) -> pd.Series:
    """A geometric random walk on consecutive month-ends."""
    steps = np.random.default_rng(seed).normal(0.004, scale, n)
    return pd.Series(
        100 * np.exp(np.cumsum(steps)), index=pd.date_range("2015-01-31", periods=n, freq="ME")
    )


def _stub_forecaster(calls=None, *, sigma=None, drift=None, no_band_at=()):
    """A cheap stand-in for the model whose forecast depends only on the history given.

    By default both the drift and the claimed σ vary with the history length, so a
    forecast scored against the wrong month gives a different answer.
    """

    def predict(history, settings, horizon):
        n = len(history)
        if calls is not None:
            calls.append(history)
        last = float(history.iloc[-1])
        point = last * (1.0 + (0.001 * (n % 5) if drift is None else drift))
        half = (0.05 + 0.004 * (n % 7) if sigma is None else sigma) * signals._Z80 * last
        idx = pd.date_range(history.index[-1], periods=2, freq="ME")[1:]
        band = {80: (pd.Series([point - half], index=idx), pd.Series([point + half], index=idx))}
        return ForecastResult(
            point=pd.Series([point], index=idx), intervals={} if n in no_band_at else band
        )

    return predict


@pytest.fixture
def stub(monkeypatch):
    """Install a stub forecaster on a clean cache; returns the histories it was shown."""
    signals.clear_signal_cache()

    def install(**kwargs):
        calls: list[pd.Series] = []
        monkeypatch.setattr(
            signals.forecast, "forecast_with_intervals", _stub_forecaster(calls, **kwargs)
        )
        return calls

    yield install
    signals.clear_signal_cache()


def _rms_by_hand(prices: pd.Series, cfg, fn, first: int | None = None) -> float:
    """RMS of standardized one-step errors, written out independently of the module.

    The forecast made from the first ``j`` prices is scored on price ``j`` (0-based):
    the month after the last one it saw.
    """
    first = signals.config.MIN_MONTHS_FOR_ANY_FIT if first is None else first
    ratios = []
    for j in range(first, len(prices)):
        made = fn(prices.iloc[:j], cfg)
        realized = prices.iloc[j] / prices.iloc[j - 1] - 1.0
        ratios.append((realized - made.expected_return) / made.uncertainty)
    return float(np.sqrt(np.mean(np.square(ratios))))


def test_default_settings_reproduce_the_legacy_signal_exactly(monthly, cfg):
    """The published study's signal: median return, σ straight from the 80% band."""
    signals.clear_signal_cache()
    assert (cfg.calibrate_sigma, cfg.return_estimate) == (False, "median")
    sig = signals.make_signal_fn(cfg)(monthly, cfg)
    fc = signals.forecast.forecast_with_intervals(monthly, cfg, horizon=1)
    last = float(monthly.iloc[-1])
    lower, upper = fc.intervals[80]
    half_width = (float(upper.iloc[0]) - float(lower.iloc[0])) / 2.0
    # Exact equality, not approx: the default path must not touch these numbers.
    assert sig.expected_return == float(fc.point.iloc[0]) / last - 1.0
    assert sig.uncertainty == (half_width / signals._Z80) / last


def test_default_settings_fit_only_the_supplied_history(monthly, cfg, monkeypatch):
    signals.clear_signal_cache()
    real = signals.forecast.forecast_with_intervals
    fitted = []

    def spy(history, settings, horizon):
        fitted.append(len(history))
        return real(history, settings, horizon)

    monkeypatch.setattr(signals.forecast, "forecast_with_intervals", spy)
    signals.make_signal_fn(cfg)(monthly, cfg)
    assert fitted == [len(monthly)]
    signals.clear_signal_cache()


@pytest.mark.parametrize("method", ["vol", "kelly"])
def test_default_simulation_matches_the_legacy_signal_exactly(monthly, cfg, method):
    """End to end: default weights and equity are those of the pre-setting signal."""
    from stockpredictor import sizing, strategy
    from stockpredictor.portfolio import simulate

    def legacy_signal(history, settings):
        fc = signals.forecast.forecast_with_intervals(history, settings, horizon=1)
        last = float(history.iloc[-1])
        lower, upper = fc.intervals[80]
        sigma = ((float(upper.iloc[0]) - float(lower.iloc[0])) / 2.0 / signals._Z80) / last
        return Signal(
            expected_return=float(fc.point.iloc[0]) / last - 1.0,
            uncertainty=max(sigma, signals._MIN_SIGMA),
            confidence=0.0,
            as_of=history.index[-1],
        )

    signals.clear_signal_cache()
    cfg = replace(cfg, sizing_method=method)
    series = monthly.iloc[:40]  # spans the switch to the seasonal fit at 24 months
    expected = simulate(
        series, strategy.make_weight_fn(legacy_signal, sizing_fn=sizing.size_position), cfg
    )
    actual = simulate(series, strategy.build_weight_fn(cfg), cfg)
    assert (expected.weights > 0).any()  # the comparison is not vacuous
    pd.testing.assert_series_equal(actual.weights, expected.weights, check_exact=True)
    pd.testing.assert_series_equal(actual.equity, expected.equity, check_exact=True)


def test_explicit_default_arguments_change_nothing():
    fc = _forecast(point0=110.0, lo80=105.0, hi80=115.0)
    assert signal_from_forecast(
        fc, 100.0, sigma_scale=1.0, return_estimate="median"
    ) == signal_from_forecast(fc, 100.0)


def test_calibrated_sigma_is_model_sigma_times_rms_of_past_standardized_errors(cfg, stub):
    stub()
    prices = _walk(40, seed=3)
    fn = signals.make_signal_fn(cfg)
    plain = fn(prices, cfg)
    calibrated = fn(prices, replace(cfg, calibrate_sigma=True))
    scale = _rms_by_hand(prices, cfg, fn)
    assert scale != pytest.approx(1.0, abs=0.05)  # the stub is miscalibrated on purpose
    assert calibrated.uncertainty == pytest.approx(plain.uncertainty * scale, rel=1e-12)
    assert calibrated.expected_return == plain.expected_return  # σ only
    assert calibrated.as_of == prices.index[-1]


def test_calibration_waits_for_enough_scored_forecasts(cfg, stub):
    stub()
    fn = signals.make_signal_fn(cfg)
    calibrated = replace(cfg, calibrate_sigma=True)
    first = signals.config.MIN_MONTHS_FOR_ANY_FIT
    needed = signals.config.SIGMA_CALIBRATION_MIN_ERRORS
    too_few = _walk(first + needed - 1, seed=5)  # 11 forecasts can be scored
    assert fn(too_few, calibrated).uncertainty == fn(too_few, cfg).uncertainty
    enough = _walk(first + needed, seed=5)  # 12
    assert fn(enough, calibrated).uncertainty == pytest.approx(
        fn(enough, cfg).uncertainty * _rms_by_hand(enough, cfg, fn), rel=1e-12
    )
    assert fn(enough, calibrated).uncertainty != fn(enough, cfg).uncertainty


def test_calibration_uses_only_the_most_recent_window(cfg, stub, monkeypatch):
    monkeypatch.setattr(signals.config, "SIGMA_CALIBRATION_WINDOW", 12)
    calls = stub(sigma=0.05, drift=0.0)
    wild = _walk(30, seed=7, scale=0.30)  # huge early errors that the window forgets
    calm = _walk(13, seed=8, scale=0.01)
    tail = wild.iloc[-1] * calm / calm.iloc[0]
    prices = pd.Series(
        np.concatenate([wild.to_numpy(), tail.to_numpy()[1:]]),
        index=pd.date_range("2015-01-31", periods=42, freq="ME"),
    )
    fn = signals.make_signal_fn(cfg)
    calibrated = fn(prices, replace(cfg, calibrate_sigma=True))
    returns = prices.pct_change().to_numpy()
    assert calibrated.uncertainty == pytest.approx(np.sqrt(np.mean(returns[-12:] ** 2)), rel=1e-9)
    assert calibrated.uncertainty < 0.05  # the calm window, not the wild history
    # The history itself, plus the twelve prefixes whose forecasts were scored.
    assert sorted(len(history) for history in calls) == list(range(30, 43))


def test_calibration_scores_each_forecast_on_data_inside_the_history(cfg, stub):
    """No fit sees a price after the rebalance date, and none is scored on one."""
    calls = stub()
    prices = _walk(60, seed=11)
    history = prices.iloc[:45]
    fn = signals.make_signal_fn(cfg)
    fn(history, replace(cfg, calibrate_sigma=True))
    assert max(len(shown) for shown in calls) == len(history)
    for shown in calls:
        pd.testing.assert_series_equal(shown, history.iloc[: len(shown)])
    # The newest price is used, as the outcome of the forecast made a month earlier...
    moved = history.copy()
    moved.iloc[-1] *= 1.5
    assert fn(moved, replace(cfg, calibrate_sigma=True)).uncertainty != pytest.approx(
        fn(history, replace(cfg, calibrate_sigma=True)).uncertainty, rel=1e-3
    )
    # ...and whatever happens afterwards changes nothing about this date's signal.
    signals.clear_signal_cache()
    crashed = prices.copy()
    crashed.iloc[45:] *= 0.2
    fn(crashed, replace(cfg, calibrate_sigma=True))  # warm the cache with another future
    assert fn(crashed.iloc[:45], replace(cfg, calibrate_sigma=True)) == fn(
        history, replace(cfg, calibrate_sigma=True)
    )


@pytest.mark.parametrize("method", ["vol", "kelly"])
def test_calibrated_weights_never_depend_on_later_prices(cfg, stub, method):
    """Walk-forward tripwire: change the future, and every earlier weight must stay put."""
    from stockpredictor import strategy
    from stockpredictor.portfolio import simulate

    stub(drift=0.02)
    cfg = replace(cfg, sizing_method=method, calibrate_sigma=True, return_estimate="mean")
    original = _walk(80, seed=13)
    altered = original.copy()
    cut = 50
    altered.iloc[cut:] = original.iloc[cut:] * np.linspace(1.3, 0.4, 80 - cut)
    first = simulate(original, strategy.build_weight_fn(cfg), cfg)
    second = simulate(altered, strategy.build_weight_fn(cfg), cfg)  # shares the warm cache
    shared = first.weights.index < original.index[cut]
    assert shared.sum() > 30 and (first.weights[shared] > 0).any()
    pd.testing.assert_series_equal(first.weights[shared], second.weights[shared], check_exact=True)
    assert not first.weights[~shared].equals(second.weights[~shared])  # the test has power
    signals.clear_signal_cache()
    cold = simulate(altered, strategy.build_weight_fn(cfg), cfg)
    pd.testing.assert_series_equal(cold.weights, second.weights, check_exact=True)


def test_real_forecast_calibration_is_point_in_time(monthly, cfg):
    """The same tripwire through the real Holt-Winters fit, not a stub."""
    from stockpredictor import strategy
    from stockpredictor.portfolio import simulate

    signals.clear_signal_cache()
    cfg = replace(cfg, calibrate_sigma=True, return_estimate="mean", sizing_method="kelly")
    original = monthly.iloc[:34]
    altered = original.copy()
    altered.iloc[26:] *= 0.6
    first = simulate(original, strategy.build_weight_fn(cfg), cfg)
    second = simulate(altered, strategy.build_weight_fn(cfg), cfg)
    shared = first.weights.index < original.index[26]
    assert (first.weights[shared] > 0).any()
    pd.testing.assert_series_equal(first.weights[shared], second.weights[shared], check_exact=True)
    # Calibration was live (12 scored forecasts by month 18) and changed the sizing.
    uncalibrated = replace(cfg, calibrate_sigma=False)
    plain = simulate(original, strategy.build_weight_fn(uncalibrated), uncalibrated)
    assert not plain.weights.equals(first.weights)


def test_calibrated_signal_is_the_same_cold_or_after_a_walk_forward(cfg, stub):
    stub()
    prices = _walk(50, seed=17)
    calibrated = replace(cfg, calibrate_sigma=True)
    fn = signals.make_signal_fn(cfg)
    walked = [fn(prices.iloc[:n], calibrated) for n in range(7, len(prices) + 1)]
    signals.clear_signal_cache()
    assert fn(prices, calibrated) == walked[-1]
    assert fn(prices.iloc[:30], calibrated) == walked[30 - 7]


def test_walk_forward_calibration_reuses_earlier_fits(cfg, stub):
    """Prefix fingerprints match the keys earlier rebalances cached, so nothing is refit."""
    calls = stub()
    prices = _walk(40, seed=19)
    fn = signals.make_signal_fn(cfg)
    for n in range(7, len(prices) + 1):  # the default walk-forward caches every prefix
        fn(prices.iloc[:n], cfg)
    assert len(calls) == 34
    for n in range(7, len(prices) + 1):
        fn(prices.iloc[:n], replace(cfg, calibrate_sigma=True))
    # Only the six-month prefix is new: the simulator never rebalances on it.
    assert [len(history) for history in calls[34:]] == [6]


def test_a_forecast_without_a_band_is_left_out_of_the_calibration(cfg, stub):
    stub(no_band_at={10})
    first = signals.config.MIN_MONTHS_FOR_ANY_FIT
    prices = _walk(first + 13, seed=23)  # 13 forecasts, one of them unusable
    fn = signals.make_signal_fn(cfg)
    ratios = []
    for j in range(first, len(prices)):
        if j == 10:
            continue
        made = fn(prices.iloc[:j], cfg)
        ratios.append(
            (prices.iloc[j] / prices.iloc[j - 1] - 1.0 - made.expected_return) / made.uncertainty
        )
    calibrated = fn(prices, replace(cfg, calibrate_sigma=True))
    assert calibrated.uncertainty == pytest.approx(
        fn(prices, cfg).uncertainty * np.sqrt(np.mean(np.square(ratios))), rel=1e-12
    )
    # With that one missing the shorter history has 11 usable forecasts: unscaled.
    shorter = prices.iloc[:-1]
    assert (
        fn(shorter, replace(cfg, calibrate_sigma=True)).uncertainty == fn(shorter, cfg).uncertainty
    )


def _lognormal_forecast(median: float, log_sigma: float) -> ForecastResult:
    """Exactly what a log-space fit produces: quantiles symmetric in log price."""
    return _forecast(
        median,
        median * np.exp(-signals._Z80 * log_sigma),
        median * np.exp(signals._Z80 * log_sigma),
    )


def test_mean_return_is_the_lognormal_mean():
    fc = _lognormal_forecast(median=110.0, log_sigma=0.07)
    median = signal_from_forecast(fc, last_price=100.0)
    mean = signal_from_forecast(fc, last_price=100.0, return_estimate="mean")
    assert median.expected_return == pytest.approx(0.10)
    assert mean.expected_return == pytest.approx(1.10 * np.exp(0.07**2 / 2) - 1.0, rel=1e-12)
    # About σ²/2 above the median: 0.25% a month at 7% monthly volatility.
    assert mean.expected_return - median.expected_return == pytest.approx(0.07**2 / 2, rel=0.11)
    assert mean.uncertainty == median.uncertainty  # μ only


def test_mean_return_matches_the_average_of_simulated_outcomes():
    """The check the name promises: average simple return of log-normal draws."""
    log_sigma, median, last = 0.07, 101.0, 100.0
    draws = median * np.exp(np.random.default_rng(29).normal(0.0, log_sigma, 400_000))
    realized = draws / last - 1.0
    tolerance = 4 * realized.std() / np.sqrt(len(realized))
    fc = _lognormal_forecast(median, log_sigma)
    mean = signal_from_forecast(fc, last, return_estimate="mean").expected_return
    assert abs(realized.mean() - mean) < tolerance
    # The median is not the average outcome, by far more than sampling noise.
    assert realized.mean() - signal_from_forecast(fc, last).expected_return > 4 * tolerance


def test_mean_return_uses_the_calibrated_sigma():
    fc = _lognormal_forecast(median=100.0, log_sigma=0.07)
    plain = signal_from_forecast(fc, 100.0)
    scaled = signal_from_forecast(fc, 100.0, sigma_scale=2.0, return_estimate="mean")
    assert scaled.uncertainty == pytest.approx(2.0 * plain.uncertainty)
    assert scaled.expected_return == pytest.approx(np.exp((2 * 0.07) ** 2 / 2) - 1.0, rel=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"return_estimate": "mode"},
        {"sigma_scale": -1.0},
        {"sigma_scale": float("nan")},
        {"sigma_scale": float("inf")},
    ],
)
def test_invalid_signal_settings_are_rejected(kwargs):
    fc = _forecast(point0=110.0, lo80=105.0, hi80=115.0)
    with pytest.raises(ValueError, match="return_estimate|sigma_scale"):
        signal_from_forecast(fc, 100.0, **kwargs)


def test_settings_that_overflow_make_the_signal_unavailable():
    """A non-finite σ or μ targets cash downstream instead of crashing the run."""
    wide = _forecast(point0=110.0, lo80=1.0, hi80=1000.0)  # σ of about 3.9
    with pytest.raises(signals.UnavailableSignalError, match="not finite"):
        signal_from_forecast(wide, 100.0, sigma_scale=1e308)
    absurd = _forecast(point0=1.0, lo80=1e-300, hi80=1e300)
    with pytest.raises(signals.UnavailableSignalError, match="not finite"):
        signal_from_forecast(absurd, 1.0, return_estimate="mean")
    assert signal_from_forecast(absurd, 1.0).expected_return == 0.0  # the default still works


def test_signal_cache_separates_the_signal_settings(cfg, stub):
    calls = stub()
    prices = _walk(40, seed=31)
    fn = signals.make_signal_fn(cfg)
    default = fn(prices, cfg)
    assert len(calls) == 1
    mean = fn(prices, replace(cfg, return_estimate="mean"))
    assert len(calls) == 1  # same model fit, a different signal
    assert mean.expected_return > default.expected_return
    assert mean.uncertainty == default.uncertainty
    calibrated = fn(prices, replace(cfg, calibrate_sigma=True))
    assert len(calls) == 1 + 34  # the earlier one-step forecasts it scores
    assert calibrated.uncertainty != default.uncertainty
    assert calibrated.expected_return == default.expected_return
    both = fn(prices, replace(cfg, calibrate_sigma=True, return_estimate="mean"))
    assert both.uncertainty == calibrated.uncertainty
    assert both.expected_return not in (default.expected_return, mean.expected_return)
    # Each setting is served its own value again, with no further fitting.
    assert fn(prices, cfg) == default
    assert fn(prices, replace(cfg, return_estimate="mean")) == mean
    assert fn(prices, replace(cfg, calibrate_sigma=True)) == calibrated
    assert fn(prices, replace(cfg, sizing_method="kelly", calibrate_sigma=True)) == calibrated
    assert len(calls) == 35
    whole = signals._fingerprint(prices)
    assert len([key for key in signals._SIGNAL_CACHE if key[0] == whole]) == 4


def test_changing_the_calibration_window_is_a_different_cache_entry(cfg, stub, monkeypatch):
    stub()
    prices = _walk(60, seed=37)
    fn = signals.make_signal_fn(cfg)
    wide = fn(prices, replace(cfg, calibrate_sigma=True))
    monkeypatch.setattr(signals.config, "SIGMA_CALIBRATION_WINDOW", 12)
    assert fn(prices, replace(cfg, calibrate_sigma=True)).uncertainty != wide.uncertainty
