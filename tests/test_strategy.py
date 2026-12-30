"""Tests for the long-only threshold strategy and the signal→weight composition.

Includes the brief's zero-edge and known-edge synthetic checks: the strategy must
not manufacture an edge from noise, and must capture a real, lagged one.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockpredictor import config, strategy
from stockpredictor.portfolio import simulate, total_return
from stockpredictor.signals import Signal


def _signal(mu: float, confidence: float = 1.0, sigma: float = 0.05) -> Signal:
    return Signal(
        expected_return=mu,
        uncertainty=sigma,
        confidence=confidence,
        as_of=pd.Timestamp("2025-01-31"),
    )


def test_long_when_excess_return_positive():
    cfg = config.AppConfig()
    rf_period = config.periodic_rate(cfg.rf_annual)
    assert strategy.target_weight(_signal(rf_period + 0.05), cfg) == cfg.max_weight


def test_flat_when_no_excess_over_cash():
    cfg = config.AppConfig()
    rf_period = config.periodic_rate(cfg.rf_annual)
    assert strategy.target_weight(_signal(rf_period), cfg) == 0.0  # exactly rf -> no edge
    assert strategy.target_weight(_signal(-0.10), cfg) == 0.0  # bearish


def test_long_only_never_negative():
    cfg = config.AppConfig()
    for mu in (-0.5, -0.01, 0.0, 0.2):
        assert strategy.target_weight(_signal(mu), cfg) >= 0.0


def test_confidence_floor_gates_position():
    cfg = config.AppConfig(confidence_floor=0.5)
    bullish = _signal(0.05, confidence=0.2)  # would be long but confidence too low
    assert strategy.target_weight(bullish, cfg) == 0.0
    assert strategy.target_weight(_signal(0.05, confidence=0.9), cfg) == cfg.max_weight


def test_min_excess_return_raises_the_bar():
    cfg = config.AppConfig(min_excess_return=0.02)
    rf_period = config.periodic_rate(cfg.rf_annual)
    assert strategy.target_weight(_signal(rf_period + 0.01), cfg) == 0.0  # below the bar
    assert strategy.target_weight(_signal(rf_period + 0.03), cfg) == cfg.max_weight


def test_make_weight_fn_without_sizing_is_full_conviction():
    cfg = config.AppConfig()
    bullish = lambda _h, _c: _signal(0.05)  # noqa: E731
    bearish = lambda _h, _c: _signal(-0.05)  # noqa: E731
    hist = pd.Series([1.0, 2.0])
    assert strategy.make_weight_fn(bullish)(hist, cfg) == cfg.max_weight
    assert strategy.make_weight_fn(bearish)(hist, cfg) == 0.0


def test_make_weight_fn_applies_and_clips_sizing():
    cfg = config.AppConfig(max_weight=0.8)
    bullish = lambda _h, _c: _signal(0.05)  # noqa: E731
    hist = pd.Series([1.0, 2.0])
    # Sizing over the cap is clipped to max_weight; a gated-out signal stays 0.
    over = strategy.make_weight_fn(bullish, sizing_fn=lambda _s, _c: 5.0)
    half = strategy.make_weight_fn(bullish, sizing_fn=lambda _s, _c: 0.3)
    neg = strategy.make_weight_fn(bullish, sizing_fn=lambda _s, _c: -1.0)
    assert over(hist, cfg) == 0.8
    assert half(hist, cfg) == pytest.approx(0.3)
    assert neg(hist, cfg) == 0.0


def test_variant_id_is_deterministic_and_sensitive():
    a = strategy.variant_id(config.AppConfig())
    b = strategy.variant_id(config.AppConfig())
    c = strategy.variant_id(config.AppConfig(kelly_fraction=0.5))
    assert a == b
    assert a != c


@pytest.mark.parametrize(
    "change",
    [
        {"fixed_fee": 5.0},
        {"initial_capital": 50000.0},
        {"min_months_seasonal": 36},
        {"seasonal_periods": 6},
        {"seasonal": "off"},
        {"calibrate_sigma": True},
        {"return_estimate": "mean"},
        {"monthly_agg": "mean"},
        {"end": "2025-01-01"},
    ],
)
def test_variant_identity_covers_result_changing_configuration(change):
    cfg = config.AppConfig()
    assert strategy.variant_id(cfg) != strategy.variant_id(replace(cfg, **change))


def test_variant_config_records_the_signal_settings():
    settings = strategy.variant_config(config.AppConfig())
    assert settings["calibrate_sigma"] is False
    assert settings["return_estimate"] == "median"
    changed = strategy.variant_config(
        config.AppConfig(calibrate_sigma=True, return_estimate="mean")
    )
    assert (changed["calibrate_sigma"], changed["return_estimate"]) == (True, "mean")
    # The two settings are separate experiments, not one switch.
    ids = {
        strategy.variant_id(config.AppConfig(calibrate_sigma=c, return_estimate=r))
        for c in (False, True)
        for r in ("median", "mean")
    }
    assert len(ids) == 4


def test_variant_identity_includes_data_and_code_but_not_output_paths():
    cfg = config.AppConfig()
    base = strategy.variant_id(cfg, data_fingerprint="data-a", code_version="code-a")
    assert base != strategy.variant_id(cfg, data_fingerprint="data-b", code_version="code-a")
    assert base != strategy.variant_id(cfg, data_fingerprint="data-a", code_version="code-b")
    assert base == strategy.variant_id(
        replace(cfg, outdir="elsewhere"), data_fingerprint="data-a", code_version="code-a"
    )


@pytest.mark.parametrize("method", ["vol", "kelly"])
def test_unavailable_uncertainty_targets_cash(method, caplog):
    from stockpredictor.forecast import ForecastResult
    from stockpredictor.signals import signal_from_forecast

    cfg = config.AppConfig(sizing_method=method)
    history = pd.Series([100.0], index=pd.to_datetime(["2025-01-31"]))
    point = pd.Series([101.0], index=pd.to_datetime(["2025-02-28"]))
    fc = ForecastResult(point=point)
    fn = strategy.build_weight_fn(cfg, signal_fn=lambda _h, _c: signal_from_forecast(fc, 100.0))
    assert fn(history, cfg) == 0.0
    assert "uncertainty is unavailable" in caplog.text


def test_build_weight_fn_applies_cfg_sizing():
    """The assembled WeightFn runs gate → sizing: a bullish signal is sized < cap."""
    from stockpredictor import sizing

    cfg = config.AppConfig(sizing_method="vol", target_vol=0.10, max_weight=1.0)
    bullish = lambda _h, _c: _signal(0.05, sigma=0.10)  # noqa: E731
    wf = strategy.build_weight_fn(cfg, signal_fn=bullish)
    expected = sizing.size_position(_signal(0.05, sigma=0.10), cfg)
    assert wf(pd.Series([1.0, 2.0]), cfg) == pytest.approx(expected)
    assert 0.0 < expected < cfg.max_weight  # genuinely sized, not just the cap


def test_build_weight_fn_real_forecast_path_runs(monthly, cfg):
    """Default path (real forecast signal + cfg sizing) drives the simulator cleanly."""
    res = simulate(monthly, strategy.build_weight_fn(cfg), cfg)
    assert (res.weights >= 0.0).all()
    assert (res.weights <= cfg.max_weight + 1e-12).all()


def _band_forecaster(median_return: float, sigma: float):
    """A one-step forecast with a fixed median return and a log-normal 80% band."""
    from stockpredictor.forecast import ForecastResult
    from stockpredictor.signals import _Z80

    def predict(history, _settings, horizon):
        point = float(history.iloc[-1]) * (1.0 + median_return)
        idx = pd.date_range(history.index[-1], periods=2, freq="ME")[1:]
        lower, upper = point * np.exp(-_Z80 * sigma), point * np.exp(_Z80 * sigma)
        return ForecastResult(
            point=pd.Series([point], index=idx),
            intervals={80: (pd.Series([lower], index=idx), pd.Series([upper], index=idx))},
        )

    return predict


@pytest.mark.parametrize("method", ["vol", "kelly"])
def test_mean_return_estimate_can_clear_the_cash_hurdle(method, monkeypatch):
    """A median just under cash is a mean above it once σ²/2 is counted."""
    from stockpredictor import signals

    signals.clear_signal_cache()
    cfg = config.AppConfig(sizing_method=method)
    rf_period = config.periodic_rate(cfg.rf_annual)
    sigma = 0.07  # the correction is about 0.25% a month, against a 0.33% hurdle
    monkeypatch.setattr(
        signals.forecast, "forecast_with_intervals", _band_forecaster(rf_period - 0.0005, sigma)
    )
    history = pd.Series(
        np.linspace(100.0, 110.0, 12), index=pd.date_range("2024-01-31", periods=12, freq="ME")
    )
    weight_fn = strategy.build_weight_fn(cfg)
    assert weight_fn(history, cfg) == 0.0  # median: no edge over cash, stay out
    mean_cfg = replace(cfg, return_estimate="mean")
    weight = weight_fn(history, mean_cfg)
    assert weight > 0.0
    if method == "kelly":
        excess = (1.0 + rf_period - 0.0005) * np.exp(sigma**2 / 2) - 1.0 - rf_period
        made = signals.make_signal_fn(cfg)(history, mean_cfg)
        assert weight == pytest.approx(cfg.kelly_fraction * excess / made.uncertainty**2)
    signals.clear_signal_cache()


def test_calibrated_sigma_shrinks_an_overconfident_position(monkeypatch):
    """A model that claims 2% monthly σ while missing by far more gets a smaller bet."""
    from stockpredictor import signals

    signals.clear_signal_cache()
    cfg = config.AppConfig(sizing_method="vol", target_vol=0.05)
    monkeypatch.setattr(signals.forecast, "forecast_with_intervals", _band_forecaster(0.02, 0.02))
    steps = np.random.default_rng(41).normal(0.0, 0.06, 40)
    history = pd.Series(
        100 * np.exp(np.cumsum(steps)), index=pd.date_range("2021-01-31", periods=40, freq="ME")
    )
    weight_fn = strategy.build_weight_fn(cfg)
    plain = weight_fn(history, cfg)
    calibrated = weight_fn(history, replace(cfg, calibrate_sigma=True))
    signal_fn = signals.make_signal_fn(cfg)
    scale = (
        signal_fn(history, replace(cfg, calibrate_sigma=True)).uncertainty
        / signal_fn(history, cfg).uncertainty
    )
    assert scale > 2.0  # realized errors were about three times the claimed σ
    assert 0.0 < calibrated < plain < cfg.max_weight
    assert calibrated == pytest.approx(plain / scale)
    signals.clear_signal_cache()


# --- Synthetic zero-edge / known-edge checks ---------------------------------
def _momentum_signal(history: pd.Series, _cfg: config.AppConfig) -> Signal:
    """Naive predictor: next return ≈ last observed return. Only works if returns
    are serially correlated; on i.i.d. data it is pure noise."""
    rets = history.pct_change().dropna()
    mu = float(rets.iloc[-1])
    sigma = max(float(rets.std()), 0.01)
    return Signal(expected_return=mu, uncertainty=sigma, confidence=1.0, as_of=history.index[-1])


def _ar1_prices(seed: int, phi: float, *, sigma: float = 0.05, drift: float = 0.0067, n: int = 160):
    """Geometric series whose returns follow AR(1): r_t = drift + φ·r_{t-1} + ε.

    ``drift`` (~8%/yr) makes buy-and-hold a *fair, strong* benchmark, so beating it
    requires real timing skill — not just parking in cash to dodge volatility drag.
    """
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, sigma, n)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = drift + phi * r[t - 1] + eps[t]
    idx = pd.date_range("2008-01-31", periods=n, freq="ME")
    return pd.Series(100.0 * np.exp(np.cumsum(r)), index=idx)


def _wins_vs_buy_and_hold(phi: float, seeds: range) -> int:
    cfg = config.AppConfig()
    weight_fn = strategy.make_weight_fn(_momentum_signal)
    wins = 0
    for s in seeds:
        res = simulate(_ar1_prices(s, phi), weight_fn, cfg)
        if total_return(res.equity) > total_return(res.benchmark_bh):
            wins += 1
    return wins


def test_zero_edge_does_not_reliably_beat_buy_and_hold():
    """No serial structure (φ=0): the momentum strategy must NOT reliably beat BH
    after costs. If it did, the harness would be flattering noise."""
    seeds = range(20)
    wins = _wins_vs_buy_and_hold(phi=0.0, seeds=seeds)
    assert wins < len(seeds) * 0.4  # a minority — no durable edge


def test_known_edge_is_captured():
    """A real, lagged predictability (φ=0.4): the strategy should capture it and
    beat BH in a strong majority of seeds. Guards against a sim/sizing bug that
    destroys genuine signal."""
    seeds = range(20)
    wins = _wins_vs_buy_and_hold(phi=0.4, seeds=seeds)
    assert wins >= len(seeds) * 0.75
