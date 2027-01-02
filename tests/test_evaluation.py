"""Tests for equity-curve metrics and the plain-language scorecard."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from stockpredictor import config, evaluation, portfolio


def _curve(values) -> pd.Series:
    idx = pd.date_range("2015-01-31", periods=len(values), freq="ME")
    return pd.Series([float(v) for v in values], index=idx)


def test_total_return_and_cagr_on_known_curve():
    # 24 months, exactly doubling -> total return 1.0; CAGR over 2 years = sqrt(2)-1.
    eq = _curve(np.linspace(1.0, 2.0, 25))
    m = evaluation.equity_metrics(eq, rf_annual=0.0)
    assert m.total_return == pytest.approx(1.0)
    assert m.cagr == pytest.approx(math.sqrt(2.0) - 1.0, rel=1e-3)
    assert m.n_periods == 24


def test_max_drawdown_is_worst_peak_to_trough():
    eq = _curve([1.0, 1.5, 0.75, 1.2])  # peak 1.5 -> trough 0.75 = -50%
    m = evaluation.equity_metrics(eq, rf_annual=0.0)
    assert m.max_drawdown == pytest.approx(-0.5)


def test_hit_rate_counts_positive_periods():
    eq = _curve([1.0, 1.1, 1.0, 1.2, 1.25])  # up, down, up, up -> 3/4
    m = evaluation.equity_metrics(eq, rf_annual=0.0)
    assert m.hit_rate == pytest.approx(0.75)


def test_constant_growth_has_no_volatility_and_so_no_sharpe():
    eq = _curve([1.0 * (1.02**k) for k in range(13)])  # +2%/mo, up to rounding
    m = evaluation.equity_metrics(eq, rf_annual=0.0)
    assert m.ann_volatility == 0.0
    assert math.isnan(m.sharpe)
    assert math.isnan(m.sortino)


@pytest.mark.parametrize("n_months", range(20, 140, 7))
def test_all_cash_strategy_ties_the_risk_free_rate(n_months):
    # Cash compounds at the risk-free rate, give or take ~1e-16 a month. Dividing that
    # noise by itself used to report a Sharpe, and could even "beat" the risk-free rate.
    idx = pd.date_range("2010-01-31", periods=n_months, freq="ME")
    falling = pd.Series(np.linspace(100.0, 50.0, n_months), index=idx)
    cfg = config.AppConfig(rf_annual=0.04)
    sim = portfolio.simulate(falling, portfolio.fixed_weight_fn(0.0), cfg)
    card = evaluation.build_scorecard(
        sim.equity, sim.benchmark_bh, sim.benchmark_rf, sim.trades["turnover"], rf_annual=0.04
    )
    assert card.strategy.ann_volatility == 0.0
    assert math.isnan(card.strategy.sharpe)
    assert math.isnan(card.strategy.sortino)
    assert card.beat_risk_free is False
    assert card.beat_buy_and_hold is True  # a real difference still counts
    text = evaluation.format_scorecard(card)
    assert "Sharpe n/a" in text
    assert "excess Sharpe: n/a" in text


def test_metrics_nan_safe_on_degenerate_curve():
    m = evaluation.equity_metrics(_curve([1.0]), rf_annual=0.04)
    assert math.isnan(m.cagr)
    assert m.n_periods == 0


def test_scorecard_yes_when_strategy_dominates():
    strat = _curve(np.linspace(1.0, 2.0, 25))  # doubles
    bh = _curve(np.linspace(1.0, 1.2, 25))  # +20%
    rf = _curve([1.0 * (1.001**k) for k in range(25)])
    turnover = pd.Series([0.1] * 24)
    card = evaluation.build_scorecard(strat, bh, rf, turnover, rf_annual=0.0)
    assert card.beat_buy_and_hold is True
    assert card.beat_risk_free is True
    assert card.excess_cagr_vs_bh > 0
    assert card.skill_vs_bh > 1.0  # ended richer than BH


def test_scorecard_no_when_strategy_lags():
    strat = _curve(np.linspace(1.0, 1.05, 25))  # +5%
    bh = _curve(np.linspace(1.0, 2.0, 25))  # doubles
    rf = _curve(np.linspace(1.0, 1.5, 25))
    turnover = pd.Series([0.2] * 24)
    card = evaluation.build_scorecard(strat, bh, rf, turnover, rf_annual=0.0)
    assert card.beat_buy_and_hold is False
    assert card.beat_risk_free is False
    assert card.skill_vs_bh < 1.0


def test_annualized_turnover():
    # 24 months = 2 years; total turnover 6.0 -> 3.0x per year.
    strat = _curve(np.linspace(1.0, 1.1, 25))
    bh = _curve(np.linspace(1.0, 1.1, 25))
    rf = _curve([1.0] * 25)
    turnover = pd.Series([0.25] * 24)  # sum 6.0
    card = evaluation.build_scorecard(strat, bh, rf, turnover, rf_annual=0.0)
    assert card.turnover_annual == pytest.approx(3.0)


def test_format_scorecard_contains_verdict_warning_and_disclaimer():
    strat = _curve(np.linspace(1.0, 1.05, 25))
    bh = _curve(np.linspace(1.0, 2.0, 25))
    rf = _curve(np.linspace(1.0, 1.1, 25))
    card = evaluation.build_scorecard(strat, bh, rf, pd.Series([0.1] * 24), rf_annual=0.0)
    text = evaluation.format_scorecard(card, ticker="AAPL", variants_tried=4, holdout=card)
    assert "SCORECARD — AAPL" in text
    assert "Beat buy-and-hold?   NO" in text
    assert "Variants tried:      4" in text
    assert "likely overfit" in text
    assert "Final-period performance:" in text
    assert "not an untouched holdout" in text
    assert "touched once" not in text
    assert config.DISCLAIMER in text


def _scorecard_with_n(n_points: int) -> evaluation.Scorecard:
    strat = _curve(np.linspace(1.0, 1.2, n_points))
    bh = _curve(np.linspace(1.0, 1.3, n_points))
    rf = _curve(np.linspace(1.0, 1.05, n_points))
    return evaluation.build_scorecard(
        strat, bh, rf, pd.Series([0.1] * (n_points - 1)), rf_annual=0.0
    )


def test_small_sample_warning_appears_only_when_few_periods():
    short = _scorecard_with_n(6)  # 5 periods < 24
    long = _scorecard_with_n(40)  # 39 periods >= 24
    assert short.n_periods < config.MIN_RELIABLE_PERIODS
    assert "SMALL SAMPLE" in evaluation.format_scorecard(short)
    assert "SMALL SAMPLE" not in evaluation.format_scorecard(long)


def test_unknown_experiment_history_is_not_reported_as_one_variant():
    text = evaluation.format_scorecard(_scorecard_with_n(40), variants_tried=None)
    assert "Variants tried:      untracked" in text
