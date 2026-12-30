"""The offline forecast-evaluation script: fair origins, strict JSON, no network."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from scripts import evaluate_forecasts as study
from stockpredictor import config


def _write_prices(directory, name, seed=5, start="2021-01-01", end="2024-07-01"):
    days = pd.bdate_range(start, end, inclusive="left")
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, len(days))))
    path = directory / f"{name}.csv"
    pd.DataFrame({"Close": close}, index=days).to_csv(path, index_label="Date")
    return path


def _read_json(path):
    def reject_constant(value):
        pytest.fail(f"nonstandard JSON constant: {value}")

    return json.loads(path.read_text(), parse_constant=reject_constant)


@pytest.fixture
def prices_dir(tmp_path):
    directory = tmp_path / "prices"
    directory.mkdir()
    _write_prices(directory, "AAA")
    return directory


def test_scores_every_model_on_the_same_origins(prices_dir, tmp_path, capsys):
    out = tmp_path / "evaluation.json"
    status = study.main(
        [
            "--prices-dir",
            str(prices_dir),
            "--end",
            "2024-07-01",
            "--horizons",
            "1,3",
            "--min-history",
            "30",
            "--out",
            str(out),
        ]
    )
    assert status == 0
    report = _read_json(out)
    assert report["schema_version"] == 1
    assert report["attempted"] == 1 and report["failed"] == 0
    assert report["settings"]["horizons"] == [1, 3]
    assert report["code_version"].startswith("sha256:")
    (entry,) = report["results"]
    assert entry["ticker"] == "AAA" and entry["status"] == "ok"
    # 42 complete months (2021-01..2024-06), first origin at month 30.
    assert entry["monthly_observations"] == 42
    assert entry["origins"] == {"1": 12, "3": 10}
    assert entry["skipped_origins"] == 0
    assert set(entry["relative_to_naive"]) == set(study.MODELS)
    for horizon in ("1", "3"):
        assert entry["relative_to_naive"]["naive"][horizon] == 1.0
        for model in study.MODELS:
            assert entry["relative_to_naive"][model][horizon] > 0
    for model in study.INTERVAL_MODELS:
        coverage = entry["one_step_coverage"][model]
        assert coverage["points"] == 12
        assert 0.0 <= coverage["80"] <= coverage["95"] <= 1.0
    # The trading signal's band is scored on the same origins, with both σ.
    for model in study.INTERVAL_MODELS:
        by_sigma = entry["signal_band_coverage"][model]
        assert set(by_sigma) == {"model", "calibrated"}
        for cell in by_sigma.values():
            assert cell["points"] == 12
            assert 0.0 <= cell["80"] <= cell["95"] <= 1.0
        assert report["summary"]["signal_band_coverage_pooled"][model] == by_sigma
    assert report["settings"]["sigma_calibration_window"] == config.SIGMA_CALIBRATION_WINDOW
    assert report["summary"]["tickers_scored"] == 1
    assert report["summary"]["mean_of_ticker_ratios"]["naive"] == {"1": 1.0, "3": 1.0}
    printed = capsys.readouterr().out
    assert "relative to naive" in printed and "Not financial advice" in printed
    assert "calibrated σ" in printed and "model σ" in printed


def test_seasonal_variants_differ_only_once_seasonality_is_possible(prices_dir):
    monthly_cfg = config.AppConfig(sentiment_enabled=False, use_cache=False)
    days = pd.bdate_range("2021-01-01", "2024-07-01", inclusive="left")
    close = pd.read_csv(prices_dir / "AAA.csv")["Close"].to_numpy()
    monthly = pd.Series(close, index=days).resample("ME").last()
    result = study.evaluate_series(monthly, monthly_cfg, [1], min_history=30)
    errors = result["mean_abs_log_error"]
    # From month 30 on, "auto" is seasonal, so the two production fits must differ.
    assert errors["hw_seasonal_auto"]["1"] != errors["hw_seasonal_off"]["1"]
    # Below 24 months "auto" cannot be seasonal yet: the two are the same model.
    short = study.evaluate_series(monthly.iloc[:20], monthly_cfg, [1], min_history=12)
    short_errors = short["mean_abs_log_error"]
    assert short_errors["hw_seasonal_auto"]["1"] == short_errors["hw_seasonal_off"]["1"]


def test_signal_band_coverage_matches_the_signal_at_each_origin(prices_dir):
    """Each origin is scored with the signal built from prices up to that origin only."""
    from dataclasses import replace
    from statistics import NormalDist

    from stockpredictor import signals

    cfg = config.AppConfig(sentiment_enabled=False, use_cache=False)
    days = pd.bdate_range("2021-01-01", "2024-07-01", inclusive="left")
    close = pd.read_csv(prices_dir / "AAA.csv")["Close"].to_numpy()
    monthly = pd.Series(close, index=days).resample("ME").last()
    result = study.evaluate_series(monthly, cfg, [1], min_history=30)

    signal_fn = signals.make_signal_fn(cfg)
    z80 = NormalDist().inv_cdf(0.9)
    for label, calibrate in (("model", False), ("calibrated", True)):
        inside = []
        for i in range(29, len(monthly) - 1):
            made = signal_fn(monthly.iloc[: i + 1], replace(cfg, calibrate_sigma=calibrate))
            realized = monthly.iloc[i + 1] / monthly.iloc[i] - 1.0
            inside.append(abs(realized - made.expected_return) <= z80 * made.uncertainty)
        cell = result["signal_band_coverage"]["hw_seasonal_auto"][label]
        assert cell["points"] == len(inside) == 12
        assert cell["80"] == pytest.approx(np.mean(inside))
    # The existing model-band figures are untouched by the addition.
    assert result["one_step_coverage"]["hw_seasonal_auto"]["points"] == 12


def test_missing_and_short_snapshots_are_reported_not_hidden(prices_dir, tmp_path):
    _write_prices(prices_dir, "SHORT", start="2023-01-01", end="2024-07-01")
    out = tmp_path / "evaluation.json"
    status = study.main(
        [
            "--prices-dir",
            str(prices_dir),
            "--tickers",
            "AAA,SHORT,GONE",
            "--end",
            "2024-07-01",
            "--horizons",
            "1",
            "--min-history",
            "36",
            "--out",
            str(out),
        ]
    )
    assert status == 1
    report = _read_json(out)
    by_ticker = {entry["ticker"]: entry for entry in report["results"]}
    assert by_ticker["AAA"]["status"] == "ok"
    assert by_ticker["SHORT"]["status"] == "error"
    assert "complete months" in by_ticker["SHORT"]["error"]["message"]
    assert by_ticker["GONE"]["error"]["type"] == "FileNotFoundError"
    assert (report["attempted"], report["failed"]) == (3, 2)
    assert report["summary"]["tickers_scored"] == 1


def test_discovers_snapshots_and_never_overwrites_output(prices_dir, tmp_path):
    _write_prices(prices_dir, "bbb", seed=9)  # lower-case file name, ticker BBB
    existing = tmp_path / "evaluation.json"
    existing.write_text("previous results")
    common = ["--prices-dir", str(prices_dir), "--end", "2024-07-01", "--horizons", "1"]
    with pytest.raises(SystemExit) as exc:
        study.main([*common, "--min-history", "36", "--out", str(existing)])
    assert exc.value.code == 2
    assert existing.read_text() == "previous results"

    fresh = tmp_path / "fresh.json"
    assert study.main([*common, "--min-history", "36", "--out", str(fresh)]) == 0
    assert [entry["ticker"] for entry in _read_json(fresh)["results"]] == ["AAA", "BBB"]


@pytest.mark.parametrize(
    "extra",
    [["--horizons", "0"], ["--horizons", "x"], ["--min-history", "3"], ["--tickers", "AAA,AAA"]],
)
def test_invalid_arguments_exit_before_any_work(prices_dir, extra):
    with pytest.raises(SystemExit) as exc:
        study.main(["--prices-dir", str(prices_dir), *extra])
    assert exc.value.code == 2
