"""Offline smoke test for the CLI entry point."""

from __future__ import annotations

import logging
import os
import sys

import pytest

from stockpredictor import cli, config, data


def test_news_client_initialization_failure_keeps_key_out_of_logs(monkeypatch, caplog):
    import newsapi

    key = "private-constructor-canary"
    monkeypatch.setenv("NEWSAPI_KEY", key)

    def fail(**kwargs):
        raise RuntimeError(f"client initialization failed: {kwargs!r}")

    monkeypatch.setattr(newsapi, "NewsApiClient", fail)
    assert cli._make_news_client(logging.getLogger("stockpredictor.cli")) is None
    assert "continuing without news" in caplog.text.lower()
    for record in caplog.records:
        assert key not in record.getMessage()
        assert key not in repr(record.args)
        assert record.exc_info is None


def test_news_client_initialization_still_passes_the_configured_key(monkeypatch):
    from unittest.mock import Mock

    import newsapi

    key = "private-constructor-canary"
    monkeypatch.setenv("NEWSAPI_KEY", key)
    constructor = Mock()
    monkeypatch.setattr(newsapi, "NewsApiClient", constructor)
    assert (
        cli._make_news_client(logging.getLogger("stockpredictor.cli")) is constructor.return_value
    )
    constructor.assert_called_once_with(api_key=key)


def test_cli_runs_offline_without_newsapi(fake_downloader, tmp_path, monkeypatch):
    # No NEWSAPI_KEY -> news disabled; force the fake price downloader.
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)

    code = cli.main(
        [
            "--tickers",
            "NVDA,AAPL",
            "--start",
            "2015-01-01",
            "--end",
            "2024-12-31",
            "--outdir",
            str(tmp_path),
            "--no-backtest",
            "--db",
            str(tmp_path / "cli.db"),
        ]
    )
    assert code == 0
    # A date-stamped subdir with per-ticker outputs should exist.
    subdirs = [d for d in os.listdir(tmp_path) if os.path.isdir(tmp_path / d)]
    assert subdirs
    files = os.listdir(tmp_path / subdirs[0])
    assert any(f.endswith("_forecasts.png") for f in files)
    assert any(f.endswith("_metrics.json") for f in files)


def test_cli_simulate_writes_scorecard_and_artifacts(
    fake_downloader, tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)

    code = cli.main(
        [
            "--tickers",
            "NVDA",
            "--start",
            "2015-01-01",
            "--end",
            "2024-12-31",
            "--outdir",
            str(tmp_path),
            "--no-backtest",
            "--simulate",
            "--sizing",
            "vol",
            "--rf-rate",
            "0.04",
            "--db",
            str(tmp_path / "cli.db"),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "SCORECARD" in out
    assert ("Beat buy-and-hold?" in out) and ("Beat risk-free?" in out)
    assert "not financial advice" in out
    subdirs = [d for d in os.listdir(tmp_path) if os.path.isdir(tmp_path / d)]
    files = os.listdir(tmp_path / subdirs[0])
    assert any(f.endswith("_SIM_equity.png") for f in files)
    assert any(f.endswith("_SIM_metrics.json") for f in files)


def test_cli_finbert_without_extra_fails_before_any_ticker_work(tmp_path, monkeypatch):
    # News is available, so a scorer is needed — but the FinBERT extra is missing.
    monkeypatch.setattr(cli, "_make_news_client", lambda logger: object())
    monkeypatch.setitem(sys.modules, "transformers", None)

    def must_not_fetch(*args, **kwargs):
        raise AssertionError("price data fetched before the scorer was validated")

    monkeypatch.setattr(data, "_default_downloader", must_not_fetch)

    code = cli.main(
        [
            "--tickers",
            "NVDA,AAPL",
            "--start",
            "2015-01-01",
            "--end",
            "2024-12-31",
            "--sentiment-model",
            "finbert",
            "--outdir",
            str(tmp_path),
            "--db",
            str(tmp_path / "cli.db"),
        ]
    )
    assert code == 2


def _two_ticker_run(tmp_path, name, *extra):
    return [
        "--tickers",
        "NVDA,AAPL",
        "--start",
        "2015-01-01",
        "--end",
        "2024-12-31",
        "--outdir",
        str(tmp_path / name),
        "--db",
        str(tmp_path / f"{name}.db"),
        "--no-backtest",
        *extra,
    ]


def _ticker_output(tmp_path, name, filename):
    import json

    (dated,) = (tmp_path / name).iterdir()
    return json.loads((dated / filename).read_text())


def test_no_sentiment_makes_no_news_request(
    fake_downloader, fake_news_client, tmp_path, monkeypatch, caplog
):
    # A key is configured, so only the flag can be what keeps the news API untouched.
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("NEWSAPI_KEY", "configured-but-unused")
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)
    monkeypatch.setattr(cli.time, "sleep", lambda seconds: None)
    client = fake_news_client()
    built = []

    def make_client(logger):
        built.append(logger)
        return client

    monkeypatch.setattr(cli, "_make_news_client", make_client)

    # Control: without the flag the same setup does request news, once per ticker.
    assert cli.main(_two_ticker_run(tmp_path, "with-news")) == 0
    assert len(built) == 1 and len(client.calls) == 2
    assert _ticker_output(tmp_path, "with-news", "NVDA_news.json")

    caplog.clear()
    assert cli.main(_two_ticker_run(tmp_path, "tilt-off", "--no-sentiment")) == 0
    assert len(built) == 1 and len(client.calls) == 2  # nothing built, nothing requested
    assert _ticker_output(tmp_path, "tilt-off", "NVDA_news.json") == []
    metrics = _ticker_output(tmp_path, "tilt-off", "NVDA_metrics.json")
    assert metrics["configuration"]["sentiment_enabled"] is False
    assert metrics["sentiment"]["n_articles"] == 0
    assert metrics["sentiment_model"] is None
    assert metrics["adjusted"] == metrics["forecast"]
    assert "news is not fetched" in caplog.text
    # The missing-key warning is about a request this run was never going to make.
    assert "NEWSAPI_KEY" not in caplog.text


def test_no_sentiment_needs_neither_a_key_nor_a_scorer(
    fake_downloader, tmp_path, monkeypatch, caplog
):
    # No key, and a scorer whose extra is missing: with the tilt off neither matters.
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)
    args = _two_ticker_run(tmp_path, "tilt-off", "--no-sentiment", "--sentiment-model", "finbert")
    assert cli.main(args) == 0
    assert "NEWSAPI_KEY" not in caplog.text


@pytest.mark.parametrize(
    "extra", [["--commission-bps", "-1"], ["--holdout", "0"], ["--rf-rate", "nan"]]
)
def test_cli_rejects_invalid_settings_before_fetch(extra, tmp_path, monkeypatch):
    def must_not_fetch(*args, **kwargs):
        raise AssertionError("invalid configuration fetched prices")

    monkeypatch.setattr(data, "_default_downloader", must_not_fetch)
    assert (
        cli.main(
            [
                "--tickers",
                "AAPL",
                "--start",
                "2020-01-01",
                "--end",
                "2025-01-01",
                "--outdir",
                str(tmp_path),
                "--simulate",
                *extra,
            ]
        )
        == 2
    )
    assert not list(tmp_path.iterdir())


def test_requested_simulation_failure_fails_cli(fake_downloader, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(cli, "_make_news_client", lambda logger: None)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)

    def fail(*args, **kwargs):
        raise ValueError("insufficient simulation history")

    monkeypatch.setattr(cli.pipeline, "run_simulation", fail)
    assert (
        cli.main(
            [
                "--tickers",
                "AAPL",
                "--start",
                "2020-01-01",
                "--end",
                "2025-01-01",
                "--outdir",
                str(tmp_path),
                "--simulate",
                "--no-cache",
                "--no-backtest",
            ]
        )
        == 1
    )
    assert "insufficient simulation history" in caplog.text


def _summary_line(backtest, months=60):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pandas as pd

    result = SimpleNamespace(
        ticker="TEST",
        monthly=pd.Series([100.0] * months),
        forecast=SimpleNamespace(point=pd.Series([101.0]), intervals={}),
        sentiment=SimpleNamespace(label=lambda: "no news", effective=0.0, n_articles=0),
        backtest=backtest,
    )
    logger = Mock()
    cli._summarize(result, config.AppConfig(), logger)
    return logger.info.call_args_list[0].args[-1]


def _complete(mase):
    return {"mase": mase, "folds": 12.0, "attempted_folds": 12.0, "mase_folds": 12.0}


def test_summary_judges_the_model_against_the_best_baseline():
    # Holt-Winters beats seasonal-naive comfortably but loses to plain naive, which
    # is the usual picture for prices. The verdict must not hide behind the weaker one.
    line = _summary_line(
        {
            "holt_winters": _complete(0.70),
            "naive": _complete(0.65),
            "seasonal_naive": _complete(1.40),
            "drift": _complete(0.68),
        }
    )
    assert line == "WORSE than best baseline (naive, MASE 0.650)"


def test_summary_reports_a_win_only_over_every_baseline():
    line = _summary_line(
        {
            "holt_winters": _complete(0.60),
            "naive": _complete(0.65),
            "seasonal_naive": _complete(1.40),
            "drift": _complete(0.62),
        }
    )
    assert line == "beats best baseline (drift, MASE 0.620)"


def test_summary_says_how_much_history_a_verdict_needs():
    partial = {"mase": 0.6, "folds": 6.0, "attempted_folds": 6.0, "mase_folds": 3.0}
    backtest = {"holt_winters": partial, "naive": partial}
    assert _summary_line(backtest, months=48) == "no verdict: needs 49 months of prices, has 48"
    # Enough history, so the gap has another cause and must not be blamed on it.
    assert "incomplete fold coverage" in _summary_line(backtest, months=49)


def test_model_comparison_ranks_every_model_and_sets_incomplete_ones_apart():
    backtest = {
        "holt_winters": _complete(0.70),
        "naive": _complete(0.65),
        "seasonal_naive": _complete(1.40),
        "drift": _complete(0.68),
        "sarimax": _complete(0.66),
        # Lowest score, but only on the folds it survived: must not come first.
        "gbm": {"mase": 0.10, "folds": 9.0, "attempted_folds": 12.0, "mase_folds": 9.0},
    }
    assert cli._model_comparison(backtest) == (
        "naive 0.650, sarimax 0.660, drift 0.680, holt-winters 0.700, "
        "seasonal-naive 1.400, gbm not ranked (9 of 12 folds scored)"
    )


def test_model_comparison_is_silent_for_the_default_models():
    backtest = {name: _complete(0.7) for name in ("holt_winters", "naive", "drift")}
    assert cli._model_comparison(backtest) is None
    assert cli._model_comparison({}) is None  # --no-backtest


def test_compare_models_prints_the_extra_scores(fake_downloader, tmp_path, monkeypatch, caplog):
    from stockpredictor import forecast, models

    caplog.set_level(logging.INFO)
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)
    # A cheap stand-in for SARIMAX/GBM, whose fits are too slow for this check.
    monkeypatch.setattr(
        models,
        "extended_models",
        lambda cfg: {**forecast.default_models(cfg), "extra_model": forecast.naive_forecast},
    )
    args = ["--tickers", "NVDA", "--start", "2015-01-01", "--end", "2024-12-31"]
    args += ["--outdir", str(tmp_path), "--no-cache"]
    assert cli.main(args) == 0
    assert "backtest MASE by model" not in caplog.text
    assert cli.main([*args, "--compare-models"]) == 0
    line = next(m for m in caplog.messages if "backtest MASE by model" in m)
    assert "extra-model" in line and "holt-winters" in line


@pytest.mark.parametrize(
    ("flags", "warned"),
    [
        (["--sentiment-model", "finbert"], True),
        ([], False),  # VADER is the default, not something the user asked for
        (["--sentiment-model", "finbert", "--no-sentiment"], False),  # says so already
    ],
)
def test_requested_scorer_without_news_is_reported_as_unused(
    fake_downloader, tmp_path, monkeypatch, caplog, flags, warned
):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)
    args = ["--tickers", "NVDA", "--start", "2015-01-01", "--end", "2024-12-31"]
    args += ["--outdir", str(tmp_path), "--no-cache", "--no-backtest", *flags]
    assert cli.main(args) == 0
    assert ("--sentiment-model finbert has no effect" in caplog.text) is warned


def test_no_pause_between_tickers_when_nothing_was_downloaded(
    fake_downloader, tmp_path, monkeypatch
):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)
    pauses = []
    monkeypatch.setattr(cli.time, "sleep", pauses.append)
    args = [
        "--tickers",
        "NVDA,AAPL",
        "--start",
        "2015-01-01",
        "--end",
        "2024-12-31",
        "--outdir",
        str(tmp_path),
        "--no-backtest",
        "--db",
        str(tmp_path / "cli.db"),
    ]
    assert cli.main(args) == 0
    assert len(pauses) == 1  # first run downloads, so it stays polite to the provider
    pauses.clear()
    assert cli.main(args) == 0
    assert pauses == []  # both tickers came from the price cache, and there is no news


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], (False, "median")),
        (["--calibrate-sigma"], (True, "median")),
        (["--return-estimate", "mean"], (False, "mean")),
        (["--calibrate-sigma", "--return-estimate", "mean"], (True, "mean")),
        (["--no-calibrate-sigma", "--return-estimate", "median"], (False, "median")),
    ],
)
def test_signal_flags_reach_the_simulation(flags, expected, fake_downloader, tmp_path, monkeypatch):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)
    seen = []
    monkeypatch.setattr(
        cli, "_run_and_print_simulation", lambda _ticker, cfg, *_rest: seen.append(cfg)
    )
    args = ["--tickers", "NVDA", "--start", "2015-01-01", "--end", "2024-12-31"]
    args += ["--outdir", str(tmp_path), "--no-backtest", "--no-cache", "--simulate", *flags]
    assert cli.main(args) == 0
    (cfg,) = seen
    assert (cfg.calibrate_sigma, cfg.return_estimate) == expected


def test_unknown_return_estimate_is_rejected_by_the_parser():
    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["-t", "NVDA", "-s", "2015-01-01", "-e", "2024-12-31", "--return-estimate", "mode"]
        )
    assert exc.value.code == 2


def test_seasonal_flag_reaches_the_forecast(fake_downloader, tmp_path, monkeypatch):
    import json

    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    monkeypatch.setattr(data, "_default_downloader", fake_downloader)
    monkeypatch.setattr(cli.time, "sleep", lambda _seconds: None)
    seasonal_used = {}
    for mode in ("auto", "off"):
        out = tmp_path / mode
        code = cli.main(
            [
                "--tickers",
                "NVDA",
                "--start",
                "2015-01-01",
                "--end",
                "2024-12-31",
                "--outdir",
                str(out),
                "--no-backtest",
                "--no-cache",
                "--seasonal",
                mode,
            ]
        )
        assert code == 0
        (run_dir,) = [d for d in out.iterdir() if d.is_dir()]
        payload = json.loads((run_dir / "NVDA_metrics.json").read_text())
        assert payload["configuration"]["seasonal"] == mode
        seasonal_used[mode] = payload["seasonal_used"]
    assert seasonal_used == {"auto": True, "off": False}


def test_summary_never_compares_incomplete_folds(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import pandas as pd

    incomplete = {"mase": 0.1, "folds": 1.0, "attempted_folds": 4.0, "mase_folds": 1.0}
    complete = {"mase": 1.0, "folds": 4.0, "attempted_folds": 4.0, "mase_folds": 4.0}
    result = SimpleNamespace(
        ticker="TEST",
        monthly=pd.Series([100.0] * 60),  # enough history: the folds are the problem
        forecast=SimpleNamespace(point=pd.Series([101.0]), intervals={}),
        sentiment=SimpleNamespace(label=lambda: "no news", effective=0.0, n_articles=0),
        backtest={"holt_winters": incomplete, "seasonal_naive": complete},
    )
    logger = Mock()
    cli._summarize(result, config.AppConfig(), logger)
    assert "comparison unavailable" in logger.info.call_args_list[0].args[-1]


@pytest.mark.parametrize(
    ("tickers", "code", "ran", "summary"),
    [
        ("NVDA,NVDA, nvda", 0, ["NVDA"], "Done: 1 ok, 0 failed."),
        ("BRK.B,BRK-B", 0, ["BRK-B"], "Done: 1 ok, 0 failed."),  # one stock, two spellings
        ("NVDA,BAD/X", 1, ["NVDA"], "Done: 1 ok, 1 failed."),
    ],
)
def test_duplicate_and_invalid_tickers(
    fake_downloader, tmp_path, monkeypatch, caplog, tickers, code, ran, summary
):
    caplog.set_level("INFO")
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    downloaded = []

    def download(ticker, **kwargs):
        downloaded.append(ticker)
        return fake_downloader(ticker, **kwargs)

    monkeypatch.setattr(data, "_default_downloader", download)
    args = ["--tickers", tickers, "--start", "2015-01-01", "--end", "2024-12-31"]
    args += ["--outdir", str(tmp_path), "--no-cache", "--no-backtest"]
    assert cli.main(args) == code
    assert downloaded == ran
    assert summary in caplog.text
