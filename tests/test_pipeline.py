"""End-to-end pipeline tests with fully mocked network clients."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stockpredictor import pipeline


def test_run_ticker_without_news(cfg, fake_downloader):
    res = pipeline.run_ticker("NVDA", cfg, price_downloader=fake_downloader, news_client=None)
    assert len(res.forecast.point) == cfg.horizon
    assert res.sentiment.has_news is False
    # No news -> adjusted equals raw forecast.
    assert (res.adjusted.values == res.forecast.point.values).all()


def test_run_ticker_with_news_scores_and_tilts(cfg, fake_downloader, fake_news_client):
    res = pipeline.run_ticker(
        "NVDA", cfg, price_downloader=fake_downloader, news_client=fake_news_client()
    )
    assert res.sentiment.has_news is True
    assert all("sentiment" in a for a in res.articles)
    assert set(res.backtest) == {"holt_winters", "naive", "seasonal_naive", "drift"}


def test_persist_outputs_writes_files(cfg, fake_downloader, fake_news_client, tmp_path):
    res = pipeline.run_ticker(
        "NVDA", cfg, price_downloader=fake_downloader, news_client=fake_news_client()
    )
    paths = pipeline.persist_outputs(res, str(tmp_path), cfg)
    assert os.path.exists(paths["news"])
    assert os.path.exists(paths["metrics"])
    assert os.path.getsize(paths["plot"]) > 0
    payload = json.loads(Path(paths["metrics"]).read_text(encoding="utf-8"))
    assert set(payload["intervals"]) == {"80", "95"}
    assert "holt_winters" in payload["backtest"]


def test_html_charts_share_one_offline_plotly_bundle(cfg, fake_downloader, tmp_path):
    pytest.importorskip("plotly")
    res = pipeline.run_ticker("NVDA", cfg, price_downloader=fake_downloader, run_backtest=False)
    forecast_paths = pipeline.persist_outputs(res, str(tmp_path), cfg)
    report = pipeline.run_simulation("NVDA", cfg, monthly=res.monthly)
    sim_paths = pipeline.persist_simulation_outputs(report, str(tmp_path), cfg)
    bundle = tmp_path / "plotly.min.js"
    # Offline viewing still works: the library sits next to the charts...
    assert bundle.exists() and bundle.stat().st_size > 1_000_000
    for chart in (forecast_paths["html"], sim_paths["sim_html"]):
        # ...but each chart references it instead of embedding megabytes of its own.
        assert os.path.getsize(chart) < 500_000
        assert 'src="plotly.min.js"' in Path(chart).read_text(encoding="utf-8")


def test_run_ticker_records_which_scorer_ran(cfg, fake_downloader, fake_news_client):
    with_news = pipeline.run_ticker(
        "NVDA", cfg, price_downloader=fake_downloader, news_client=fake_news_client()
    )
    assert with_news.sentiment_model == "vader"

    no_news = pipeline.run_ticker("NVDA", cfg, price_downloader=fake_downloader)
    assert no_news.sentiment_model is None  # nothing was scored

    class Anonymous:
        def score(self, text: str) -> float:
            return 0.0

    injected = pipeline.run_ticker(
        "NVDA",
        cfg,
        price_downloader=fake_downloader,
        news_client=fake_news_client(),
        scorer=Anonymous(),
    )
    assert injected.sentiment_model is None  # unknown, so not guessed from cfg


def test_run_ticker_judges_agreement_by_the_scorers_own_limit(
    cfg, fake_downloader, fake_news_client
):
    # Nine good headlines and one bad, scored at FinBERT-like extremes.
    titles = [f"good {i}" for i in range(9)] + ["bad"]
    articles = [
        {"title": t, "url": t, "publishedAt": "2024-12-20T00:00:00Z", "source": {"name": "Reuters"}}
        for t in titles
    ]

    class Extreme:
        def score(self, text: str) -> float:
            return -0.9 if "bad" in text else 0.9

    class ExtremeWithLimit(Extreme):
        max_dispersion = 0.8

    def run(scorer):
        return pipeline.run_ticker(
            "NVDA",
            cfg,
            price_downloader=fake_downloader,
            news_client=fake_news_client([{"articles": articles}]),
            scorer=scorer,
            run_backtest=False,
        )

    default, own_limit = run(Extreme()), run(ExtremeWithLimit())
    assert default.sentiment.n_articles == own_limit.sentiment.n_articles == 10
    # A scorer that declares no limit gets the default, which zeroes this out.
    assert default.sentiment.confidence == 0.0
    assert (default.adjusted.values == default.forecast.point.values).all()
    # Its own limit lets the nine good headlines move the forecast up.
    assert own_limit.sentiment.effective > 0.1
    assert own_limit.adjusted.iloc[0] > own_limit.forecast.point.iloc[0]


def _downloader_with_months(months):
    start = pd.Timestamp("2020-01-01")
    days = pd.bdate_range(start, start + pd.DateOffset(months=months))
    prices = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.01, len(days))))
    frame = pd.DataFrame({"Close": prices}, index=days)
    return lambda *args, **kwargs: frame


@pytest.mark.parametrize(
    ("months", "phrase"),
    [
        (6, "about half the time"),
        (18, "about 70% of the time"),
        (35, "about 80% of the time"),
        (36, None),
    ],
)
def test_short_history_forecast_carries_a_warning(cfg, caplog, months, phrase):
    end = (pd.Timestamp("2020-01-01") + pd.DateOffset(months=months)).date().isoformat()
    cfg = replace(cfg, start="2020-01-01", end=end)
    res = pipeline.run_ticker(
        "NEWCO", cfg, price_downloader=_downloader_with_months(months), run_backtest=False
    )
    assert len(res.monthly) == months
    found = [w for w in res.warnings if "forecast is unreliable" in w]
    if phrase is None:
        assert found == []
        assert "unreliable" not in caplog.text
        return
    assert len(found) == 1
    assert found[0].startswith(f"only {months} months of prices") and phrase in found[0]
    assert found[0] in caplog.text  # the CLI shows log output, not ``warnings``
    assert found[0] in pipeline.metrics_payload(res)["data_quality_warnings"]


def test_short_series_metrics_are_strict_json(cfg):
    cfg = replace(cfg, start="2020-01-01", end="2020-07-01")
    frame = pd.DataFrame(
        {"Close": np.arange(100.0, 106.0)}, index=pd.date_range("2020-01-31", periods=6, freq="ME")
    )
    result = pipeline.run_ticker("TEST", cfg, price_downloader=lambda *a, **kw: frame)
    payload = pipeline.metrics_payload(result)
    json.dumps(payload, allow_nan=False)
    assert payload["backtest"]["holt_winters"]["mase"] is None
    assert payload["configuration"]["end"] == cfg.end
    assert payload["data_fingerprint"]
    assert payload["code_version"].startswith("sha256:")
