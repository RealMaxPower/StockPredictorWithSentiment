"""Offline dashboard interaction tests; optional with the app extra."""

import dataclasses
import datetime as dt
from unittest.mock import Mock

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import app  # noqa: E402
from stockpredictor import config, forecast, pipeline  # noqa: E402
from stockpredictor.sentiment import aggregate_sentiment  # noqa: E402
from stockpredictor.store import Store  # noqa: E402


@pytest.fixture
def dashboard(monkeypatch, tmp_path, fake_downloader):
    monkeypatch.delenv("NEWSAPI_KEY", raising=False)
    cfg = config.AppConfig(start="2020-01-01", end="2025-01-01", db_path=str(tmp_path / "app.db"))
    result = pipeline.run_ticker("AAPL", cfg, price_downloader=fake_downloader, run_backtest=False)
    fetch = Mock(return_value=(result, cfg))
    monkeypatch.setattr(app, "_run", fetch)
    app._simulate.clear()
    yield AppTest.from_string("import app\napp.main()", default_timeout=30), cfg, fetch
    app._simulate.clear()


def test_dashboard_keeps_results_when_settings_change(dashboard):
    at, _, fetch = dashboard
    at.run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 0
    at.button[0].click().run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 1
    at.slider[0].set_value(10).run()
    assert len(at.get("plotly_chart")) == 1
    assert fetch.call_count == 1
    at.button[0].click().run()
    assert fetch.call_count == 2


def test_dashboard_reports_no_key_when_neither_source_has_one(dashboard):
    at, _, fetch = dashboard
    at.run()
    assert any("NEWSAPI_KEY" in info.value for info in at.info)
    at.button[0].click().run()
    assert fetch.call_args.args[5] is False  # has_key


def test_dashboard_uses_key_from_streamlit_secrets(dashboard):
    # The fixture removes NEWSAPI_KEY from the environment, so the key exists only
    # in Streamlit secrets, the second source the README documents.
    at, _, fetch = dashboard
    at.secrets["NEWSAPI_KEY"] = "secrets-only-canary"
    at.run()
    assert not at.exception
    assert not any("NEWSAPI_KEY" in info.value for info in at.info)
    at.button[0].click().run()
    assert fetch.call_args.args[5] is True  # has_key: news is requested


def test_headline_dollar_amounts_are_not_rendered_as_math(dashboard):
    at, _, fetch = dashboard
    result, cfg = fetch.return_value
    result.articles = [
        {
            "title": "Apple hits $200 as Microsoft falls to $400",
            "source": "Wire",
            "url": "https://news.test/a",
            "sentiment": 0.4,
        }
    ]
    at.run().button[0].click().run()
    assert not at.exception
    headline = next(m.value for m in at.markdown if "Apple hits" in m.value)
    assert r"\$200" in headline and r"\$400" in headline


def _fold_summary(mase):
    return {"mase": mase, "folds": 12.0, "attempted_folds": 12.0, "mase_folds": 12.0}


@pytest.mark.parametrize(
    "model_mase, verdict, color",
    [
        # Better than seasonal-naive but worse than naive: the old headline said "beats".
        (0.80, "worse than naive (0.65)", "RED"),
        (0.60, "beats naive (0.65)", "GREEN"),
    ],
)
def test_backtest_verdict_names_the_best_baseline_in_a_matching_color(
    dashboard, model_mase, verdict, color
):
    from streamlit.proto.Metric_pb2 import Metric as MetricProto

    at, _, fetch = dashboard
    result, _ = fetch.return_value
    result.backtest = {
        "holt_winters": _fold_summary(model_mase),
        "naive": _fold_summary(0.65),
        "seasonal_naive": _fold_summary(1.40),
        "drift": _fold_summary(0.70),
    }
    at.run().button[0].click().run()
    assert not at.exception
    metric = next(m for m in at.metric if m.label == "Backtest MASE (vs best baseline)")
    assert metric.value == f"{model_mase:.2f}"
    assert metric.delta == verdict
    # Words carry no sign, so the color has to be set from the outcome itself.
    assert MetricProto.MetricColor.Name(metric.proto.color) == color
    assert MetricProto.MetricDirection.Name(metric.proto.direction) == "NONE"


def test_backtest_verdict_is_neutral_when_folds_are_incomplete(dashboard):
    from streamlit.proto.Metric_pb2 import Metric as MetricProto

    at, _, fetch = dashboard
    result, _ = fetch.return_value
    partial = {**_fold_summary(0.60), "folds": 11.0, "mase_folds": 11.0}
    result.backtest = {"holt_winters": partial, "naive": _fold_summary(0.65)}
    at.run().button[0].click().run()
    assert not at.exception
    metric = next(m for m in at.metric if m.label == "Backtest MASE (vs best baseline)")
    assert metric.delta == "comparison unavailable (incomplete folds)"
    assert MetricProto.MetricColor.Name(metric.proto.color) == "GRAY"


@pytest.mark.parametrize(
    ("scores", "label", "color", "direction"),
    [
        ([], "no news", "GRAY", "NONE"),  # "+0.00" used to earn a green up arrow
        ([0.02, 0.03], "neutral", "GRAY", "NONE"),
        ([0.6, 0.5], "positive", "GREEN", "UP"),
        ([-0.6, -0.5], "negative", "RED", "DOWN"),
    ],
)
def test_news_metric_only_signals_a_direction_the_news_has(
    dashboard, scores, label, color, direction
):
    from streamlit.proto.Metric_pb2 import Metric as MetricProto

    at, _, fetch = dashboard
    result, _ = fetch.return_value
    result.sentiment = aggregate_sentiment(scores)
    at.run().button[0].click().run()
    assert not at.exception
    metric = next(m for m in at.metric if m.label == "News sentiment")
    assert metric.value == label
    assert metric.delta.endswith(f"(n={len(scores)})")
    assert MetricProto.MetricColor.Name(metric.proto.color) == color
    assert MetricProto.MetricDirection.Name(metric.proto.direction) == direction


def _shorten(result, months):
    return dataclasses.replace(
        result, monthly=result.monthly.iloc[-months:], backtest={"holt_winters": {}, "naive": {}}
    )


def test_short_history_is_flagged_above_the_forecast(dashboard):
    at, cfg, fetch = dashboard
    result, _ = fetch.return_value
    note = forecast.short_history_warning(6)
    short = dataclasses.replace(_shorten(result, 6), warnings=[note, "another note"])
    fetch.return_value = (short, cfg)
    at.run().button[0].click().run()
    assert not at.exception
    shown = [w.value for w in at.warning]
    assert shown[0] == f"AAPL: {note}"  # Streamlit turns the leading ⚠ into an icon
    assert sum(note in w for w in shown) == 1  # not repeated among the data notes
    assert "Data-quality notes: another note" in shown
    metric = next(m for m in at.metric if m.label == "Backtest MASE (vs best baseline)")
    assert (metric.value, metric.delta) == ("n/a", "needs 49 months of prices, has 6")


def test_comparison_names_the_tickers_with_too_little_history(dashboard):
    at, cfg, fetch = dashboard
    result, _ = fetch.return_value
    answers = {"AAPL": (result, cfg), "NEWCO": (_shorten(result, 7), cfg)}
    fetch.side_effect = lambda ticker, *args: answers[ticker]
    at.run().text_input[0].set_value("AAPL,NEWCO").run()
    at.button[0].click().run()
    assert not at.exception
    (summary,) = [w.value for w in at.warning if "Too little price history" in w.value]
    assert "NEWCO (7 months)" in summary and "AAPL" not in summary


def test_old_dates_can_be_picked(dashboard):
    at, _, fetch = dashboard
    at.run()
    assert [str(box.min) for box in at.date_input] == ["1900-01-01"] * 2
    at.date_input[0].set_value(dt.date(1970, 1, 1))
    at.date_input[1].set_value(dt.date(1980, 1, 1)).run()
    at.button[0].click().run()
    assert not at.exception
    assert fetch.call_args.args[1:3] == ("1970-01-01", "1980-01-01")


def test_turnover_is_shown_without_a_good_or_bad_signal(dashboard):
    from streamlit.proto.Metric_pb2 import Metric as MetricProto

    at, _, _ = dashboard
    at.run().button[0].click().run()
    at.checkbox[1].check().run()
    assert not at.exception
    metric = next(m for m in at.metric if m.label == "Max drawdown")
    assert metric.delta.startswith("turnover ")
    assert MetricProto.MetricColor.Name(metric.proto.color) == "GRAY"
    assert MetricProto.MetricDirection.Name(metric.proto.direction) == "NONE"


def test_dashboard_simulation_cache_and_distinct_history(dashboard, monkeypatch):
    at, cfg, _ = dashboard
    compute = Mock(wraps=app.run_simulation)
    monkeypatch.setattr(app, "run_simulation", compute)
    at.run().button[0].click().run()
    at.checkbox[1].check().run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 2
    assert compute.call_count == 1
    at.slider[0].set_value(10).run()
    assert compute.call_count == 1
    with Store(cfg.db_path) as store:
        assert store.count_simulations("AAPL") == 1
        assert store.count_simulation_runs("AAPL") == 1
    at.selectbox[1].set_value("kelly").run()
    assert not at.exception
    assert compute.call_count == 2
    with Store(cfg.db_path) as store:
        assert store.count_simulations("AAPL") == 2


def test_dashboard_reload_logs_cached_execution_once(dashboard, monkeypatch):
    at, cfg, _ = dashboard
    compute = Mock(wraps=app.run_simulation)
    monkeypatch.setattr(app, "run_simulation", compute)
    at.run().button[0].click().run()
    at.checkbox[1].check().run()

    # A reload/new tab has fresh session state but shares st.cache_data.
    reloaded = AppTest.from_string("import app\napp.main()", default_timeout=30)
    reloaded.run().button[0].click().run()
    reloaded.checkbox[1].check().run()
    assert not reloaded.exception
    assert len(reloaded.get("plotly_chart")) == 2
    assert compute.call_count == 1
    with Store(cfg.db_path) as store:
        assert store.count_simulation_runs("AAPL") == 1
        assert store.count_simulations("AAPL") == 1

    # An expired/cleared cache really computes again and must add a new execution,
    # even though its parameters and results identify the same strategy variant.
    app._simulate.clear()
    reloaded.slider[0].set_value(10).run()
    assert not reloaded.exception
    assert compute.call_count == 2
    with Store(cfg.db_path) as store:
        assert store.count_simulation_runs("AAPL") == 2
        assert store.count_simulations("AAPL") == 1
        identities = store.conn.execute("SELECT execution_id FROM simulations").fetchall()
        assert all(row["execution_id"] for row in identities)
        assert identities[0]["execution_id"] != identities[1]["execution_id"]


def test_failed_ticker_stays_reported_until_the_next_run(dashboard):
    at, _, fetch = dashboard
    success = fetch.return_value
    fetch.side_effect = [success, ValueError("No data fetched")]
    at.run()
    at.text_input[0].set_value("AAPL,GONE").run()
    at.button[0].click().run()
    assert ["Could not run GONE: No data fetched"] == [error.value for error in at.error]
    at.slider[0].set_value(10).run()  # any widget change reruns the script
    assert ["Could not run GONE: No data fetched"] == [error.value for error in at.error]

    fetch.side_effect = None
    at.button[0].click().run()
    assert not at.error


def test_only_failures_stay_reported_too(dashboard):
    at, _, fetch = dashboard
    fetch.side_effect = ValueError("No data fetched")
    at.run()
    at.button[0].click().run()
    at.slider[0].set_value(10).run()
    assert "No data fetched" in at.error[0].value


def test_dashboard_surfaces_failed_forecast_without_exception(dashboard):
    at, _, fetch = dashboard
    fetch.side_effect = ValueError("No complete monthly prices")
    at.run().button[0].click().run()
    assert not at.exception
    assert "No complete monthly prices" in at.error[0].value
    assert len(at.get("plotly_chart")) == 0


@pytest.mark.parametrize("failed_method", ["save_simulation", "count_simulations"])
def test_dashboard_history_failure_remains_untracked(dashboard, monkeypatch, failed_method):
    at, cfg, _ = dashboard
    compute = Mock(wraps=app.run_simulation)
    monkeypatch.setattr(app, "run_simulation", compute)
    at.run().button[0].click().run()
    at.checkbox[1].check().run()
    with Store(cfg.db_path) as store:
        assert store.count_simulations("AAPL") == 1

    def fail(*args, **kwargs):
        raise OSError("database is read-only")

    with monkeypatch.context() as failure:
        failure.setattr(Store, failed_method, fail)
        at.selectbox[1].set_value("kelly").run()
        assert not at.exception
        assert any("database is read-only" in warning.value for warning in at.warning)
        assert "untracked" in at.code[0].value

    # Retry after a failed insert OR a failed count after a committed insert.
    # Neither the failure nor the tracked count is stored in the computation cache.
    at.slider[0].set_value(10).run()
    assert not at.exception
    assert compute.call_count == 2
    assert not any("Experiment history unavailable" in warning.value for warning in at.warning)
    assert "Variants tried: 2" in " ".join(at.code[0].value.split())
    with Store(cfg.db_path) as store:
        assert store.count_simulations("AAPL") == 2
        assert store.count_simulation_runs("AAPL") == 2
