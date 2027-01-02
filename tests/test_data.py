"""Tests for price extraction, validation, and monthly resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stockpredictor import data


def test_fetch_prices_empty_raises():
    with pytest.raises(ValueError):
        data.fetch_prices(
            "AAPL", "2020-01-01", "2020-02-01", downloader=lambda *a, **k: pd.DataFrame()
        )


def test_extract_close_multiindex():
    days = pd.date_range("2020-01-01", periods=5, freq="D")
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["AAPL"]])
    df = pd.DataFrame(np.arange(10.0).reshape(5, 2), index=days, columns=cols)
    s = data._extract_close(df, "AAPL")
    assert isinstance(s, pd.Series)
    assert len(s) == 5


def test_validate_close_drops_nan_and_nonpositive():
    s = pd.Series([10.0, np.nan, -5.0, 12.0])
    clean, warns = data.validate_close(s)
    assert list(clean) == [10.0, 12.0]
    assert len(warns) == 2


def test_to_monthly_resamples_and_flags_split():
    days = pd.bdate_range("2020-01-01", "2021-12-31")
    vals = np.linspace(100, 120, len(days))
    vals[200] = vals[200] * 0.4  # fake 60% one-day drop (suspected split)
    df = pd.DataFrame({"Close": vals}, index=days)
    monthly, warns = data.to_monthly(df, "TST")
    assert monthly.index.freqstr in ("ME", "M")
    assert any("split" in w for w in warns)
    assert len(monthly) == 24


def test_to_monthly_last_uses_month_end_close():
    days = pd.date_range("2020-01-01", "2020-03-31", freq="D")
    s = pd.Series(np.arange(1.0, len(days) + 1), index=days)
    df = pd.DataFrame({"Close": s})
    monthly, _ = data.to_monthly(df, "TST")  # default agg="last"
    assert monthly.iloc[0] == s.loc["2020-01-31"]
    assert monthly.iloc[1] == s.loc["2020-02-29"]


def test_to_monthly_mean_smooths_below_last_for_rising_series():
    days = pd.date_range("2020-01-01", "2020-03-31", freq="D")
    s = pd.Series(np.arange(1.0, len(days) + 1), index=days)
    df = pd.DataFrame({"Close": s})
    last, _ = data.to_monthly(df, "TST", agg="last")
    mean, _ = data.to_monthly(df, "TST", agg="mean")
    # A monotonically rising series has month-end close above its within-month mean.
    assert (last > mean).all()


def test_to_monthly_invalid_agg_raises():
    df = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2))
    with pytest.raises(ValueError):
        data.to_monthly(df, "TST", agg="median")


def test_validate_close_rejects_infinities():
    clean, warns = data.validate_close(pd.Series([10.0, np.inf, -np.inf, 11.0]))
    assert clean.tolist() == [10.0, 11.0]
    assert any("non-finite" in warning for warning in warns)


def test_partial_month_is_excluded_at_exclusive_end():
    frame = pd.DataFrame(
        {"Close": [100.0, 110.0, 999.0]},
        index=pd.to_datetime(["2024-09-30", "2024-10-15", "2024-10-16"]),
    )
    monthly, warns = data.to_monthly(frame, "TEST", end="2024-10-16")
    assert monthly.index.tolist() == [pd.Timestamp("2024-09-30")]
    assert monthly.tolist() == [100.0]
    assert any("incomplete month" in warning for warning in warns)


def test_calendar_month_can_end_after_its_last_trading_day():
    # March 2024 ended on Sunday; Friday was a market holiday.
    frame = pd.DataFrame({"Close": [100.0]}, index=pd.to_datetime(["2024-03-28"]))
    monthly, warns = data.to_monthly(frame, "TEST", end="2024-04-01")
    assert monthly.index.tolist() == [pd.Timestamp("2024-03-31")]
    assert monthly.tolist() == [100.0]
    assert warns == []


def test_month_end_itself_is_excluded_by_exclusive_end():
    frame = pd.DataFrame(
        {"Close": [100.0, 105.0, 110.0]},
        index=pd.to_datetime(["2024-01-31", "2024-02-28", "2024-02-29"]),
    )
    monthly, _ = data.to_monthly(frame, "TEST", end="2024-02-29")
    assert monthly.index.tolist() == [pd.Timestamp("2024-01-31")]


def _daily(first: str, last: str) -> pd.DataFrame:
    days = pd.bdate_range(first, last)
    return pd.DataFrame({"Close": np.linspace(100.0, 150.0, len(days))}, index=days)


def test_future_end_does_not_complete_the_month_in_progress():
    # Run on 2026-12-29 with data through the 28th: asking for "everything up to
    # 2027-01-01" must not label December complete using the December 28 bar.
    frame = _daily("2026-01-01", "2026-12-28")
    monthly, warns = data.to_monthly(frame, "TEST", end="2027-01-01", today="2026-12-29")
    assert monthly.index[-1] == pd.Timestamp("2026-11-30")
    assert any("in the future" in warning for warning in warns)
    assert any("incomplete month" in warning and "2026-12" in warning for warning in warns)


def test_far_future_end_is_clamped_instead_of_reporting_missing_months():
    frame = _daily("2026-01-01", "2026-12-28")
    monthly, warns = data.to_monthly(frame, "TEST", end="2027-03-01", today="2026-12-29")
    assert monthly.index[-1] == pd.Timestamp("2026-11-30")
    assert len(monthly) == 11
    assert any("in the future" in warning for warning in warns)


def test_end_on_or_before_today_is_not_clamped():
    frame = _daily("2026-01-01", "2026-11-30")
    monthly, warns = data.to_monthly(frame, "TEST", end="2026-12-01", today="2026-12-01")
    assert monthly.index[-1] == pd.Timestamp("2026-11-30")
    assert not any("in the future" in warning for warning in warns)


def test_month_is_complete_once_today_has_passed_its_end():
    # Same request as the first test, made after the month closed with full data.
    frame = _daily("2026-01-01", "2026-12-31")
    monthly, warns = data.to_monthly(frame, "TEST", end="2027-01-01", today="2027-01-01")
    assert monthly.index[-1] == pd.Timestamp("2026-12-31")
    assert warns == []


def test_missing_months_are_not_compressed():
    frame = pd.DataFrame(
        {"Close": [100.0, 110.0]}, index=pd.to_datetime(["2024-01-31", "2024-03-31"])
    )
    with pytest.raises(ValueError, match="missing monthly prices for 2024-02"):
        data.to_monthly(frame, "TEST", end="2024-04-01")


def test_unusable_month_is_reported_as_a_gap():
    frame = pd.DataFrame(
        {"Close": [100.0, np.inf, 110.0]},
        index=pd.to_datetime(["2024-01-31", "2024-02-29", "2024-03-31"]),
    )
    with pytest.raises(ValueError, match="missing monthly prices for 2024-02"):
        data.to_monthly(frame, "TEST", end="2024-04-01")


def test_truncated_download_cannot_hide_missing_complete_trailing_months():
    frame = pd.DataFrame({"Close": [100.0]}, index=pd.to_datetime(["2024-01-31"]))
    with pytest.raises(ValueError, match="missing monthly prices for 2024-02, 2024-03"):
        data.to_monthly(frame, "TEST", end="2024-04-01")


def test_prices_that_stop_early_are_explained_briefly():
    frame = _daily("2005-01-03", "2014-06-30")
    with pytest.raises(ValueError) as caught:
        data.to_monthly(frame, "GONE", end="2026-12-01", today="2027-01-01")
    message = str(caught.value)
    assert "149 months from 2014-07 to 2026-11" in message
    assert "prices stop in 2014-06" in message
    assert len(message) < 250
    # The end date it suggests has to work.
    assert "2014-07-01" in message
    monthly, _ = data.to_monthly(frame, "GONE", end="2014-07-01", today="2027-01-01")
    assert monthly.index[-1] == pd.Timestamp("2014-06-30")


def test_long_interior_gap_is_summarized_without_blaming_a_delisting():
    frame = pd.concat([_daily("2020-01-01", "2020-03-31"), _daily("2021-01-01", "2021-03-31")])
    with pytest.raises(ValueError) as caught:
        data.to_monthly(frame, "GAP", end="2021-04-01")
    message = str(caught.value)
    assert "9 months from 2020-04 to 2020-12" in message
    assert "cannot compress calendar time" in message
    assert "prices stop" not in message


def test_exchange_local_dates_survive_timezone_conversion():
    frame = pd.DataFrame(
        {"Close": [100.0, 110.0]},
        index=pd.DatetimeIndex(["2024-01-31", "2024-02-29"], tz="Asia/Tokyo"),
    )
    monthly, _ = data.to_monthly(frame, "TEST", end="2024-03-01")
    assert monthly.index.tolist() == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]


def test_duplicate_price_dates_are_rejected():
    frame = pd.DataFrame(
        {"Close": [100.0, 110.0]}, index=pd.to_datetime(["2024-01-31", "2024-01-31"])
    )
    with pytest.raises(ValueError, match="duplicate dates"):
        data.to_monthly(frame, "TEST", end="2024-02-01")


def test_empty_daily_frame_has_a_clear_error_without_end():
    frame = pd.DataFrame({"Close": []}, index=pd.DatetimeIndex([]))
    with pytest.raises(ValueError, match="daily prices must not be empty"):
        data.to_monthly(frame, "TEST")


def test_monthly_validation_accepts_timezone_aware_calendar_months():
    monthly = pd.Series(
        [100.0, 110.0, 120.0],
        index=pd.date_range("2024-01-31", periods=3, freq="ME", tz="America/New_York"),
    )
    data.validate_monthly(monthly)


def test_monthly_validation_rejects_empty_prices():
    with pytest.raises(ValueError, match="monthly prices must not be empty"):
        data.validate_monthly(pd.Series([], index=pd.DatetimeIndex([]), dtype=float))
