"""Tests for NewsAPI retries and strict publication-time alignment."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest
from newsapi.newsapi_exception import NewsAPIException

from stockpredictor import news

NOOP = lambda _s: None  # noqa: E731
ARTS = {
    "articles": [
        {
            "title": "X beats earnings",
            "description": "strong",
            "url": "u",
            "source": {"name": "S"},
            "publishedAt": "2024-12-20T00:00:00Z",
        },
    ]
}


class Client:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def get_everything(self, **kw):
        self.calls.append(kw)
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]


def test_window_anchored_to_end_date():
    assert news._news_window("2024-12-31", 30) == ("2024-12-01", "2024-12-31")


def test_future_end_is_clamped_to_today():
    today = date(2027, 1, 2)
    assert news._news_window("2027-07-21", 30, today=today) == ("2026-12-03", "2027-01-02")
    assert news._news_window("2027-01-02", 30, today=today) == ("2026-12-03", "2027-01-02")


def test_future_end_still_gets_recent_news(cfg, caplog):
    # Prices are clamped to today, so news has to be as well: asking only for days that
    # have not happened yet used to drop every article without a word.
    recent = datetime.now(timezone.utc) - timedelta(days=3)
    article = {**ARTS["articles"][0], "publishedAt": recent.strftime("%Y-%m-%dT%H:%M:%SZ")}
    future = (date.today() + timedelta(days=200)).isoformat()
    c = Client([{"articles": [article]}])
    out = news.fetch_articles(c, "AAPL", end_date=future, cfg=cfg, sleeper=NOOP)
    assert len(out) == 1
    assert c.calls[0]["to"] <= (date.today() + timedelta(days=1)).isoformat()
    assert f"end date {future} is in the future" in caplog.text


def test_past_end_is_not_reported_as_future(cfg, caplog):
    news.fetch_articles(Client([ARTS]), "AAPL", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert "in the future" not in caplog.text


def test_company_map_dedup_and_lookup():
    assert list(news._COMPANY_NAMES).count("NFLX") == 1
    assert news.ticker_to_company_name("NFLX") == "Netflix"
    assert news.ticker_to_company_name("ZZZZ") == "ZZZZ"  # passthrough


@pytest.mark.parametrize(
    ("ticker", "company"),
    [("NOW", "ServiceNow"), ("T", "AT&T"), ("V", "Visa"), ("aapl", "Apple")],
)
def test_known_company_is_searched_by_name_as_a_stock(ticker, company):
    # "NOW", "T" and "V" are ordinary words: OR-ing the symbol in matched anything. So
    # is "Visa": searched alone, it returned passport and immigration stories.
    assert (
        news.build_query(ticker)
        == f'"{company} stock" OR "{company} shares" OR "{company} earnings"'
    )


@pytest.mark.parametrize("ticker", ["ZZZZ", "ALL", "^GSPC"])
def test_unknown_symbol_is_an_exact_phrase_that_needs_finance_context(ticker):
    query = news.build_query(ticker)
    assert query == f'"{ticker}" AND (stock OR shares OR earnings)'
    assert " OR " + ticker not in query


def test_query_reaches_the_client(cfg):
    c = Client([ARTS])
    news.fetch_articles(c, "NOW", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert c.calls[0]["q"] == news.build_query("NOW")
    assert '"ServiceNow stock"' in c.calls[0]["q"]


def _article(title, url, published="2024-12-20T00:00:00Z"):
    return {
        "title": title,
        "description": "d",
        "url": url,
        "source": {"name": "S"},
        "publishedAt": published,
    }


def test_syndicated_copies_of_a_headline_count_once(cfg, caplog):
    caplog.set_level("INFO")
    c = Client(
        [
            {
                "articles": [
                    _article("Apple beats earnings", "https://a.test/1"),
                    _article("  apple BEATS   earnings ", "https://b.test/2"),  # same story
                    _article("Apple faces lawsuit", "https://c.test/3"),
                    _article("", "https://d.test/4"),  # untitled: matched on URL
                    _article(None, "https://d.test/4"),
                ]
            }
        ]
    )
    out = news.fetch_articles(c, "AAPL", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert [a["url"] for a in out] == ["https://a.test/1", "https://c.test/3", "https://d.test/4"]
    assert "dropped 2 duplicate headline(s)" in caplog.text


def test_articles_without_title_or_url_are_all_kept():
    blank = {"title": "", "description": "x", "url": None, "source": None, "publishedAt": None}
    assert len(news._dedupe([dict(blank), dict(blank)])) == 2


def test_unavailable_historical_window_returns_no_news(cfg):
    c = Client([{"code": "parameterInvalid", "message": "too far in the past"}, ARTS])
    out = news.fetch_articles(c, "AAPL", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert out == []
    assert len(c.calls) == 1
    assert c.calls[0]["from_param"] == "2024-12-01"
    assert c.calls[0]["to"] == "2024-12-31"


def test_empty_window_never_falls_back_to_current_news(cfg):
    c = Client([{"articles": []}, ARTS])
    out = news.fetch_articles(c, "MSFT", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert out == []
    assert len(c.calls) == 1


def test_rate_limited_exhausts_to_empty(cfg):
    c = Client([{"code": "rateLimited", "message": "slow down"}])
    out = news.fetch_articles(c, "NVDA", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert out == []
    assert len(c.calls) == cfg.max_retries
    assert all(call["from_param"] == "2024-12-01" for call in c.calls)
    assert all(call["to"] == "2024-12-31" for call in c.calls)


def test_normalized_article_keys(cfg):
    c = Client([ARTS])
    out = news.fetch_articles(c, "TSLA", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert set(out[0]) == {"title", "description", "url", "source", "publishedAt"}


@pytest.mark.parametrize(
    ("published", "accepted"),
    [
        ("2024-12-01T00:00:00Z", True),
        ("2024-12-30T23:59:59Z", True),
        ("2024-12-31T00:30:00+01:00", True),  # December 30 in UTC
        ("2024-11-30T23:59:59Z", False),
        ("2024-12-31T00:00:00Z", False),  # exclusive forecast boundary
        ("2024-12-30T23:30:00-01:00", False),  # December 31 in UTC
        ("2026-10-26T00:00:00Z", False),
        ("2024-12-20T00:00:00", False),  # unknown timezone
        ("invalid", False),
        (None, False),
        (42, False),
    ],
)
def test_publication_timestamp_enforced_locally(cfg, published, accepted):
    article = {**ARTS["articles"][0], "publishedAt": published}
    c = Client([{"articles": [article]}])
    out = news.fetch_articles(c, "AAPL", end_date="2024-12-31", cfg=cfg, sleeper=NOOP)
    assert bool(out) is accepted


def test_sdk_range_exception_does_not_retry_without_dates(cfg):
    class RejectingClient:
        calls = 0

        def get_everything(self, **kw):
            self.calls += 1
            raise RuntimeError("parameterInvalid: request is too far in the past")

    client = RejectingClient()
    assert news.fetch_articles(client, "AAPL", "2024-12-31", cfg, NOOP) == []
    assert client.calls == 1


def _refusal(message):
    # The shape and wording of a real free-plan refusal (2027-01-02).
    return {"status": "error", "code": "parameterInvalid", "message": message}


PLAN_MESSAGE = (
    "You are trying to request results too far in the past. Your plan permits you to request "
    "articles as far back as {}, but you have requested 2024-12-01. "
    "You may need to upgrade to a paid plan."
)


class RefusesOnce:
    """Refuses the first request as the SDK does, then answers; or always refuses."""

    def __init__(self, message, *, raised, always=False):
        self.payload, self.raised, self.always, self.calls = _refusal(message), raised, always, []

    def get_everything(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) > 1 and not self.always:
            return ARTS
        if self.raised:
            raise NewsAPIException(self.payload)
        return self.payload


@pytest.mark.parametrize("raised", [False, True], ids=["response", "sdk-exception"])
def test_window_starting_before_the_plan_is_narrowed_not_dropped(cfg, caplog, raised):
    # NewsAPI refuses the whole request when only its start is too old, so an --end a
    # few days back used to lose every article, including those the plan does serve.
    client = RefusesOnce(PLAN_MESSAGE.format("2024-12-10"), raised=raised)
    waits = []
    out = news.fetch_articles(client, "AAPL", "2024-12-31", cfg, waits.append)
    assert [a["title"] for a in out] == ["X beats earnings"]
    assert [(c["from_param"], c["to"]) for c in client.calls] == [
        ("2024-12-01", "2024-12-31"),
        ("2024-12-11", "2024-12-31"),  # the day after the named date
    ]
    assert waits == []  # a different request, not a retry: no backoff
    assert "does not go back to 2024-12-01; using news from 2024-12-11..2024-12-31" in caplog.text
    assert "using no news" not in caplog.text


def test_named_date_is_itself_refused_so_the_next_day_is_used(cfg):
    # Seen live: "as far back as 2026-12-01, but you have requested 2026-12-01".
    client = RefusesOnce(PLAN_MESSAGE.format("2024-12-01"), raised=True)
    assert len(news.fetch_articles(client, "AAPL", "2024-12-31", cfg, NOOP)) == 1
    assert [c["from_param"] for c in client.calls] == ["2024-12-01", "2024-12-02"]


def test_articles_before_the_narrowed_start_are_excluded(cfg):
    client = RefusesOnce(PLAN_MESSAGE.format("2024-12-25"), raised=True)
    assert news.fetch_articles(client, "AAPL", "2024-12-31", cfg, NOOP) == []  # dated 12-20
    assert len(client.calls) == 2


@pytest.mark.parametrize("raised", [False, True], ids=["response", "sdk-exception"])
def test_window_is_narrowed_at_most_once(cfg, caplog, raised):
    client = RefusesOnce(PLAN_MESSAGE.format("2024-12-10"), raised=raised, always=True)
    assert news.fetch_articles(client, "AAPL", "2024-12-31", cfg, NOOP) == []
    assert len(client.calls) == 2
    assert "using no news" in caplog.text


@pytest.mark.parametrize(
    "oldest",
    [
        "2024-12-30",  # the first full day is where the window ends
        "2026-12-01",  # the whole window is too old
        "2024-11-30",  # would repeat the refused request
        "2024-13-45",  # not a date
        "9999-12-31",  # has no next day
        "private-canary",
    ],
)
def test_unusable_plan_start_falls_back_to_no_news(cfg, caplog, oldest):
    client = RefusesOnce(PLAN_MESSAGE.format(oldest), raised=True)
    assert news.fetch_articles(client, "AAPL", "2024-12-31", cfg, NOOP) == []
    assert len(client.calls) == 1
    assert "using no news" in caplog.text
    _assert_private_details_not_logged(caplog, "private-canary", "upgrade to a paid plan")


def _assert_private_details_not_logged(caplog, *private_values):
    for record in caplog.records:
        captured = (record.getMessage(), repr(record.args), str(record.msg))
        assert all(value not in text for value in private_values for text in captured)
        assert record.exc_info is None
        assert record.exc_text is None


@pytest.mark.parametrize(
    "error_code", ["unexpectedError", "private-code-canary", {"key": "private-code-canary"}]
)
def test_provider_failure_logs_only_recognized_codes(cfg, caplog, error_code):
    private_message = "Authorization: Bearer private-message-canary"
    client = Client([{"code": error_code, "message": private_message}, ARTS])
    waits = []

    result = news.fetch_articles(client, "AAPL", "2024-12-31", cfg, waits.append)

    assert result[0]["title"] == ARTS["articles"][0]["title"]
    assert len(client.calls) == 2
    assert waits == [2]
    assert client.calls[0] == client.calls[1]
    _assert_private_details_not_logged(caplog, "private-code-canary", "private-message-canary")
    assert (
        "unexpectedError" in caplog.text
        if error_code == "unexpectedError"
        else "unrecognized" in caplog.text
    )


KEY_ERRORS = ["apiKeyInvalid", "apiKeyMissing", "apiKeyDisabled", "apiKeyExhausted"]


@pytest.mark.parametrize("error_code", KEY_ERRORS)
@pytest.mark.parametrize("raised", [False, True], ids=["response", "sdk-exception"])
def test_rejected_key_stops_without_retry_or_backoff(cfg, caplog, error_code, raised):
    # A rejected or exhausted key fails the same way every time; a retry would only
    # add 2 s + 4 s of backoff per ticker and spend more of a used-up quota.
    payload = {"code": error_code, "message": "Authorization: Bearer private-message-canary"}

    class KeyRejected:
        calls = 0

        def get_everything(self, **kwargs):
            self.calls += 1
            if raised:
                raise NewsAPIException(payload)
            return payload

    client = KeyRejected()
    waits = []
    assert news.fetch_articles(client, "AAPL", "2024-12-31", cfg, waits.append) == []
    assert client.calls == 1
    assert waits == []
    assert error_code in caplog.text
    assert "key rejected" in caplog.text
    _assert_private_details_not_logged(caplog, "private-message-canary")


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("https://news.test/?apiKey=private-canary%2Fencoded"),
        NewsAPIException(
            {"code": "unexpectedError", "message": {"Authorization": "Bearer private-canary"}}
        ),
        NewsAPIException({"code": "private-canary", "message": "failed"}),
    ],
)
def test_sdk_failure_keeps_private_details_out_of_log_records(cfg, caplog, failure):
    class FailingClient:
        calls = []

        def get_everything(self, **kwargs):
            self.calls.append(kwargs)
            raise failure

    client = FailingClient()
    waits = []
    assert news.fetch_articles(client, "AAPL", "2024-12-31", cfg, waits.append) == []
    assert len(client.calls) == cfg.max_retries
    assert waits == [2**attempt for attempt in range(1, cfg.max_retries)]
    assert all(call == client.calls[0] for call in client.calls)
    assert "all news attempts failed" in caplog.text
    _assert_private_details_not_logged(caplog, "private-canary")


@pytest.mark.parametrize("marker", ["parameterInvalid", "too far in the past"])
def test_private_sdk_range_error_still_stops_without_retry(cfg, caplog, marker):
    class RangeFailure:
        calls = 0

        def get_everything(self, **kwargs):
            self.calls += 1
            raise RuntimeError(f"{marker}: private-range-canary")

    client = RangeFailure()
    assert news.fetch_articles(client, "AAPL", "2024-12-31", cfg, NOOP) == []
    assert client.calls == 1
    assert "requested news window unavailable" in caplog.text
    _assert_private_details_not_logged(caplog, "private-range-canary")
