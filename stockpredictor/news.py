"""
News fetching via NewsAPI.

Network/retry only — scoring lives in ``sentiment`` so this stays testable with a
mocked client. Two key fixes over the original:

- The news window is anchored to the forecast origin (``end_date``), not
  "last 30 days from now", so sentiment is causally aligned with the forecast.
- ``datetime.utcnow()`` (deprecated) is replaced with timezone-aware ``now``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone

from . import config
from .sanitize import scrub

logger = logging.getLogger("stockpredictor.news")

# NewsAPI free tier only serves roughly the last month of articles.
_FREE_TIER_DAYS = 30

# Only application-owned codes may enter diagnostic records. Provider messages,
# unknown codes and SDK exception payloads can echo credentials in any encoding.
# Recognized codes: https://newsapi.org/docs/errors
_LOGGABLE_ERROR_CODES = {
    code: code
    for code in (
        "apiKeyDisabled",
        "apiKeyExhausted",
        "apiKeyInvalid",
        "apiKeyMissing",
        "parameterInvalid",
        "parametersMissing",
        "rateLimited",
        "sourcesTooMany",
        "sourceDoesNotExist",
        "unexpectedError",
    )
}


def _error_code_for_log(code: object) -> str:
    if isinstance(code, str):
        return _LOGGABLE_ERROR_CODES.get(code, "unrecognized")
    return "unrecognized"


# A rejected or used-up key fails identically on every attempt: retrying only adds
# backoff delay per ticker and spends more of an already exhausted quota.
_KEY_ERROR_CODES = frozenset(
    {"apiKeyDisabled", "apiKeyExhausted", "apiKeyInvalid", "apiKeyMissing"}
)


def _is_key_error(code: object) -> bool:
    # ``code`` is provider-controlled and may be unhashable; test the type first.
    return isinstance(code, str) and code in _KEY_ERROR_CODES


_COMPANY_NAMES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Google",
    "GOOG": "Google",
    "AMZN": "Amazon",
    "TSLA": "Tesla",
    "META": "Meta",
    "NVDA": "NVIDIA",
    "NFLX": "Netflix",
    "BA": "Boeing",
    "JPM": "JPMorgan",
    "JNJ": "Johnson & Johnson",
    "V": "Visa",
    "PG": "Procter & Gamble",
    "UNH": "UnitedHealth",
    "HD": "Home Depot",
    "MA": "Mastercard",
    "PFE": "Pfizer",
    "DIS": "Disney",
    "VZ": "Verizon",
    "ADBE": "Adobe",
    "KO": "Coca-Cola",
    "PEP": "PepsiCo",
    "T": "AT&T",
    "CVX": "Chevron",
    "WMT": "Walmart",
    "XOM": "ExxonMobil",
    "INTC": "Intel",
    "IBM": "IBM",
    "ORCL": "Oracle",
    "CSCO": "Cisco",
    "CRM": "Salesforce",
    "AVGO": "Broadcom",
    "GME": "GameStop",
    "AMC": "AMC Entertainment",
    "BB": "BlackBerry",
    "NOK": "Nokia",
    "PLTR": "Palantir",
    "RBLX": "Roblox",
    "AMD": "AMD",
    "QCOM": "Qualcomm",
    "TSM": "Taiwan Semiconductor",
    "BAC": "Bank of America",
    "GS": "Goldman Sachs",
    "AXP": "American Express",
    "NOW": "ServiceNow",
}


def ticker_to_company_name(ticker: str) -> str:
    """Map a ticker to a company name for better news search; passthrough if unknown."""
    return _COMPANY_NAMES.get(ticker.upper(), ticker)


# Required alongside a bare symbol when no company name is known, so the match is
# at least about a traded security.
_FINANCE_CONTEXT = "(stock OR shares OR earnings)"


def build_query(ticker: str) -> str:
    """NewsAPI query for a ticker, built to avoid matching unrelated articles.

    A bare symbol is a poor search term: ``NOW``, ``T``, ``V``, ``ALL`` and ``IT``
    are ordinary words, so OR-ing the symbol into the query (as this used to) pulls
    in arbitrary headlines whose sentiment then tilts the forecast. A known company
    is therefore searched by its quoted name alone; an unknown symbol is searched
    as an exact phrase that must appear with a finance term.
    """
    symbol = ticker.upper()
    company = _COMPANY_NAMES.get(symbol)
    if company:
        return f'"{company}"'
    return f'"{symbol}" AND {_FINANCE_CONTEXT}'


def _news_window(
    end_date: str | None, lookback_days: int, *, today: date | None = None
) -> tuple[str, str]:
    """[end - lookback, end) in YYYY-MM-DD, matching the price end boundary.

    An ``end_date`` after ``today`` is clamped to it, exactly as ``data.to_monthly``
    clamps prices (same local calendar date): a window of days that have not happened
    yet holds no articles, so the recent news would be lost.
    """
    if end_date:
        end_dt = datetime.strptime(end_date, "%Y-%m-%d").date()
        end_dt = min(end_dt, today if today is not None else date.today())
    else:
        end_dt = datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=lookback_days)
    return start_dt.isoformat(), end_dt.isoformat()


def _normalize(art: dict) -> dict[str, object]:
    return {
        "title": art.get("title") or "",
        "description": art.get("description") or "",
        "url": art.get("url"),
        "source": (art.get("source") or {}).get("name"),
        "publishedAt": art.get("publishedAt"),
    }


def _dedupe(articles: list[dict[str, object]]) -> list[dict[str, object]]:
    """Drop repeats of the same headline, keeping the first (most relevant) copy.

    Wire stories are syndicated across outlets; counting each copy would inflate
    both the article count and the agreement that sentiment confidence is built on.
    Articles are matched on a case- and whitespace-insensitive title, falling back
    to the URL when there is no title. Articles with neither are all kept.
    """
    seen: set[str] = set()
    unique: list[dict[str, object]] = []
    for article in articles:
        key = " ".join(str(article.get("title") or "").casefold().split())
        key = key or str(article.get("url") or "")
        if key:
            if key in seen:
                continue
            seen.add(key)
        unique.append(article)
    return unique


def _in_window(article: dict, start: datetime, end: datetime) -> bool:
    """Accept only known publication instants inside the requested UTC window."""
    published = article.get("publishedAt")
    if not isinstance(published, str):
        return False
    try:
        # Python 3.10's fromisoformat does not accept the RFC 3339 Z suffix.
        timestamp = datetime.fromisoformat(published.replace("Z", "+00:00"))
    except ValueError:
        return False
    # Guessing a timezone could admit news published after the forecast origin.
    if timestamp.tzinfo is None:
        return False
    return start <= timestamp < end


def fetch_articles(
    client,
    ticker: str,
    end_date: str | None = None,
    cfg: config.AppConfig | None = None,
    sleeper: Callable[[float], None] = time.sleep,
) -> list[dict[str, object]]:
    """
    Fetch normalized article dicts with retry/backoff and a fixed historical
    window. Unsupported ranges and empty responses return no news. Provider date
    filters are also enforced locally using each article's publication timestamp.
    """
    cfg = cfg or config.AppConfig()
    cfg.validate()
    query = build_query(ticker)
    # Untrusted ticker/query are echoed in log lines below; scrub once for logging.
    log_ticker, log_query = scrub(ticker), scrub(query)
    win_from, win_to = _news_window(end_date, cfg.news_lookback_days)
    start = datetime.fromisoformat(win_from).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(win_to).replace(tzinfo=timezone.utc)
    if end_date and win_to < end_date:
        logger.warning(
            "%s: end date %s is in the future; using news before %s",
            log_ticker,
            scrub(end_date),
            win_to,
        )

    days_old = (datetime.now(timezone.utc).date() - datetime.fromisoformat(win_to).date()).days
    if days_old > _FREE_TIER_DAYS:
        logger.warning(
            "%s: requested news window ends %s (%d days ago) — NewsAPI free tier "
            "(~%d days) likely cannot serve it; will degrade to no-news.",
            log_ticker,
            win_to,
            days_old,
            _FREE_TIER_DAYS,
        )

    logger.info("%s: news query %s, window %s..%s", log_ticker, log_query, win_from, win_to)
    for attempt in range(cfg.max_retries):
        try:
            if attempt > 0:
                wait = 2**attempt
                logger.warning("%s: retry %d in %ds", log_ticker, attempt, wait)
                sleeper(wait)

            kwargs = {
                "q": query,
                "language": "en",
                "sort_by": "relevancy",
                "page_size": cfg.page_size,
                "from_param": win_from,
                "to": win_to,
            }
            resp = client.get_everything(**kwargs) or {}

            if resp.get("code"):
                code = resp.get("code")
                logger.warning("%s: NewsAPI error (%s)", log_ticker, _error_code_for_log(code))
                if code == "parameterInvalid":
                    logger.warning(
                        "%s: requested news window unavailable; using no news", log_ticker
                    )
                    return []
                if _is_key_error(code):
                    logger.error("%s: NewsAPI key rejected; using no news", log_ticker)
                    return []
                if attempt == cfg.max_retries - 1:
                    return []
                continue

            articles = (resp or {}).get("articles", []) or []
            if not articles:
                return []
            aligned = [a for a in articles if isinstance(a, dict) and _in_window(a, start, end)]
            if len(aligned) != len(articles):
                logger.warning(
                    "%s: excluded %d articles with missing, invalid, or out-of-window dates",
                    log_ticker,
                    len(articles) - len(aligned),
                )
            unique = _dedupe([_normalize(a) for a in aligned])
            if len(unique) != len(aligned):
                logger.info(
                    "%s: dropped %d duplicate headline(s)", log_ticker, len(aligned) - len(unique)
                )
            logger.info("%s: fetched %d time-aligned articles", log_ticker, len(unique))
            return unique

        except Exception as exc:  # noqa: BLE001 - networking is best-effort
            # NewsAPIException stores the response in .exception. Keep only an
            # allowlisted code; never attach raw details or a traceback to logs.
            details = vars(exc).get("exception")
            code = details.get("code") if isinstance(details, dict) else None
            logger.warning(
                "%s: attempt %d failed (%s)",
                log_ticker,
                attempt + 1,
                _error_code_for_log(code),
            )
            # Inspect privately to preserve historical-range fallback behavior.
            msg = str(exc)
            if "parameterInvalid" in msg or "too far in the past" in msg:
                logger.warning("%s: requested news window unavailable; using no news", log_ticker)
                return []
            if _is_key_error(code):
                logger.error("%s: NewsAPI key rejected; using no news", log_ticker)
                return []
            if attempt == cfg.max_retries - 1:
                logger.error("%s: all news attempts failed; using no news", log_ticker)
                return []

    return []
