"""
Input-hardening helpers for untrusted strings. Centralized so the CLI, the
dashboard, and the pipeline all validate identically.

Two concerns:

- ``sanitize_ticker`` stops a user-supplied symbol from escaping an output
  directory when it is interpolated into a file name (path traversal): a ticker
  is the key for ``{ticker}_forecasts.png`` etc., so ``../../x`` must never get
  that far.
- ``escape_markdown`` / ``safe_url`` keep untrusted news titles and links from
  breaking out of the Streamlit markdown they are rendered into.
"""

from __future__ import annotations

import re

# Real symbols use letters, digits, dots, hyphens, and (for indices/futures/forex)
# "^" and "=": AAPL, BRK.B, BRK-B, RELIANCE.NS, ^GSPC, GC=F, EURUSD=X. The first
# character must be alphanumeric or "^", so a value can never start with "." or
# "-" — in particular ".." and "/.." are rejected. Crucially the class excludes
# the path separators "/" and "\", so a symbol can never escape its output dir
# when interpolated into a file name.
_TICKER_RE = re.compile(r"^[A-Z0-9^][A-Z0-9.\-^=]{0,14}$")

# US class shares are usually written with a dot (BRK.B), but Yahoo, the price source,
# only knows the hyphenated form. Limited to A and B: other one-letter suffixes are
# exchanges, where the dot is right (VOD.L is London, SAP.F Frankfurt, 7203.T Tokyo).
_US_CLASS_SHARE_RE = re.compile(r"([A-Z]{1,5})\.([AB])")

# Markdown delimiters that could let untrusted text break out of a link label,
# inject emphasis, or smuggle an image/link of its own. "$" is included because
# Streamlit renders "$...$" as LaTeX, which garbles any headline that quotes two
# dollar amounts ("hits $200 as rival falls to $400").
_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+!~|<>$])")

# Characters that must not appear in a markdown link target, since they would
# close the "(...)" or otherwise change where the link points.
_URL_FORBIDDEN = set("<> \t\r\n\"'()")

# ASCII control characters (C0 range plus DEL): a CR/LF lets untrusted input
# forge or split extra log lines, and other control codes can smuggle terminal
# escape sequences into a log viewer ("log injection", CWE-117).
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def scrub(value: object) -> str:
    """
    Flatten ``value`` into a single line that is safe to write to a log.

    Strips CR/LF and other control characters so an attacker-controlled string
    (e.g. a ticker from the CLI or dashboard) cannot inject newlines and forge
    additional log entries. The explicit ``\\r``/``\\n`` replacements keep the
    sanitization recognizable to static analysis.
    """
    cleaned = _CONTROL_CHARS.sub(" ", str(value))
    return cleaned.replace("\r", " ").replace("\n", " ")


def sanitize_ticker(raw: str) -> str:
    """
    Normalize and validate a ticker symbol; raise ``ValueError`` if invalid.

    Class shares take Yahoo's spelling (``BRK.B`` becomes ``BRK-B``), so either form
    finds prices and both share one cache entry and one run history.
    """
    ticker = raw.strip().upper()
    # fullmatch, not match: "$" in the pattern would also accept a trailing newline.
    if not _TICKER_RE.fullmatch(ticker):
        raise ValueError(f"Invalid ticker symbol: {raw!r}")
    class_share = _US_CLASS_SHARE_RE.fullmatch(ticker)
    return "-".join(class_share.groups()) if class_share else ticker


def escape_markdown(text: str | None) -> str:
    """Escape markdown control characters so untrusted text renders literally."""
    return _MD_SPECIAL.sub(r"\\\1", str(text or ""))


def safe_url(url: str | None) -> str | None:
    """
    Return ``url`` only if it is a plain http(s) link safe to drop into a
    markdown target, else ``None``. Rejects ``javascript:``/``data:`` schemes
    and anything containing characters that could break out of the link.
    """
    if not url:
        return None
    candidate = str(url).strip()
    if not candidate.lower().startswith(("http://", "https://")):
        return None
    if any(ch in candidate for ch in _URL_FORBIDDEN):
        return None
    return candidate
