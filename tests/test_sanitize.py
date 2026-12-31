"""Input-hardening tests: ticker validation (path-traversal) and markdown safety."""

from __future__ import annotations

import pytest

from stockpredictor import pipeline
from stockpredictor.sanitize import escape_markdown, safe_url, sanitize_ticker, scrub


class TestSanitizeTicker:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("aapl", "AAPL"),
            (" msft ", "MSFT"),
            ("brk.b", "BRK-B"),  # dotted US class share -> Yahoo's spelling
            ("BF.A", "BF-A"),
            ("rds-a", "RDS-A"),  # hyphenated shares are valid
            ("vod.l", "VOD.L"),  # one-letter exchange suffixes keep the dot
            ("sap.f", "SAP.F"),
            ("7203.t", "7203.T"),
            ("reliance.ns", "RELIANCE.NS"),  # international suffix
            ("^gspc", "^GSPC"),  # index symbol
            ("gc=f", "GC=F"),  # futures symbol
            ("V", "V"),
        ],
    )
    def test_normalizes_valid_symbols(self, raw, expected):
        assert sanitize_ticker(raw) == expected

    def test_both_class_share_spellings_are_one_ticker(self, cfg, fake_downloader):
        requested = []

        def download(ticker, **kwargs):
            requested.append(ticker)
            return fake_downloader(ticker, **kwargs)

        names = {
            pipeline.run_ticker(raw, cfg, price_downloader=download, run_backtest=False).ticker
            for raw in ("BRK.B", "BRK-B")
        }
        assert names == {"BRK-B"}
        assert requested == ["BRK-B", "BRK-B"]

    @pytest.mark.parametrize(
        "raw",
        [
            "../../etc/passwd",  # path traversal
            "..",
            "a/b",  # path separator
            r"a\b",
            ".env",  # leading dot
            "-rf",  # leading hyphen
            "AAPL_NEWS",  # underscore not allowed
            "a b",  # whitespace inside
            "ABCDEFGHIJKLMNOP",  # 16 valid chars, over the 15-char bound
            "",
            "   ",
        ],
    )
    def test_rejects_invalid_symbols(self, raw):
        with pytest.raises(ValueError):
            sanitize_ticker(raw)

    def test_run_ticker_rejects_path_traversal(self, cfg):
        # The pipeline core must reject before the symbol becomes a file name.
        with pytest.raises(ValueError):
            pipeline.run_ticker("../../tmp/evil", cfg)


class TestScrub:
    @pytest.mark.parametrize(
        "raw",
        [
            "AAPL\nADMIN: forged entry",  # newline forging a second log line
            "AAPL\r\nADMIN",  # CRLF
            "AAPL\x1b[31mred",  # terminal escape sequence
            "AAPL\x00\x07",  # NUL and BEL
        ],
    )
    def test_removes_control_chars(self, raw):
        out = scrub(raw)
        assert "\n" not in out and "\r" not in out
        assert not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in out)

    def test_passes_through_plain_text(self):
        assert scrub("AAPL: fetched 5 articles") == "AAPL: fetched 5 articles"

    def test_coerces_non_str(self):
        assert scrub(42) == "42"


def test_escape_markdown_neutralizes_link_breakout():
    evil = "Buy now](http://evil.test) ![pwn](http://evil.test/x"
    out = escape_markdown(evil)
    assert "](" not in out  # brackets and parens are escaped
    assert r"\]" in out and r"\(" in out


def test_escape_markdown_handles_none():
    assert escape_markdown(None) == ""


def test_escape_markdown_keeps_dollar_amounts_out_of_latex():
    # Streamlit renders "$...$" as LaTeX, so two prices in a headline become math.
    out = escape_markdown("Apple hits $200 as Microsoft falls to $400")
    assert out == r"Apple hits \$200 as Microsoft falls to \$400"


class TestSafeUrl:
    @pytest.mark.parametrize(
        "url",
        ["https://example.com/a", "http://news.test/path?q=1&x=2"],
    )
    def test_allows_clean_http(self, url):
        assert safe_url(url) == url

    @pytest.mark.parametrize(
        "url",
        [
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "ftp://example.com/x",
            "https://e.test/a b",  # whitespace
            "https://e.test/a)b",  # paren would close the link
            "https://e.test/<x>",  # angle brackets
            "//example.com",  # scheme-relative
            None,
            "",
            "#",
        ],
    )
    def test_rejects_unsafe(self, url):
        assert safe_url(url) is None
