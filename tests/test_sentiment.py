"""Tests for sentiment scoring, aggregation, and the bounded forecast tilt."""

from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd
import pytest

from stockpredictor import config, sentiment


class FixedScorer:
    """Deterministic scorer mapping a few phrases to fixed scores."""

    def score(self, text: str) -> float:
        if not text:
            return 0.0
        if "good" in text:
            return 0.8
        if "bad" in text:
            return -0.8
        return 0.0


def test_aggregate_empty_is_no_news_not_neutral():
    res = sentiment.aggregate_sentiment([])
    assert res.has_news is False
    assert res.n_articles == 0
    assert res.confidence == 0.0
    assert res.label() == "no news"


def test_aggregate_strong_agreement_high_confidence():
    res = sentiment.aggregate_sentiment([0.8, 0.7, 0.9, 0.6, 0.75, 0.8])
    assert res.mean > 0.6
    assert res.confidence > 0.5
    assert res.label() == "positive"


def test_aggregate_conflicting_articles_low_confidence():
    res = sentiment.aggregate_sentiment([0.9, -0.9, 0.8, -0.8])
    assert abs(res.mean) < 0.1
    assert res.confidence < 0.2  # high dispersion kills confidence
    assert res.effective == res.mean * res.confidence


def test_finbert_limit_keeps_mostly_agreeing_news():
    # Typical FinBERT output: most articles near +0.9 and one near -0.9.
    scores = [0.93, 0.9, 0.95, 0.88, 0.94, 0.91, 0.85, 0.92, 0.9, -0.93]
    assert sentiment.aggregate_sentiment(scores).confidence == 0.0  # VADER's limit
    res = sentiment.aggregate_sentiment(
        scores, max_dispersion=sentiment.FinBertScorer.max_dispersion
    )
    assert res.confidence > 0.25
    assert res.effective > 0.15


def test_finbert_limit_still_rejects_evenly_split_news():
    res = sentiment.aggregate_sentiment(
        [0.9, -0.9] * 5, max_dispersion=sentiment.FinBertScorer.max_dispersion
    )
    assert res.confidence == 0.0


def test_vader_limit_is_the_default():
    scores = [0.6, 0.4, -0.1, 0.5, 0.0, 0.7, 0.3, 0.2]
    explicit = sentiment.aggregate_sentiment(
        scores, max_dispersion=sentiment.VaderScorer.max_dispersion
    )
    assert sentiment.aggregate_sentiment(scores) == explicit
    # Pinned so a change to another scorer's limit can't move VADER's results.
    assert explicit.confidence == pytest.approx(1 - np.std(scores) / 0.5)


def test_score_articles_handles_missing_fields():
    arts = [{"title": "good news"}, {"description": None, "title": None}]
    scores = sentiment.score_articles(arts, FixedScorer())
    assert scores == [0.8, 0.0]


def test_tilt_is_bounded_and_decays():
    cfg = config.AppConfig(sentiment_max_adj=0.05, sentiment_k=0.02, sentiment_decay_tau=2.5)
    forecast = pd.Series([100.0] * 12, index=pd.date_range("2025-01-31", periods=12, freq="ME"))
    strong = sentiment.aggregate_sentiment([1.0] * 8)  # max confidence, max mean
    tilted = sentiment.apply_sentiment_tilt(forecast, strong, cfg)
    month1_pct = tilted.iloc[0] / 100 - 1
    month12_pct = tilted.iloc[-1] / 100 - 1
    assert 0 < month1_pct <= cfg.sentiment_max_adj + 1e-9  # capped
    assert month12_pct < month1_pct  # decays over horizon


def test_tilt_no_news_returns_unchanged():
    cfg = config.AppConfig()
    forecast = pd.Series([100.0] * 12, index=pd.date_range("2025-01-31", periods=12, freq="ME"))
    out = sentiment.apply_sentiment_tilt(forecast, sentiment.aggregate_sentiment([]), cfg)
    assert np.allclose(out.values, forecast.values)


def test_tilt_disabled_returns_unchanged():
    cfg = config.AppConfig(sentiment_enabled=False)
    forecast = pd.Series([100.0] * 12, index=pd.date_range("2025-01-31", periods=12, freq="ME"))
    strong = sentiment.aggregate_sentiment([0.9] * 6)
    out = sentiment.apply_sentiment_tilt(forecast, strong, cfg)
    assert np.allclose(out.values, forecast.values)


# --- scorer selection ---------------------------------------------------------
def _fake_transformers(monkeypatch, output):
    """Stand in for ``transformers`` so FinBERT's parsing is testable without torch."""
    calls: dict = {"texts": []}

    def pipeline(task, model, top_k):
        calls.update(task=task, model=model, top_k=top_k)

        def _pipe(text, **kwargs):
            calls["texts"].append(text)
            calls["kwargs"] = kwargs
            return output

        return _pipe

    module = types.ModuleType("transformers")
    module.pipeline = pipeline
    monkeypatch.setitem(sys.modules, "transformers", module)
    return calls


def test_get_scorer_vader_identifies_itself():
    assert sentiment.get_scorer("vader").name == "vader"


@pytest.mark.parametrize("text", ["Apple shares fall", "Intel SHARES", "Visa share price"])
def test_vader_gives_no_tone_to_the_word_shares(text):
    # VADER's word list has the friendly verb: "Apple shares fall" used to score +0.30.
    assert sentiment.get_scorer("vader").score(text) == 0.0


def test_vader_still_scores_the_rest_of_a_headline_about_shares():
    scorer = sentiment.get_scorer("vader")
    assert scorer.score("Apple shares gain on strong demand") > 0
    assert scorer.score("Apple shares drop on weak demand") < 0


def test_vader_change_is_private_to_the_scorer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    sentiment.get_scorer("vader")
    assert "shares" in SentimentIntensityAnalyzer().lexicon

    mine = SentimentIntensityAnalyzer()
    sentiment.get_scorer("vader", analyzer=mine)
    assert "shares" in mine.lexicon  # a caller's own analyzer is used as it is


def test_get_scorer_rejects_unknown_name_instead_of_substituting_vader():
    with pytest.raises(ValueError, match="finbret"):
        sentiment.get_scorer("finbret")


def test_finbert_without_extra_raises_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)  # simulate "not installed"
    with pytest.raises(ImportError, match=r"pip install -e '\.\[finbert\]'"):
        sentiment.get_scorer("finbert")


def test_finbert_score_is_positive_minus_negative(monkeypatch):
    # Real pipelines return one list of {label, score} per input string; label case
    # varies by model card, so parsing must be case-insensitive.
    output = [
        [
            {"label": "Positive", "score": 0.80},
            {"label": "negative", "score": 0.15},
            {"label": "neutral", "score": 0.05},
        ]
    ]
    calls = _fake_transformers(monkeypatch, output)
    scorer = sentiment.get_scorer("finbert")
    assert scorer.name == "finbert"
    assert calls["task"] == "text-classification"
    assert calls["model"] == "ProsusAI/finbert"
    assert calls["top_k"] is None  # all three labels, not just the argmax
    assert scorer.score("Company beats earnings") == pytest.approx(0.65)


def test_finbert_skips_empty_text_and_truncates_long_text(monkeypatch):
    output = [[{"label": "neutral", "score": 1.0}]]
    calls = _fake_transformers(monkeypatch, output)
    scorer = sentiment.get_scorer("finbert")
    assert scorer.score("") == 0.0
    assert calls["texts"] == []  # empty text never reaches the model
    assert scorer.score("x" * 2000) == 0.0
    assert len(calls["texts"][0]) == 512
    assert calls["kwargs"] == {"truncation": True, "max_length": 512}  # and 512 tokens
