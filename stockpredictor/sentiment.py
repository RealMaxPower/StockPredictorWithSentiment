"""
Sentiment scoring and integration.

Two responsibilities, kept separate from networking so they are pure and testable:

1. Scoring text → a signed score in [-1, 1] (VADER by default; FinBERT optional).
2. Aggregating per-article scores into a *structured* ``SentimentResult`` that
   distinguishes "no news" from "neutral" and carries a confidence estimate.

The forecast adjustment (``apply_sentiment_tilt``) is bounded and decays over the
horizon, replacing the old unbounded ``forecast * (1 + sentiment)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import pandas as pd

from . import config

# Sample size at which we trust the mean fully.
_CONFIDENCE_FULL_N = 8
# Dispersion (std of per-article scores) at which we stop trusting it. Scorers use
# different parts of [-1, 1], so each declares its own ``max_dispersion``; this is
# VADER's, and the default for a scorer that declares none.
DEFAULT_MAX_DISPERSION = 0.5  # ~ std of VADER compound across mixed headlines


class Scorer(Protocol):
    """
    Anything that turns a piece of text into a signed sentiment in [-1, 1].

    Optional attributes: ``name`` (recorded with the run) and ``max_dispersion`` (see
    ``DEFAULT_MAX_DISPERSION``).
    """

    def score(self, text: str) -> float:  # pragma: no cover - protocol
        ...


# VADER's general-purpose word list scores these +1.2, as in "she shares her lunch". In
# stock news they name the security: "Apple shares fall" came out at +0.30.
_NO_TONE_IN_STOCK_NEWS = ("share", "shares")


class VaderScorer:
    """Default zero-dependency scorer wrapping vaderSentiment's analyzer.

    "share" and "shares" carry no tone here. An ``analyzer`` passed in is used as is.
    """

    name = "vader"
    max_dispersion = DEFAULT_MAX_DISPERSION

    def __init__(self, analyzer=None) -> None:
        if analyzer is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            analyzer = SentimentIntensityAnalyzer()
            for word in _NO_TONE_IN_STOCK_NEWS:
                analyzer.lexicon.pop(word, None)
        self._analyzer = analyzer

    def score(self, text: str) -> float:
        if not text:
            return 0.0
        return float(self._analyzer.polarity_scores(text)["compound"])


class FinBertScorer:
    """
    Finance-tuned scorer. Lazy-imports transformers/torch so the dependency stays
    optional. Signed score = P(positive) - P(negative).
    """

    name = "finbert"
    # FinBERT commits to scores near +/-1 where VADER hedges: on the same 1,500 public
    # financial headlines its scores spread 1.58x as wide (std 0.52 vs 0.33). VADER's
    # limit scaled by that ratio is 0.79 (95% bootstrap interval 0.75-0.83).
    max_dispersion = 0.8

    def __init__(self, model_name: str = "ProsusAI/finbert") -> None:
        try:
            from transformers import pipeline  # imported lazily on purpose
        except ImportError as exc:
            raise ImportError(
                "FinBERT scoring needs the optional 'finbert' extra (transformers + torch): "
                "pip install -e '.[finbert]'"
            ) from exc

        self._pipe = pipeline("text-classification", model=model_name, top_k=None)

    def score(self, text: str) -> float:
        if not text:
            return 0.0
        # Any: transformers annotates this as list[dict], but top_k=None nests one
        # list of label dicts per input. The model accepts 512 tokens, not characters:
        # emoji or CJK text can use a token each, plus two the tokenizer adds.
        output: Any = self._pipe(text[:512], truncation=True, max_length=512)
        scores = {d["label"].lower(): d["score"] for d in output[0]}
        return float(scores.get("positive", 0.0) - scores.get("negative", 0.0))


SCORERS = ("vader", "finbert")


def get_scorer(model: str = "vader", analyzer=None) -> Scorer:
    """
    Factory: select a scorer by name.

    Deliberately never substitutes one scorer for another. A silent fallback would
    produce VADER scores for a run that asked for FinBERT, and nothing downstream
    could tell them apart. So an unknown name raises ``ValueError`` and a missing
    FinBERT extra raises ``ImportError`` with the install command.
    """
    if model == "finbert":
        return FinBertScorer()
    if model == "vader":
        return VaderScorer(analyzer=analyzer)
    raise ValueError(f"Unknown sentiment model {model!r}; expected one of {SCORERS}")


@dataclass(frozen=True)
class SentimentResult:
    """Aggregated sentiment over a set of articles."""

    mean: float
    n_articles: int
    dispersion: float  # std of per-article scores
    confidence: float  # in [0, 1]

    @property
    def has_news(self) -> bool:
        return self.n_articles > 0

    @property
    def effective(self) -> float:
        """Mean shrunk toward zero by confidence — what actually drives the tilt."""
        return self.mean * self.confidence

    def label(self) -> str:
        if not self.has_news:
            return "no news"
        if self.mean > 0.05:
            return "positive"
        if self.mean < -0.05:
            return "negative"
        return "neutral"


def _confidence(n: int, dispersion: float, max_dispersion: float) -> float:
    """Confidence grows with sample size and shrinks as articles disagree."""
    if n <= 0:
        return 0.0
    size_factor = min(1.0, n / _CONFIDENCE_FULL_N)
    agreement = max(0.0, 1.0 - min(1.0, dispersion / max_dispersion))
    return float(size_factor * agreement)


def aggregate_sentiment(
    scores: Sequence[float], *, max_dispersion: float = DEFAULT_MAX_DISPERSION
) -> SentimentResult:
    """
    Turn per-article scores into a structured result. An empty sequence is a
    distinct "no news" state (confidence 0), NOT a neutral 0.0 reading.

    ``max_dispersion`` is the spread at which confidence reaches 0. Pass the limit of
    the scorer that produced ``scores``.
    """
    arr = np.asarray([s for s in scores if s is not None], dtype=float)
    if arr.size == 0:
        return SentimentResult(mean=0.0, n_articles=0, dispersion=0.0, confidence=0.0)
    mean = float(arr.mean())
    dispersion = float(arr.std(ddof=0))
    return SentimentResult(
        mean=mean,
        n_articles=int(arr.size),
        dispersion=dispersion,
        confidence=_confidence(int(arr.size), dispersion, max_dispersion),
    )


def score_articles(articles: Sequence[dict], scorer: Scorer) -> list[float]:
    """Score a list of article dicts (title + description) → list of scores."""
    out: list[float] = []
    for art in articles:
        title = art.get("title") or ""
        desc = art.get("description") or ""
        combined = f"{title}. {desc}".strip(". ")
        out.append(scorer.score(combined))
    return out


def apply_sentiment_tilt(
    forecast: pd.Series,
    sentiment: SentimentResult,
    cfg: config.AppConfig,
) -> pd.Series:
    """
    Nudge the forecast by a bounded, horizon-decaying sentiment tilt.

    factor[h] = 1 + clip(k * effective_sentiment, -max, +max) * exp(-h / tau)

    - Bounded: the month-1 effect is capped at +/- ``sentiment_max_adj``.
    - Decaying: 30-day-old headlines barely touch month 12.
    - Honest: "no news" (or a disabled tilt) returns the forecast unchanged.
    """
    if not cfg.sentiment_enabled or not sentiment.has_news:
        return forecast.copy()

    base = float(
        np.clip(
            cfg.sentiment_k * sentiment.effective,
            -cfg.sentiment_max_adj,
            cfg.sentiment_max_adj,
        )
    )
    if base == 0.0:
        return forecast.copy()

    horizons = np.arange(len(forecast))
    decay = np.exp(-horizons / cfg.sentiment_decay_tau)
    factors = 1.0 + base * decay
    return forecast * factors
