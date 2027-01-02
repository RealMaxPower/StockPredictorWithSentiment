"""
Live FinBERT check: real transformers + torch + the ProsusAI/finbert weights.

Opt-in because the first run downloads ~440 MB. It runs only when
``STOCKPREDICTOR_LIVE_FINBERT=1``, which the dedicated ``finbert`` CI job sets.
With the flag set, a missing extra is a failure rather than a skip, so that job
cannot pass without actually exercising the model.
"""

from __future__ import annotations

import os

import pytest

from stockpredictor import sentiment

pytestmark = pytest.mark.skipif(
    os.getenv("STOCKPREDICTOR_LIVE_FINBERT") != "1",
    reason="live FinBERT check is opt-in (set STOCKPREDICTOR_LIVE_FINBERT=1)",
)


@pytest.fixture(scope="module")
def scorer():
    return sentiment.get_scorer("finbert")


@pytest.mark.parametrize(
    ("text", "low", "high"),
    [
        ("Company beats earnings expectations, shares surge", 0.3, 1.0),
        ("Company files for bankruptcy amid fraud probe", -1.0, -0.3),
        ("The annual shareholder meeting is scheduled for Tuesday", -0.3, 0.3),
    ],
)
def test_finbert_scores_have_the_expected_sign(scorer, text, low, high):
    assert low <= scorer.score(text) <= high


def test_text_with_more_tokens_than_the_model_accepts(scorer):
    # One token per character: 512 characters become 514 tokens, over the model's limit.
    assert -1.0 <= scorer.score("株" * 600) <= 1.0


def test_one_bad_headline_does_not_cancel_nine_good_ones(scorer):
    good = [
        "Company beats earnings expectations, shares surge",
        "Quarterly revenue rises 20% on strong demand",
        "Company raises full-year profit guidance",
        "Analysts upgrade the stock after record sales",
        "Operating margin improves for a third straight quarter",
        "Company wins major multi-year contract",
        "Net income doubles from a year earlier",
        "Shares climb as new product sells out",
        "Company increases dividend after strong cash flow",
    ]
    bad = "Company files for bankruptcy amid fraud probe"
    scores = [scorer.score(text) for text in [*good, bad]]
    res = sentiment.aggregate_sentiment(scores, max_dispersion=scorer.max_dispersion)
    assert res.effective > 0.05
