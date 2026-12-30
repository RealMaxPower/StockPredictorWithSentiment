"""json_safe must turn whatever numerical code hands it into strict JSON."""

from __future__ import annotations

import json
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from stockpredictor.serialization import json_safe


def _dumps(value):
    return json.dumps(json_safe(value), allow_nan=False)


def test_plain_values_pass_through_unchanged():
    payload = {"a": 1, "b": 2.5, "c": "text", "d": None, "e": True, "f": [1, (2, 3)]}
    assert json_safe(payload) == {**payload, "f": [1, [2, 3]]}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), np.float64("nan"), -np.inf])
def test_non_finite_numbers_become_null(bad):
    assert json_safe({"x": bad}) == {"x": None}


def test_numpy_scalars_become_builtins():
    out = json_safe({"flag": np.bool_(True), "n": np.int64(3), "x": np.float32(0.5)})
    assert out == {"flag": True, "n": 3, "x": 0.5}
    assert type(out["flag"]) is bool and type(out["n"]) is int and type(out["x"]) is float


def test_arrays_and_series_become_lists_with_nulls():
    assert json_safe(np.array([1.0, np.nan, 3.0])) == [1.0, None, 3.0]
    assert json_safe(pd.Series([1.5, np.inf])) == [1.5, None]
    assert json_safe(np.array([[1, 2], [3, 4]])) == [[1, 2], [3, 4]]
    assert json_safe(np.array([True, False])) == [True, False]


def test_dates_become_iso_strings_and_nat_becomes_null():
    out = json_safe(
        {
            "stamp": pd.Timestamp("2024-01-31"),
            "day": date(2024, 1, 31),
            "moment": datetime(2024, 1, 31, 12, 30),
            "missing": pd.NaT,
            "index": pd.date_range("2024-01-31", periods=2, freq="ME"),
        }
    )
    assert out == {
        "stamp": "2024-01-31T00:00:00",
        "day": "2024-01-31",
        "moment": "2024-01-31T12:30:00",
        "missing": None,
        "index": ["2024-01-31T00:00:00", "2024-02-29T00:00:00"],
    }


def test_result_always_serializes_as_strict_json():
    payload = {
        "ok": np.bool_(False),
        "values": np.array([1.0, np.nan]),
        "when": pd.Timestamp("2024-01-31"),
        "nested": [{"score": np.float64("inf")}],
        1: "non-string keys are stringified",
    }
    text = _dumps(payload)
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["1"] == "non-string keys are stringified"


def test_input_is_not_mutated():
    values = np.array([1.0, np.nan])
    payload = {"values": values}
    json_safe(payload)
    assert payload["values"] is values and np.isnan(values[1])
