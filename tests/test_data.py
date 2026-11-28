"""config va data modullari uchun tarmoqsiz testlar."""

import pandas as pd
import pytest

from uz_sentiment.config import stars_to_label
from uz_sentiment.data import add_labels, describe


@pytest.mark.parametrize(
    ("stars", "expected"),
    [(1, "negative"), (2, "negative"), (3, "neutral"), (4, "positive"), (5, "positive")],
)
def test_stars_to_label_maps_valid_values(stars: int, expected: str) -> None:
    assert stars_to_label(stars) == expected


@pytest.mark.parametrize("stars", [0, 6, -1])
def test_stars_to_label_rejects_out_of_range(stars: int) -> None:
    with pytest.raises(ValueError, match="1 dan 5 gacha"):
        stars_to_label(stars)


def _raw_frame(ratings: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "normalized_review_text": [f"sharh {i}" for i in range(len(ratings))],
            "rating": ratings,
        }
    )


def test_add_labels_maps_ratings() -> None:
    raw = _raw_frame(["very poor", "poor", "fair", "good", "excellent"])
    result = add_labels(raw)
    assert list(result.columns) == ["text", "stars", "label"]
    assert result["stars"].tolist() == [1, 2, 3, 4, 5]
    assert str(result["stars"].dtype) == "int8"
    assert result["label"].tolist() == [
        "negative",
        "negative",
        "neutral",
        "positive",
        "positive",
    ]
    assert result["text"].tolist() == raw["normalized_review_text"].tolist()


def test_add_labels_normalizes_whitespace_and_case() -> None:
    result = add_labels(_raw_frame(["Fair ", "  EXCELLENT", "Very Poor"]))
    assert result["stars"].tolist() == [3, 5, 1]
    assert result["label"].tolist() == ["neutral", "positive", "negative"]


def test_add_labels_rejects_unknown_rating() -> None:
    with pytest.raises(ValueError, match="Noma'lum reyting"):
        add_labels(_raw_frame(["good", "amazing"]))


def test_add_labels_rejects_missing_column() -> None:
    raw = pd.DataFrame({"normalized_review_text": ["yaxshi"]})
    with pytest.raises(ValueError, match="rating"):
        add_labels(raw)


def test_describe_reports_total_and_duplicates() -> None:
    df = pd.DataFrame(
        {
            "text": ["zo'r mahsulot", "zo'r mahsulot", "yomon", "zo'r mahsulot", "o'rtacha", ""],
            "label": ["positive", "positive", "negative", "positive", "neutral", "neutral"],
        }
    )
    report = describe(df)
    assert "Jami sharhlar: 6" in report
    assert "Takroriy matnlar: 2" in report
    assert "Bo'sh matnlar: 1" in report
