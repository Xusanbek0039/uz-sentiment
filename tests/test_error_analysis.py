"""error_analysis moduli uchun tez testlar: qoidalar, belgilar va inkor testi."""

import pandas as pd
import pytest

from uz_sentiment.baseline import build_classifier, build_features, build_pipeline
from uz_sentiment.error_analysis import (
    NEGATION_PAIRS,
    negation_test,
    predict_frame,
    review_sample,
    rule_category,
    top_features,
)

_VOCAB = {"juda", "yaxshi", "mahsulot", "ekan", "keldi", "tez", "rahmat"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("yomon emas", "negation"),
        ("umuman yoqmadi", "negation"),
        ("sifati zo'r lekin kech keldi", "mixed"),
        ("otlichno tovar", "russian"),
        ("zor", "short"),
        ("hammasi zo'r ekan mahsulot", "spelling"),
        ("juda yaxshi mahsulot ekan", "other"),
    ],
)
def test_rule_category(text: str, expected: str) -> None:
    assert rule_category(text, _VOCAB) == expected


@pytest.fixture(scope="module")
def model() -> object:
    texts = ["zo'r ekan", "juda yaxshi", "yomon ekan", "sifatsiz", "o'rtacha", "bo'ladi"] * 3
    labels = ["positive", "positive", "negative", "negative", "neutral", "neutral"] * 3
    pipeline = build_pipeline(
        build_features("word+char", min_df=1, max_features=None),
        build_classifier("logreg", c=10.0, class_weight="balanced"),
    )
    return pipeline.fit(texts, labels)


def test_top_features_per_class(model: object) -> None:
    features = top_features(model, n=3)
    assert set(features) == {"negative", "neutral", "positive"}
    assert set(features["positive"]) == {"word", "char"}
    assert len(features["positive"]["word"]) == 3


def test_negation_test_shape(model: object) -> None:
    result = negation_test(model)
    assert len(result) == len(NEGATION_PAIRS)
    assert result["flipped"].dtype == bool


def test_predict_frame_and_review_sample(model: object) -> None:
    df = pd.DataFrame({"text": ["zo'r ekan", "yomon ekan"], "label": ["negative", "negative"]})
    frame = predict_frame(model, df)
    assert {"true_label", "pred_label", "pred_proba", "p_positive"} <= set(frame.columns)
    sample = review_sample(frame[frame["true_label"] != frame["pred_label"]], n=5)
    assert list(sample.columns) == ["text", "true_label", "pred_label", "pred_proba", "category"]
