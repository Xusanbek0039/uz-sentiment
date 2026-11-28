"""predict moduli uchun testlar: tmp_path'ga saqlangan kichik model bilan."""

from pathlib import Path

import joblib
import pytest

from uz_sentiment.baseline import build_classifier, build_features, build_pipeline
from uz_sentiment.predict import Predictor, format_predictions, load_model, main

_TRAIN: dict[str, list[str]] = {
    "positive": ["zo'r ekan", "juda yaxshi", "ajoyib", "rahmat zo'r", "super sifat"],
    "negative": ["yomon ekan", "buzilgan", "sifatsiz", "umuman yomon", "pulga achinaman"],
    "neutral": ["o'rtacha", "normalni", "bo'ladi", "o'rtacha ekan", "narxiga yarasha"],
}


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    texts = [text for phrases in _TRAIN.values() for text in phrases] * 2
    labels = [label for label, phrases in _TRAIN.items() for _ in phrases] * 2
    model = build_pipeline(
        build_features("word+char", min_df=1, max_features=None),
        build_classifier("logreg", c=10.0, class_weight="balanced"),
    )
    model.fit(texts, labels)
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(model, path)
    return path


def test_predict_returns_label_and_scores(model_path: Path) -> None:
    results = load_model(model_path).predict(["zo'r ekan", "yomon ekan"])
    assert [result["label"] for result in results] == ["positive", "negative"]
    for result in results:
        assert set(result["scores"]) == {"negative", "neutral", "positive"}
        assert sum(result["scores"].values()) == pytest.approx(1.0)


def test_predict_normalizes_raw_text(model_path: Path) -> None:
    predictor = load_model(model_path)
    raw = predictor.predict(["  ZÒR   EKAAAN  "])[0]
    clean = predictor.predict(["zo'r ekaan"])[0]
    assert raw["text"] == "  ZÒR   EKAAAN  "
    assert raw["scores"] == pytest.approx(clean["scores"])


@pytest.mark.parametrize("text", ["", "   ", "...", "123 !!!"])
def test_predict_marks_non_text_as_undetermined(model_path: Path, text: str) -> None:
    results = load_model(model_path).predict([text, "zo'r ekan"])
    assert results[0]["label"] is None
    assert results[0]["scores"] is None
    assert "aniqlab bo'lmadi" in results[0]["error"]
    assert results[1]["label"] == "positive"


def test_predict_rejects_plain_string(model_path: Path) -> None:
    with pytest.raises(TypeError, match="ro'yxati"):
        load_model(model_path).predict("zo'r ekan")


def test_load_model_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="uz_sentiment.baseline"):
        load_model(tmp_path / "yoq.joblib")


def test_predictor_requires_proba() -> None:
    with pytest.raises(TypeError, match="predict_proba"):
        Predictor(object())


def test_format_and_cli(model_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    table = format_predictions(load_model(model_path).predict(["zo'r ekan", "..."]))
    assert "positive" in table and "aniqlab bo'lmadi" in table
    assert main(["zo'r ekan", "--model", str(model_path)]) == 0
    assert "positive" in capsys.readouterr().out
    assert main(["zo'r ekan", "--model", str(model_path.parent / "yoq.joblib")]) == 1
