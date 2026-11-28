"""predict moduli uchun testlar: tmp_path'ga saqlangan kichik model bilan."""

from pathlib import Path

import joblib
import numpy as np
import pytest

from uz_sentiment.baseline import build_classifier, build_features, build_pipeline
from uz_sentiment.predict import (
    Predictor,
    TransformerClassifier,
    detect_backend,
    format_predictions,
    load_model,
    main,
)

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


# ---------------------------------------------------------------- backend aniqlash


def test_detect_backend_from_files(tmp_path: Path, model_path: Path) -> None:
    assert detect_backend(model_path) == "baseline"
    assert detect_backend(model_path.parent) == "baseline"
    hf_dir = tmp_path / "hf"
    hf_dir.mkdir()
    (hf_dir / "config.json").write_text("{}", encoding="utf-8")
    assert detect_backend(hf_dir) == "transformer"


def test_detect_backend_hub_id_and_errors(tmp_path: Path) -> None:
    assert detect_backend("Xusanbek0039/uz-sentiment-tahrirchi") == "transformer"
    with pytest.raises(FileNotFoundError, match="uz_sentiment.transformer.train"):
        detect_backend("models/transformer/yoq_run")
    with pytest.raises(FileNotFoundError):
        detect_backend(tmp_path / "yoq.joblib")
    empty = tmp_path / "bosh"
    empty.mkdir()
    with pytest.raises(ValueError, match="config.json"):
        detect_backend(empty)
    other = tmp_path / "model.pkl"
    other.write_bytes(b"x")
    with pytest.raises(ValueError, match="joblib"):
        detect_backend(other)


def test_load_model_rejects_unknown_backend(model_path: Path) -> None:
    with pytest.raises(ValueError, match="backend"):
        load_model(model_path, backend="onnx")


def test_load_model_missing_local_transformer(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Model topilmadi"):
        load_model(tmp_path / "run", backend="transformer")


# ---------------------------------------------------------------- transformer backend (mock)


class _FakeEncoding(dict):
    def to(self, device: str) -> "_FakeEncoding":
        return self


class _FakeTokenizer:
    """Har bir matn uchun bitta "token": matn uzunligi."""

    def __call__(self, texts: list[str], **_: object) -> _FakeEncoding:
        import torch

        return _FakeEncoding(input_ids=torch.tensor([[len(text)] for text in texts]))


def _fake_model(id2label: dict[int, str]) -> object:
    """Logitlari matn uzunligiga bog'liq soxta model: qisqa -> 1-chiqish, uzun -> 0-chiqish."""
    import torch

    class FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("Config", (), {"id2label": id2label})()

        def forward(self, input_ids: torch.Tensor) -> object:
            length = input_ids.float()
            logits = torch.cat([length - 5, 5 - length, torch.zeros_like(length)], dim=1)
            return type("Output", (), {"logits": logits})()

    return FakeModel()


def test_transformer_backend_orders_probabilities() -> None:
    pytest.importorskip("torch")
    # Model chiqishlari tartibi LABELS dan farq qiladi: 0=positive, 1=negative, 2=neutral
    model = _fake_model({0: "positive", 1: "negative", 2: "neutral"})
    classifier = TransformerClassifier(model, _FakeTokenizer(), batch_size=2, device="cpu")
    assert classifier.classes_ == ["positive", "negative", "neutral"]
    predictor = Predictor(classifier)
    results = predictor.predict(["juda zo'r mahsulot ekan", "yomon", "..."])
    assert results[0]["label"] == "positive"
    assert results[1]["label"] == "negative"
    assert results[2]["label"] is None
    for result in results[:2]:
        assert list(result["scores"]) == ["negative", "neutral", "positive"]
        assert sum(result["scores"].values()) == pytest.approx(1.0)


def test_transformer_predict_proba_keeps_input_order() -> None:
    pytest.importorskip("torch")
    model = _fake_model({0: "negative", 1: "neutral", 2: "positive"})
    classifier = TransformerClassifier(model, _FakeTokenizer(), batch_size=2, device="cpu")
    texts = ["uzunroq matn bu yerda", "qisqa", "o'rtacha matn", "ab"]
    proba = classifier.predict_proba(texts)
    single = np.vstack([classifier.predict_proba([text]) for text in texts])
    assert proba == pytest.approx(single)
