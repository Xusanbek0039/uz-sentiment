"""transformer.data va TrainConfig uchun testlar: soxta tokenizer bilan, tarmoqsiz."""

from pathlib import Path

import pandas as pd
import pytest

from uz_sentiment.config import LABELS
from uz_sentiment.transformer.config import TrainConfig, fast_fp16_available
from uz_sentiment.transformer.data import (
    ID2LABEL,
    LABEL2ID,
    casing_report,
    choose_max_length,
    encode_labels,
    measure_token_lengths,
    save_token_report,
    subset_splits,
)


class FakeTokenizer:
    """Har bir so'z = 1 token, boshiga va oxiriga 2 ta maxsus token qo'shadi."""

    def __call__(self, texts: list[str], add_special_tokens: bool = True, **_: object) -> dict:
        extra = 2 if add_special_tokens else 0
        return {"input_ids": [[0] * (len(text.split()) + extra) for text in texts]}

    def tokenize(self, text: str) -> list[str]:
        return text.lower().split()


def test_label_mapping_follows_labels_order() -> None:
    assert list(LABEL2ID) == list(LABELS)
    assert [ID2LABEL[i] for i in range(len(LABELS))] == list(LABELS)
    assert encode_labels(["positive", "negative", "neutral"]) == [2, 0, 1]
    with pytest.raises(ValueError, match="Noma'lum label"):
        encode_labels(["good"])


def test_measure_token_lengths_percentiles() -> None:
    # 1..100 so'zli matnlar -> 3..102 token
    texts = [" ".join(["s"] * n) for n in range(1, 101)]
    stats = measure_token_lengths(FakeTokenizer(), texts)
    assert stats["max"] == 102
    assert stats["p50"] == pytest.approx(52.5)
    assert stats["p99"] == pytest.approx(101.01)
    assert set(stats) == {"p50", "p90", "p95", "p99", "mean", "max"}


@pytest.mark.parametrize(
    ("p99", "expected"),
    [(20.0, 24), (24.0, 24), (24.1, 32), (3.0, 8), (127.0, 128), (300.0, 128)],
)
def test_choose_max_length_rule(p99: float, expected: int) -> None:
    chosen = choose_max_length({"p99": p99})
    assert chosen == expected
    assert chosen % 8 == 0 and chosen <= 128


def test_casing_report_and_save(tmp_path: Path) -> None:
    report = casing_report(FakeTokenizer(), ["Zo'r", "zo'r"])
    assert report == {"Zo'r": ["zo'r"], "zo'r": ["zo'r"]}
    path = tmp_path / "lengths.json"
    save_token_report("a", {"x": 1}, path)
    save_token_report("b", {"x": 2}, path)
    assert '"a"' in path.read_text(encoding="utf-8") and '"b"' in path.read_text(encoding="utf-8")


def test_subset_splits_are_stratified() -> None:
    labels = ["positive"] * 700 + ["negative"] * 200 + ["neutral"] * 100
    df = pd.DataFrame({"text": [f"m{i}" for i in range(1000)], "label": labels})
    train, val = subset_splits(df, df, 200)
    assert len(train) == 200 and len(val) == 50
    assert train["label"].value_counts().to_dict() == {
        "positive": 140,
        "negative": 40,
        "neutral": 20,
    }
    assert subset_splits(df, df, None)[0] is df


def test_train_config_run_id_and_validation() -> None:
    config = TrainConfig(model_name="tahrirchi/tahrirchi-bert-base", class_weighting="sqrt")
    assert config.run_id == "tahrirchi-base_sqrt"
    assert TrainConfig(model_name="xlm-roberta-base", subset=2000).run_id == (
        "xlmr-base_balanced_subset2000"
    )
    assert TrainConfig(model_name="xlm-roberta-base", class_weighting="sqrt", lr=1e-5).run_id == (
        "xlmr-base_sqrt_lr1e-05"
    )
    frozen = TrainConfig(
        model_name="xlm-roberta-base", class_weighting="sqrt", freeze_embeddings=True
    )
    assert frozen.run_id == "xlmr-base_sqrt_frozenemb"
    assert TrainConfig(fp16=False).resolved_fp16() is False
    with pytest.raises(ValueError, match="class_weighting"):
        TrainConfig(class_weighting="focal")


@pytest.mark.parametrize(
    ("available", "name", "capability", "expected"),
    [
        (False, "", (0, 0), False),
        (True, "NVIDIA GeForce GTX 1650", (7, 5), False),
        (True, "Tesla T4", (7, 5), True),
        (True, "Tesla P100-PCIE-16GB", (6, 0), False),
    ],
)
def test_fast_fp16_rule(
    monkeypatch: pytest.MonkeyPatch,
    available: bool,
    name: str,
    capability: tuple[int, int],
    expected: bool,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _=0: name)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _=0: capability)
    assert fast_fp16_available() is expected
    assert TrainConfig().resolved_fp16() is expected
    assert TrainConfig(fp16=True).resolved_fp16() is True


def test_freeze_word_embeddings_on_tiny_model() -> None:
    transformers = pytest.importorskip("transformers")
    from uz_sentiment.transformer.train import freeze_word_embeddings, trainable_parameters

    config = transformers.BertConfig(
        vocab_size=50,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
        num_labels=3,
    )
    model = transformers.BertForSequenceClassification(config)
    before = trainable_parameters(model)
    freeze_word_embeddings(model)
    assert not model.get_input_embeddings().weight.requires_grad
    assert before - trainable_parameters(model) == 50 * 8
