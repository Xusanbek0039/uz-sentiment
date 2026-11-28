"""push_to_hub uchun tarmoqsiz testlar: model card va token tekshiruvi (yuklash yo'q)."""

import json
from pathlib import Path

import pytest

from uz_sentiment.transformer.push_to_hub import build_model_card, get_token, main


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "tahrirchi-base_sqrt"
    run_dir.mkdir()
    config = {
        "model_name": "tahrirchi/tahrirchi-bert-base",
        "max_length": 32,
        "lr": 2e-5,
        "batch_size": 32,
        "epochs": 3,
        "class_weighting": "sqrt",
    }
    (run_dir / "train_config.json").write_text(json.dumps(config), encoding="utf-8")
    return run_dir


def test_model_card_has_metadata_and_sections(tmp_path: Path) -> None:
    card = build_model_card(_run_dir(tmp_path), "Xusanbek0039/uz-sentiment-tahrirchi")
    assert card.startswith("---\nlanguage: uz\n")
    for field in (
        "license: mit",
        "base_model: tahrirchi/tahrirchi-bert-base",
        "pipeline_tag: text-classification",
        "risqaliyevds/uzbek-sentiment-analysis",
    ):
        assert field in card
    for section in ("## Natijalar", "## Cheklovlar", "## Foydalanish"):
        assert section in card
    assert 'load_model("Xusanbek0039/uz-sentiment-tahrirchi"' in card


def test_model_card_requires_train_config(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="train_config.json"):
        build_model_card(tmp_path, "a/b")


def test_missing_token_is_clear_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        get_token()
    assert main([str(_run_dir(tmp_path)), "a/b"]) == 1


def test_card_only_does_not_need_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    run_dir = _run_dir(tmp_path)
    assert main([str(run_dir), "a/b", "--card-only"]) == 0
    assert (run_dir / "README.md").is_file()
