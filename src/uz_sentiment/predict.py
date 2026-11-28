"""Saqlangan baseline model bilan bashorat qilish (6-kundagi API shu modulga tayanadi).

Ishga tushirish: python -m uz_sentiment.predict "zo'r ekan, tez yetib keldi" ["boshqa matn" ...]
"""

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from uz_sentiment.config import BASELINE_MODEL_PATH, LABELS
from uz_sentiment.preprocess import detect_script, normalize_text

UNDETERMINED_MESSAGE: str = (
    "Matnda harf yo'q yoki u bo'sh, sentimentni aniqlab bo'lmadi. "
    "Model faqat harfli matnlarda o'qitilgan."
)


def ordered_proba(model: Any, texts: Any) -> np.ndarray:
    """predict_proba ustunlarini LABELS tartibiga keltiradi."""
    proba = model.predict_proba(texts)
    order = [list(model.classes_).index(label) for label in LABELS]
    return proba[:, order]


def is_predictable(normalized: str) -> bool:
    """Normallashtirilgan matnda lotin yoki kirill harfi bormi (aks holda bashorat ma'nosiz)."""
    return detect_script(normalized) != "other"


def _check_texts(texts: list[str]) -> None:
    """Kirish matnlar ro'yxati ekanini tekshiradi."""
    if isinstance(texts, str) or not isinstance(texts, list | tuple):
        raise TypeError("texts matnlar ro'yxati bo'lishi kerak, masalan: [\"zo'r ekan\"]")
    bad = [type(text).__name__ for text in texts if not isinstance(text, str)]
    if bad:
        raise TypeError(f"Barcha elementlar matn (str) bo'lishi kerak, topildi: {bad}")


class Predictor:
    """Xom matnlarni normallashtirib, sentiment sinfi va ehtimolliklarini qaytaradi."""

    def __init__(self, model: Any) -> None:
        if not hasattr(model, "predict_proba"):
            raise TypeError("Model predict_proba metodiga ega bo'lishi kerak (ehtimolliklar uchun)")
        self.model = model

    def predict(self, texts: list[str]) -> list[dict[str, Any]]:
        """Har bir matn uchun {"text", "label", "scores"} qaytaradi.

        Harfsiz yoki bo'sh matn uchun label va scores None bo'ladi, sababi "error" maydonida.
        """
        _check_texts(texts)
        normalized = [normalize_text(text) for text in texts]
        valid = [i for i, text in enumerate(normalized) if is_predictable(text)]
        results = [_undetermined(text) for text in texts]
        if valid:
            proba = ordered_proba(self.model, [normalized[i] for i in valid])
            for row, i in zip(proba, valid, strict=True):
                results[i] = _prediction(texts[i], row)
        return results


def _prediction(text: str, proba: np.ndarray) -> dict[str, Any]:
    """Bitta matn uchun natija lug'ati."""
    scores = {label: float(score) for label, score in zip(LABELS, proba, strict=True)}
    return {"text": text, "label": max(scores, key=scores.get), "scores": scores}


def _undetermined(text: str) -> dict[str, Any]:
    """Aniqlab bo'lmagan matn uchun natija lug'ati."""
    return {"text": text, "label": None, "scores": None, "error": UNDETERMINED_MESSAGE}


def load_model(path: Path = BASELINE_MODEL_PATH) -> Predictor:
    """Saqlangan modelni yuklaydi. Fayl bo'lmasa, uni qanday o'qitishni aytadi."""
    import joblib

    if not path.exists():
        raise FileNotFoundError(
            f"Model topilmadi: {path}. Avval modelni o'qiting: "
            "`python -m uz_sentiment.baseline` (yoki `make baseline`)."
        )
    return Predictor(joblib.load(path))


def _shorten(text: str, width: int) -> str:
    """Uzun matnni jadval uchun qisqartiradi."""
    return text if len(text) <= width else text[: width - 3] + "..."


def format_predictions(results: list[dict[str, Any]], width: int = 40) -> str:
    """Natijalarni konsol jadvaliga aylantiradi."""
    header = f"{'Matn':<{width}}  {'Sinf':<9} " + " ".join(f"{label:>9}" for label in LABELS)
    lines = [header, "-" * len(header)]
    for result in results:
        text = _shorten(result["text"].replace("\n", " "), width)
        if result["label"] is None:
            lines.append(f"{text:<{width}}  {'-':<9} aniqlab bo'lmadi (harf yo'q)")
            continue
        scores = " ".join(f"{result['scores'][label]:>9.3f}" for label in LABELS)
        lines.append(f"{text:<{width}}  {result['label']:<9} {scores}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    parser = argparse.ArgumentParser(description="Sharh sentimentini bashorat qiladi.")
    parser.add_argument("texts", nargs="+", help="Bir yoki bir nechta sharh matni")
    parser.add_argument("--model", type=Path, default=BASELINE_MODEL_PATH, help="Model fayli")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Matnlar uchun bashoratni jadval ko'rinishida chiqaradi."""
    args = parse_args(argv)
    try:
        predictor = load_model(args.model)
    except FileNotFoundError as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    print(format_predictions(predictor.predict(args.texts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
