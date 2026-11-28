"""Saqlangan model bilan bashorat qilish (6-kundagi API shu modulga tayanadi).

Ikki backend: "baseline" (joblib, TF-IDF) va "transformer" (lokal papka yoki HF Hub ID).
Ikkalasi ham bir xil `Predictor` interfeysi orqali ishlaydi.

Ishga tushirish:
    python -m uz_sentiment.predict "zo'r ekan, tez yetib keldi" ["boshqa matn" ...]
    python -m uz_sentiment.predict --backend transformer --model models/transformer/<run_id> "zo'r"
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from uz_sentiment.config import BASELINE_MODEL_PATH, LABELS
from uz_sentiment.evaluate import align_proba
from uz_sentiment.preprocess import detect_script, normalize_text
from uz_sentiment.transformer.config import INFERENCE_BATCH_SIZE, MAX_LENGTH_CAP

BACKENDS: tuple[str, ...] = ("baseline", "transformer")
BASELINE_FILENAME: str = "model.joblib"
HF_CONFIG_FILENAME: str = "config.json"
TRAIN_CONFIG_FILENAME: str = "train_config.json"
_HUB_ID_PATTERN = re.compile(r"^[\w.-]+/[\w.-]+$")

UNDETERMINED_MESSAGE: str = (
    "Matnda harf yo'q yoki u bo'sh, sentimentni aniqlab bo'lmadi. "
    "Model faqat harfli matnlarda o'qitilgan."
)


def ordered_proba(model: Any, texts: Any) -> np.ndarray:
    """Model ehtimolliklarini LABELS tartibida qaytaradi."""
    return align_proba(model.predict_proba(texts), model.classes_)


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


# ---------------------------------------------------------------- transformer backend


class TransformerClassifier:
    """HF modelni sklearn'ga o'xshash interfeysga o'raydi: `classes_` va `predict_proba`.

    Model bir marta yuklanadi va qayta ishlatiladi. Inference batch'larda, `torch.no_grad()`
    ostida, CUDA bo'lsa GPU'da bajariladi.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_length: int = MAX_LENGTH_CAP,
        batch_size: int = INFERENCE_BATCH_SIZE,
        device: str | None = None,
    ) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size

    @property
    def classes_(self) -> list[str]:
        """Model chiqishlari tartibidagi sinf nomlari (config.id2label dan)."""
        id2label = self.model.config.id2label
        return [id2label[i] for i in range(len(id2label))]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Softmax ehtimolliklar, ustunlar `classes_` tartibida.

        Matnlar uzunligi bo'yicha saralanib batch'lanadi (padding kamroq), natija asl tartibda.
        """
        texts = list(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        proba = np.zeros((len(texts), len(self.classes_)))
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            proba[batch] = self._batch_proba([texts[i] for i in batch])
        return proba

    def _batch_proba(self, texts: list[str]) -> np.ndarray:
        """Bitta batch uchun ehtimolliklar (padding faqat batch ichida)."""
        import torch

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = self.model(**encoded).logits
        return torch.softmax(logits.float(), dim=-1).cpu().numpy()

    @classmethod
    def from_pretrained(
        cls, path_or_id: str | Path, device: str | None = None
    ) -> "TransformerClassifier":
        """Lokal papka yoki HF Hub ID'dan model va tokenizer'ni yuklaydi."""
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "Transformer backend uchun qo'shimcha kutubxonalar kerak: "
                'pip install -e ".[transformer]"'
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(str(path_or_id))
        model = AutoModelForSequenceClassification.from_pretrained(str(path_or_id))
        return cls(model, tokenizer, trained_max_length(path_or_id), device=device)


def trained_max_length(path_or_id: str | Path) -> int:
    """O'qitishda ishlatilgan max_length (train_config.json bo'lmasa, MAX_LENGTH_CAP)."""
    config_path = Path(path_or_id) / TRAIN_CONFIG_FILENAME
    if config_path.is_file():
        return int(json.loads(config_path.read_text(encoding="utf-8"))["max_length"])
    return MAX_LENGTH_CAP


# ---------------------------------------------------------------- yuklash


def detect_backend(path_or_id: str | Path) -> str:
    """Backend'ni yo'l tarkibidan aniqlaydi.

    .joblib fayl yoki ichida model.joblib bor papka -> "baseline";
    ichida config.json bor papka yoki "egasi/nomi" ko'rinishidagi HF Hub ID -> "transformer".
    """
    path = Path(path_or_id)
    if path.is_file():
        if path.suffix == ".joblib":
            return "baseline"
        raise ValueError(f"Noma'lum model fayli: {path}. Kutilgan: .joblib yoki model papkasi")
    if path.is_dir():
        if (path / BASELINE_FILENAME).is_file():
            return "baseline"
        if (path / HF_CONFIG_FILENAME).is_file():
            return "transformer"
        raise ValueError(f"{path} papkasida na {BASELINE_FILENAME}, na {HF_CONFIG_FILENAME} bor")
    if _looks_like_hub_id(str(path_or_id)):
        return "transformer"
    raise FileNotFoundError(_missing_model_message(path_or_id))


def _looks_like_hub_id(value: str) -> bool:
    """ "egasi/nomi" ko'rinishidagi HF Hub ID (lokal yo'l yoki .joblib emas)."""
    local_prefixes = (".", "/", "\\", "models", "data", "reports")
    return (
        _HUB_ID_PATTERN.match(value) is not None
        and not value.endswith(".joblib")
        and not value.startswith(local_prefixes)
    )


def _missing_model_message(path_or_id: str | Path) -> str:
    """Model topilmaganda uni qanday o'qitishni aytadigan xabar."""
    return (
        f"Model topilmadi: {path_or_id}. Avval modelni o'qiting: "
        "`python -m uz_sentiment.baseline` (yoki `make baseline`) yoki "
        "`python -m uz_sentiment.transformer.train` (yoki `make train-transformer`)."
    )


def load_model(
    path_or_id: str | Path = BASELINE_MODEL_PATH, backend: str | None = None
) -> Predictor:
    """Modelni bir marta yuklab, qayta ishlatiladigan Predictor qaytaradi.

    backend berilmasa, `detect_backend` bilan aniqlanadi.
    """
    if backend is not None and backend not in BACKENDS:
        raise ValueError(f"Noma'lum backend: {backend!r}. Mumkin: {BACKENDS}")
    backend = backend or detect_backend(path_or_id)
    if backend == "baseline":
        return Predictor(_load_baseline(Path(path_or_id)))
    return Predictor(_load_transformer(path_or_id))


def _load_baseline(path: Path) -> Any:
    """joblib modelini yuklaydi (fayl yoki ichida model.joblib bor papka)."""
    import joblib

    file = path / BASELINE_FILENAME if path.is_dir() else path
    if not file.is_file():
        raise FileNotFoundError(_missing_model_message(path))
    return joblib.load(file)


def _load_transformer(path_or_id: str | Path) -> TransformerClassifier:
    """Transformer modelini yuklaydi: lokal papka bo'lmasa, HF Hub ID deb qabul qilinadi."""
    if not Path(path_or_id).is_dir() and not _looks_like_hub_id(str(path_or_id)):
        raise FileNotFoundError(_missing_model_message(path_or_id))
    return TransformerClassifier.from_pretrained(path_or_id)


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
    parser.add_argument(
        "--model", default=str(BASELINE_MODEL_PATH), help="Model fayli, papkasi yoki HF Hub ID"
    )
    parser.add_argument(
        "--backend", choices=BACKENDS, default=None, help="Berilmasa, model yo'lidan aniqlanadi"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Matnlar uchun bashoratni jadval ko'rinishida chiqaradi."""
    args = parse_args(argv)
    try:
        predictor = load_model(args.model, args.backend)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    print(format_predictions(predictor.predict(args.texts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
