"""Transformer uchun ma'lumot: label xaritasi, token uzunligi o'lchovi, HF Dataset."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uz_sentiment.config import LABEL_COLUMN, LABELS, RANDOM_SEED, TEXT_COLUMN
from uz_sentiment.transformer.config import (
    CASING_PROBES,
    MAX_LENGTH_CAP,
    MAX_LENGTH_MULTIPLE,
    SUBSET_VAL_FRACTION,
    TOKEN_LENGTH_PERCENTILES,
)

LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: label for label, i in LABEL2ID.items()}


def encode_labels(labels: Sequence[str]) -> list[int]:
    """Matnli labellarni LABELS tartibidagi id'larga aylantiradi."""
    unknown = sorted(set(labels) - set(LABEL2ID))
    if unknown:
        raise ValueError(f"Noma'lum labellar: {unknown}. Mumkin: {list(LABELS)}")
    return [LABEL2ID[label] for label in labels]


# ---------------------------------------------------------------- token uzunligi


def token_lengths(tokenizer: Any, texts: Sequence[str]) -> np.ndarray:
    """Har bir matnning maxsus tokenlar bilan birga token soni (kesmasdan)."""
    encoded = tokenizer(list(texts), add_special_tokens=True, truncation=False)
    return np.array([len(ids) for ids in encoded["input_ids"]])


def measure_token_lengths(tokenizer: Any, texts: Sequence[str]) -> dict[str, float]:
    """Token uzunligining 50/90/95/99-persentili, o'rtachasi va maksimumi."""
    return length_stats(token_lengths(tokenizer, texts))


def length_stats(lengths: np.ndarray) -> dict[str, float]:
    """Tayyor uzunliklar massivi bo'yicha persentillar, o'rtacha va maksimum."""
    if lengths.size == 0:
        raise ValueError("Token uzunligini o'lchash uchun kamida bitta matn kerak")
    stats = {f"p{p}": float(np.percentile(lengths, p)) for p in TOKEN_LENGTH_PERCENTILES}
    stats["mean"] = float(lengths.mean())
    stats["max"] = int(lengths.max())
    return stats


def choose_max_length(stats: dict[str, float]) -> int:
    """99-persentilni qamrab oladigan, 8 ga karrali eng kichik qiymat (128 dan oshmaydi)."""
    p99 = stats["p99"]
    rounded = MAX_LENGTH_MULTIPLE * math.ceil(p99 / MAX_LENGTH_MULTIPLE)
    return int(min(max(rounded, MAX_LENGTH_MULTIPLE), MAX_LENGTH_CAP))


def casing_report(tokenizer: Any, probes: Sequence[str] = CASING_PROBES) -> dict[str, list[str]]:
    """Katta/kichik harfli so'zlar qanday tokenlarga bo'linishini ko'rsatadi."""
    return {text: tokenizer.tokenize(text) for text in probes}


def save_token_report(model_name: str, report: dict[str, Any], path: Path) -> None:
    """Tokenizer hisobotini JSON faylga yozadi (boshqa modellarniki saqlanib qoladi)."""
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    existing[model_name] = report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- dataset


def stratified_subset(df: pd.DataFrame, n: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Label bo'yicha stratified n ta qatorli kichik namuna (smoke test uchun)."""
    from sklearn.model_selection import train_test_split

    if n >= len(df):
        return df.reset_index(drop=True)
    subset, _ = train_test_split(df, train_size=n, stratify=df[LABEL_COLUMN], random_state=seed)
    return subset.reset_index(drop=True)


def subset_splits(
    train: pd.DataFrame, val: pd.DataFrame, n: int | None, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """--subset berilsa, train'dan n ta va val'dan n * SUBSET_VAL_FRACTION ta stratified namuna."""
    if n is None:
        return train, val
    val_size = max(int(n * SUBSET_VAL_FRACTION), len(LABELS) * 10)
    return stratified_subset(train, n, seed), stratified_subset(val, val_size, seed)


def to_dataset(df: pd.DataFrame, tokenizer: Any, max_length: int) -> Any:
    """DataFrame'ni tokenlangan HF Dataset'ga aylantiradi (padding'siz, collator to'ldiradi)."""
    from datasets import Dataset

    encoded = tokenizer(df[TEXT_COLUMN].tolist(), truncation=True, max_length=max_length)
    return Dataset.from_dict(
        {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": encode_labels(df[LABEL_COLUMN].tolist()),
        }
    )
