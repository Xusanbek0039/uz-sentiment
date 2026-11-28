"""Datasetni HuggingFace'dan yuklash, label qo'shish va statistikani chiqarish.

Ishga tushirish: python -m uz_sentiment.data [--output YO'L]
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from uz_sentiment.config import (
    HF_DATASET_ID,
    HF_SPLIT,
    LABEL_COLUMN,
    LABELS,
    RATING_TO_STARS,
    RAW_DATA_PATH,
    SOURCE_RATING_COLUMN,
    SOURCE_TEXT_COLUMN,
    STARS_COLUMN,
    TEXT_COLUMN,
    stars_to_label,
)


class DatasetDownloadError(RuntimeError):
    """Datasetni yuklab bo'lmaganda chiqadigan xato."""


def download_raw(dataset_id: str = HF_DATASET_ID) -> pd.DataFrame:
    """HuggingFace'dan datasetning train qismini DataFrame sifatida yuklaydi."""
    from datasets import load_dataset

    try:
        dataset = load_dataset(dataset_id, split=HF_SPLIT)
    except Exception as exc:
        raise DatasetDownloadError(
            f"'{dataset_id}' datasetini yuklab bo'lmadi. "
            f"Internet aloqasini va dataset nomini tekshiring. Sabab: {exc}"
        ) from exc
    return dataset.to_pandas()


def _check_columns(df: pd.DataFrame, required: list[str]) -> None:
    """Kerakli ustunlar mavjudligini tekshiradi."""
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"DataFrame'da kerakli ustunlar yo'q: {', '.join(missing)}. "
            f"Mavjud ustunlar: {', '.join(map(str, df.columns))}"
        )


def _normalize_ratings(ratings: pd.Series) -> pd.Series:
    """Reyting qiymatlaridagi chetki bo'sh joylarni olib tashlaydi va kichik harfga o'tkazadi."""
    return ratings.astype("string").str.strip().str.lower()


def _ratings_to_stars(ratings: pd.Series) -> pd.Series:
    """Normallashtirilgan reytinglarni yulduzlar soniga (int8) aylantiradi."""
    stars = ratings.map(RATING_TO_STARS)
    unknown_mask = stars.isna()
    if unknown_mask.any():
        unknown = sorted(ratings[unknown_mask].fillna("<bo'sh>").unique().tolist())
        raise ValueError(
            f"Noma'lum reyting qiymatlari topildi: {unknown}. "
            f"Ruxsat etilgan qiymatlar: {list(RATING_TO_STARS)}"
        )
    return stars.astype("int8")


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Manba DataFrame'dan `text`, `stars` va `label` ustunli yangi DataFrame yaratadi."""
    _check_columns(df, [SOURCE_TEXT_COLUMN, SOURCE_RATING_COLUMN])
    stars = _ratings_to_stars(_normalize_ratings(df[SOURCE_RATING_COLUMN]))
    return pd.DataFrame(
        {
            TEXT_COLUMN: df[SOURCE_TEXT_COLUMN].to_numpy(),
            STARS_COLUMN: stars.to_numpy(),
            LABEL_COLUMN: [stars_to_label(int(value)) for value in stars],
        }
    )


def _empty_text_mask(texts: pd.Series) -> pd.Series:
    """Bo'sh (NaN yoki faqat bo'sh joydan iborat) matnlar uchun maska qaytaradi."""
    return (texts.isna() | (texts.astype("string").str.strip() == "")).astype(bool)


def _count_duplicates(texts: pd.Series) -> int:
    """Bo'sh bo'lmagan matnlar orasida avval uchragan matnni takrorlovchi qatorlar soni."""
    non_empty = texts[~_empty_text_mask(texts)]
    return int(non_empty.duplicated(keep="first").sum())


def _format_label_distribution(labels: pd.Series) -> list[str]:
    """Sinflar taqsimotini son va foiz ko'rinishidagi satrlarga aylantiradi."""
    total = len(labels)
    counts = labels.value_counts()
    lines = []
    for label in LABELS:
        count = int(counts.get(label, 0))
        share = 100 * count / total if total else 0.0
        lines.append(f"  {label:<9} {count:>8} ({share:5.2f}%)")
    return lines


def _format_word_stats(texts: pd.Series) -> list[str]:
    """So'zlar soni bo'yicha median, 95-persentil va maksimumni satrlarga aylantiradi."""
    word_counts = texts.fillna("").astype(str).str.split().str.len()
    if word_counts.empty:
        return ["  ma'lumot yo'q"]
    return [
        f"  median:        {word_counts.median():.1f}",
        f"  95-persentil:  {word_counts.quantile(0.95):.1f}",
        f"  max:           {int(word_counts.max())}",
    ]


def describe(df: pd.DataFrame) -> str:
    """Label qo'shilgan DataFrame bo'yicha matnli statistika qaytaradi."""
    _check_columns(df, [TEXT_COLUMN, LABEL_COLUMN])
    texts = df[TEXT_COLUMN]
    lines = [
        f"Jami sharhlar: {len(df)}",
        "Sinflar taqsimoti:",
        *_format_label_distribution(df[LABEL_COLUMN]),
        "So'zlar soni:",
        *_format_word_stats(texts),
        f"Takroriy matnlar: {_count_duplicates(texts)}",
        f"Bo'sh matnlar: {int(_empty_text_mask(texts).sum())}",
    ]
    return "\n".join(lines)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    """DataFrame'ni parquet faylga saqlaydi, kerak bo'lsa papkani yaratadi."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    parser = argparse.ArgumentParser(
        description="Uzum Market sharhlari datasetini yuklab, label qo'shib saqlaydi."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DATA_PATH,
        help=f"Parquet fayl yo'li (standart: {RAW_DATA_PATH})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Datasetni yuklaydi, label qo'shadi, saqlaydi va statistikani chiqaradi."""
    args = parse_args(argv)
    print(f"'{HF_DATASET_ID}' yuklanmoqda...")
    try:
        raw = download_raw(HF_DATASET_ID)
    except DatasetDownloadError as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    labeled = add_labels(raw)
    save_parquet(labeled, args.output)
    print(f"Saqlandi: {args.output}")
    print(describe(labeled))
    return 0


if __name__ == "__main__":
    sys.exit(main())
