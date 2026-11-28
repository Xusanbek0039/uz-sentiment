"""Matnni normallashtirish, takrorlarni olib tashlash va stratified train/val/test bo'linishi.

Ishga tushirish: python -m uz_sentiment.preprocess
"""

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from uz_sentiment.config import (
    DATA_STATS_PATH,
    LABEL_COLUMN,
    LABELS,
    N_OCCURRENCES_COLUMN,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_DATA_PATH,
    SCRIPT_COLUMN,
    SCRIPTS,
    SPLIT_NAMES,
    TEST_FRACTION,
    TEXT_COLUMN,
    VAL_FRACTION,
)
from uz_sentiment.data import check_columns, save_parquet

URL_TOKEN: str = "<url>"

# O'zbekcha o' va g' harflarida ishlatiladigan barcha apostrof turlari
_APOSTROPHE_VARIANTS: str = "ʻʼ‘’`´′"  # ʻ ʼ ‘ ’ ` ´ ′
_APOSTROPHE_TABLE: dict[int, str] = {ord(char): "'" for char in _APOSTROPHE_VARIANTS}

# o' va g' harflarining muqobil yozilishlari (faqat harf almashadi, so'z o'zgarmaydi)
_O_VARIANTS: str = "òóôŏōõ"  # ò ó ô ŏ ō õ
_G_VARIANTS: str = "ğǵĝ"  # ğ ǵ ĝ
_LETTER_VARIANT_TABLE: dict[int, str] = {
    **{ord(char): "o'" for char in _O_VARIANTS},
    **{ord(char): "g'" for char in _G_VARIANTS},
}

_URL_PATTERN: re.Pattern[str] = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_REPEATED_LETTER_PATTERN: re.Pattern[str] = re.compile(r"([^\W\d_])\1{2,}")
_WHITESPACE_PATTERN: re.Pattern[str] = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Matnni bir xil ko'rinishga keltiradi. Emoji va tinish belgilari saqlanadi.

    "zòr" kabi muqobil harflar o' / g' ga keltiriladi, lekin "zor" / "zur" kabi
    so'z variantlari birxillashtirilmaydi.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_APOSTROPHE_TABLE)
    text = _URL_PATTERN.sub(URL_TOKEN, text)
    text = text.lower()
    text = text.translate(_LETTER_VARIANT_TABLE)
    text = _REPEATED_LETTER_PATTERN.sub(r"\1\1", text)
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def _letter_script(char: str) -> str | None:
    """Harfning yozuvini ("latin" yoki "cyrillic") qaytaradi, boshqa holatda None."""
    name = unicodedata.name(char, "")
    if name.startswith("LATIN"):
        return "latin"
    if name.startswith("CYRILLIC"):
        return "cyrillic"
    return None


def detect_script(text: str) -> str:
    """Matn yozuvini aniqlaydi: "latin", "cyrillic", "mixed" yoki "other".

    `<url>` tokeni hisobga olinmaydi. Lotin yoki kirill harfi bo'lmasa "other" qaytadi.
    """
    letters = (char for char in text.replace(URL_TOKEN, " ") if char.isalpha())
    found = {script for script in map(_letter_script, letters) if script is not None}
    if found == {"latin", "cyrillic"}:
        return "mixed"
    if found:
        return found.pop()
    return "other"


def _label_counts(texts: pd.Series, labels: pd.Series) -> pd.DataFrame:
    """Har bir unikal matn uchun har bir sinf necha marta uchraganini hisoblaydi."""
    frame = pd.DataFrame({TEXT_COLUMN: texts, LABEL_COLUMN: labels})
    counts = frame.groupby([TEXT_COLUMN, LABEL_COLUMN]).size().unstack(fill_value=0)
    return counts.reindex(columns=list(LABELS), fill_value=0)


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normallashtirilgan matn bo'yicha takrorlarni birlashtiradi.

    Label ko'pchilik ovozi bilan tanlanadi, teng ovozli matnlar olib tashlanadi.
    Natija ustunlari: `text`, `label`, `n_occurrences`, `script`.
    """
    check_columns(df, [TEXT_COLUMN, LABEL_COLUMN])
    normalized = df[TEXT_COLUMN].fillna("").astype(str).map(normalize_text)
    empty_mask = normalized == ""
    counts = _label_counts(normalized[~empty_mask], df.loc[~empty_mask, LABEL_COLUMN])

    occurrences = counts.sum(axis=1)
    is_tie = counts.eq(counts.max(axis=1), axis=0).sum(axis=1) > 1
    is_conflicting = (counts > 0).sum(axis=1) > 1
    kept = counts[~is_tie]

    result = pd.DataFrame(
        {
            TEXT_COLUMN: kept.index.to_numpy(),
            LABEL_COLUMN: kept.idxmax(axis=1).to_numpy(),
            N_OCCURRENCES_COLUMN: occurrences[~is_tie].to_numpy(dtype="int64"),
        }
    )
    result[SCRIPT_COLUMN] = result[TEXT_COLUMN].map(detect_script)
    stats = {
        "input_rows": len(df),
        "empty_after_normalization": int(empty_mask.sum()),
        "duplicate_rows": int((~empty_mask).sum() - len(counts)),
        "unique_texts": len(counts),
        "conflicting_texts": int(is_conflicting.sum()),
        "tie_removed_texts": int(is_tie.sum()),
        "output_rows": len(result),
    }
    return result, stats


def drop_non_text(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Harfsiz ("other" yozuvli) matnlarni olib tashlaydi, ular sentiment emas, shovqin.

    Natija: tozalangan DataFrame va olib tashlangan qatorlar soni.
    """
    check_columns(df, [SCRIPT_COLUMN])
    is_non_text = df[SCRIPT_COLUMN] == "other"
    return df[~is_non_text].reset_index(drop=True), int(is_non_text.sum())


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Deduplikatsiya va harfsiz matnlarni olib tashlashni ketma-ket bajaradi.

    Natija: deduplikatsiyadan keyingi DataFrame, yakuniy toza DataFrame va statistika.
    """
    deduplicated, stats = deduplicate(df)
    cleaned, non_text_removed = drop_non_text(deduplicated)
    stats = {**stats, "non_text_removed": non_text_removed, "final_rows": len(cleaned)}
    return deduplicated, cleaned, stats


def _stratified_split(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """DataFrame'ni label bo'yicha stratified ikki qismga bo'ladi."""
    from sklearn.model_selection import train_test_split

    try:
        first, second = train_test_split(
            df, test_size=test_size, stratify=df[LABEL_COLUMN], random_state=seed
        )
    except ValueError as exc:
        raise ValueError(
            "Stratified bo'lishning iloji bo'lmadi: har bir sinfda yetarli misol bo'lishi "
            f"kerak. Sabab: {exc}"
        ) from exc
    return first.reset_index(drop=True), second.reset_index(drop=True)


def _assert_no_overlap(splits: dict[str, pd.DataFrame]) -> None:
    """Bo'linmalar orasida umumiy matn yo'qligini tekshiradi."""
    names = list(splits)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = set(splits[first][TEXT_COLUMN]) & set(splits[second][TEXT_COLUMN])
            assert not shared, (
                f"'{first}' va '{second}' bo'linmalarida {len(shared)} ta umumiy matn bor"
            )


def split(df: pd.DataFrame, seed: int = RANDOM_SEED) -> dict[str, pd.DataFrame]:
    """Label bo'yicha stratified 80/10/10 train/val/test bo'linmalarini qaytaradi."""
    check_columns(df, [TEXT_COLUMN, LABEL_COLUMN])
    holdout_fraction = VAL_FRACTION + TEST_FRACTION
    train, holdout = _stratified_split(df, holdout_fraction, seed)
    val, test = _stratified_split(holdout, TEST_FRACTION / holdout_fraction, seed)
    splits = dict(zip(SPLIT_NAMES, (train, val, test), strict=True))
    _assert_no_overlap(splits)
    return splits


def _count_with_percent(values: pd.Series, categories: tuple[str, ...]) -> dict[str, Any]:
    """Kategoriyalar bo'yicha son va foizni lug'at ko'rinishida qaytaradi."""
    total = len(values)
    counts = values.value_counts()
    return {
        category: {
            "count": int(counts.get(category, 0)),
            "percent": round(100 * int(counts.get(category, 0)) / total, 2) if total else 0.0,
        }
        for category in categories
    }


def build_stats(
    dedup_stats: dict[str, int], deduplicated: pd.DataFrame, splits: dict[str, pd.DataFrame]
) -> dict[str, Any]:
    """Deduplikatsiya, bo'linmalar va yozuv turlari statistikasini bitta lug'atga yig'adi.

    Yozuv turlari harfsiz matnlar olib tashlanishidan oldingi holat bo'yicha hisoblanadi.
    """
    return {
        "deduplication": dedup_stats,
        "splits": {
            name: {
                "total": len(part),
                "labels": _count_with_percent(part[LABEL_COLUMN], LABELS),
            }
            for name, part in splits.items()
        },
        "scripts": _count_with_percent(deduplicated[SCRIPT_COLUMN], SCRIPTS),
    }


def _format_count(entry: dict[str, Any]) -> str:
    """Son va foizni jadval katagi uchun satrga aylantiradi."""
    return f"{entry['count']:>7} ({entry['percent']:5.2f}%)"


def format_stats(stats: dict[str, Any]) -> str:
    """Statistikani konsol uchun o'qilishi oson jadvalga aylantiradi."""
    lines = ["Deduplikatsiya:"]
    lines += [f"  {key:<27} {value:>8}" for key, value in stats["deduplication"].items()]
    header = f"  {'':<6} {'jami':>7}  " + "  ".join(f"{label:<16}" for label in LABELS)
    lines += ["", "Bo'linmalar:", header]
    for name, part in stats["splits"].items():
        cells = "  ".join(_format_count(part["labels"][label]) for label in LABELS)
        lines.append(f"  {name:<6} {part['total']:>7}  {cells}")
    lines += ["", "Yozuv turlari:"]
    lines += [f"  {name:<9} {_format_count(entry)}" for name, entry in stats["scripts"].items()]
    return "\n".join(lines)


def save_stats(stats: dict[str, Any], path: Path) -> None:
    """Statistikani JSON faylga yozadi."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_raw(path: Path) -> pd.DataFrame:
    """Xom parquet faylni o'qiydi. Fayl yo'q bo'lsa tushunarli xato beradi."""
    if not path.exists():
        raise FileNotFoundError(
            f"Xom ma'lumot topilmadi: {path}. "
            "Avval `python -m uz_sentiment.data` buyrug'ini ishga tushiring."
        )
    return pd.read_parquet(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    parser = argparse.ArgumentParser(
        description="Sharhlarni tozalaydi, takrorlarni olib tashlaydi va train/val/test'ga bo'ladi."
    )
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="Xom parquet fayl")
    parser.add_argument(
        "--output-dir", type=Path, default=PROCESSED_DIR, help="Bo'linmalar saqlanadigan papka"
    )
    parser.add_argument("--stats", type=Path, default=DATA_STATS_PATH, help="Statistika JSON fayli")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Tasodifiylik urug'i")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Xom ma'lumotni tozalaydi, bo'ladi, saqlaydi va statistikani chiqaradi."""
    args = parse_args(argv)
    try:
        raw = load_raw(args.input)
    except FileNotFoundError as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    print(f"O'qildi: {args.input} ({len(raw)} qator). Tozalanmoqda...")
    deduplicated, cleaned, dedup_stats = clean(raw)
    splits = split(cleaned, seed=args.seed)
    for name, part in splits.items():
        save_parquet(part, args.output_dir / f"{name}.parquet")
    stats = build_stats(dedup_stats, deduplicated, splits)
    save_stats(stats, args.stats)
    print(f"Saqlandi: {args.output_dir} (train/val/test), statistika: {args.stats}\n")
    print(format_stats(stats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
