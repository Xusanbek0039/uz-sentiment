"""Loyiha sozlamalari: yo'llar, dataset ID, ustun nomlari va label xaritasi."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RAW_DATA_PATH: Path = RAW_DIR / "uzum_reviews.parquet"

HF_DATASET_ID: str = "risqaliyevds/uzbek-sentiment-analysis"
HF_SPLIT: str = "train"

# Manba datasetdagi ustunlar
SOURCE_TEXT_COLUMN: str = "normalized_review_text"
SOURCE_RATING_COLUMN: str = "rating"

# Natijaviy ustunlar
TEXT_COLUMN: str = "text"
STARS_COLUMN: str = "stars"
LABEL_COLUMN: str = "label"

RATING_TO_STARS: dict[str, int] = {
    "very poor": 1,
    "poor": 2,
    "fair": 3,
    "good": 4,
    "excellent": 5,
}

LABELS: tuple[str, ...] = ("negative", "neutral", "positive")


def stars_to_label(stars: int) -> str:
    """Yulduzlar sonini (1-5) sentiment sinfiga aylantiradi."""
    if isinstance(stars, bool) or stars not in range(1, 6):
        raise ValueError(
            f"Yulduzlar soni 1 dan 5 gacha bo'lgan butun son bo'lishi kerak, "
            f"berilgan qiymat: {stars!r}"
        )
    if stars <= 2:
        return "negative"
    if stars == 3:
        return "neutral"
    return "positive"
