"""Loyiha sozlamalari: yo'llar, dataset ID, ustun nomlari va label xaritasi."""

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RAW_DATA_PATH: Path = RAW_DIR / "uzum_reviews.parquet"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DATA_STATS_PATH: Path = REPORTS_DIR / "data_stats.json"
EXPERIMENTS_PATH: Path = REPORTS_DIR / "experiments.csv"
BASELINE_REPORTS_DIR: Path = REPORTS_DIR / "baseline"
BASELINE_MODEL_DIR: Path = MODELS_DIR / "baseline"
BASELINE_MODEL_PATH: Path = BASELINE_MODEL_DIR / "model.joblib"
BASELINE_CONFIG_PATH: Path = BASELINE_MODEL_DIR / "config.json"
TRANSFORMER_MODELS_DIR: Path = MODELS_DIR / "transformer"
TRANSFORMER_REPORTS_DIR: Path = REPORTS_DIR / "transformer"
TRANSFORMER_EXPERIMENTS_PATH: Path = TRANSFORMER_REPORTS_DIR / "experiments.csv"
TOKEN_LENGTHS_PATH: Path = TRANSFORMER_REPORTS_DIR / "token_lengths.json"
COMPARISON_REPORTS_DIR: Path = REPORTS_DIR / "comparison"

HF_DATASET_ID: str = "risqaliyevds/uzbek-sentiment-analysis"
HF_SPLIT: str = "train"

# Manba datasetdagi ustunlar
SOURCE_TEXT_COLUMN: str = "normalized_review_text"
SOURCE_RATING_COLUMN: str = "rating"

# Natijaviy ustunlar
TEXT_COLUMN: str = "text"
STARS_COLUMN: str = "stars"
LABEL_COLUMN: str = "label"
N_OCCURRENCES_COLUMN: str = "n_occurrences"
SCRIPT_COLUMN: str = "script"

RATING_TO_STARS: dict[str, int] = {
    "very poor": 1,
    "poor": 2,
    "fair": 3,
    "good": 4,
    "excellent": 5,
}

LABELS: tuple[str, ...] = ("negative", "neutral", "positive")

# Yozuv turlari
SCRIPTS: tuple[str, ...] = ("latin", "cyrillic", "mixed", "other")

# Bo'linmalar va ularning ulushi (stratified 80/10/10)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
VAL_FRACTION: float = 0.1
TEST_FRACTION: float = 0.1
RANDOM_SEED: int = 42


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
