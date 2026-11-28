# uz-sentiment

O'zbekcha mahsulot sharhlari (Uzum Market) uchun sentiment tahlili: har bir sharh
**negative**, **neutral** yoki **positive** sinfiga ajratiladi.

## Dataset

- Manba: [`risqaliyevds/uzbek-sentiment-analysis`](https://huggingface.co/datasets/risqaliyevds/uzbek-sentiment-analysis) (HuggingFace)
- Litsenziya: MIT
- Hajmi: ~352 ming sharh, faqat `train` qismi
- Ishlatiladigan ustunlar: `normalized_review_text` (matn), `rating` (reyting)

## Label xaritasi

| `rating`    | Yulduz | Sinf     |
|-------------|:------:|----------|
| very poor   | 1      | negative |
| poor        | 2      | negative |
| fair        | 3      | neutral  |
| good        | 4      | positive |
| excellent   | 5      | positive |

## Ishga tushirish

Python 3.10+ talab qilinadi.

### Linux / macOS

```bash
make setup   # .venv yaratish va bog'liqliklarni o'rnatish
make data    # datasetni yuklab, data/raw/uzum_reviews.parquet ga saqlash
make test    # testlar
make lint    # ruff tekshiruvi
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"

.venv\Scripts\python -m uz_sentiment.data
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check src tests
```

Boshqa yo'lga saqlash uchun: `python -m uz_sentiment.data --output data/raw/boshqa.parquet`

## Struktura

```
uz-sentiment/
├── pyproject.toml
├── Makefile              # setup, data, test, lint
├── README.md
├── src/uz_sentiment/
│   ├── __init__.py
│   ├── config.py         # yo'llar, dataset ID, ustun nomlari, label xaritasi
│   └── data.py           # yuklash, label qo'shish, statistika, CLI
├── tests/test_data.py
├── data/raw/             # yuklangan ma'lumotlar (git'ga kirmaydi)
├── data/processed/       # tozalangan ma'lumotlar (git'ga kirmaydi)
├── notebooks/
└── models/               # o'qitilgan modellar (git'ga kirmaydi)
```

## Natijalar

| Model        | Accuracy | Macro F1 | Izoh   |
|--------------|:--------:|:--------:|--------|
| TF-IDF       |          |          | 4-kun  |
| XLM-RoBERTa  |          |          | 5-kun  |
