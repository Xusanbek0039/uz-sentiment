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
make setup       # .venv yaratish va bog'liqliklarni o'rnatish
make data        # datasetni yuklab, data/raw/uzum_reviews.parquet ga saqlash
make preprocess  # tozalash, deduplikatsiya, data/processed/{train,val,test}.parquet
make test        # testlar
make lint        # ruff tekshiruvi
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"

.venv\Scripts\python -m uz_sentiment.data
.venv\Scripts\python -m uz_sentiment.preprocess
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check src tests
```

Boshqa yo'lga saqlash uchun: `python -m uz_sentiment.data --output data/raw/boshqa.parquet`

## Ma'lumotni tayyorlash

`python -m uz_sentiment.preprocess` quyidagi qadamlarni bajaradi:

1. **Normallashtirish** (`normalize_text`): Unicode NFC; barcha apostrof turlari
   (ʻ ʼ ‘ ’ \` ´ ′) oddiy `'` ga; URL'lar `<url>` tokeniga; kichik harf; 3 va undan ortiq
   takrorlangan harf 2 taga ("zooooor" → "zoor"); o' va g' harflarining muqobil
   yozilishlari (ò ó ô ŏ ō õ → o', ğ ǵ ĝ → g'; "zòr" → "zo'r"); bo'shliqlar bittaga.
   Emoji va tinish belgilari saqlanadi, so'z variantlari ("zor" / "zur" / "zo'r")
   birxillashtirilmaydi.
2. **Yozuv turini aniqlash** (`detect_script`): `latin`, `cyrillic`, `mixed` yoki `other`.
3. **Deduplikatsiya** (`deduplicate`): normallashtirilgan matn bo'yicha guruhlash, label
   ko'pchilik ovozi bilan tanlanadi, ovozlar teng bo'lsa matn olib tashlanadi.
   Har bir matn necha marta uchragani `n_occurrences` ustunida saqlanadi.
4. **Harfsiz matnlarni olib tashlash** (`drop_non_text`): `other` yozuvli matnlar
   (".", "5", "...") sentiment emas, shovqin. Ular deduplikatsiyadan keyin, split'dan oldin
   olib tashlanadi.
5. **Stratified split** (`split`): label bo'yicha 80/10/10 train/val/test, `seed=42`.
   Bo'linmalar orasida umumiy matn yo'qligi tekshiriladi.
6. Natijalar: `data/processed/{train,val,test}.parquet` va `reports/data_stats.json`.

### Deduplikatsiyadan oldin va keyin

|                                       | Qatorlar  |
|---------------------------------------|----------:|
| Xom dataset                           | 352 151   |
| Normallashtirishdan keyin bo'sh       | 0         |
| Takroriy qatorlar (olib tashlandi)    | 118 486   |
| Unikal matnlar                        | 233 665   |
| Ziddiyatli matnlar (turli label)      | 1 966     |
| Teng ovoz sabab olib tashlangan       | 542       |
| Harfsiz matnlar (olib tashlandi)      | 231       |
| **Yakuniy dataset**                   | **232 892** |

| Sinf     | Oldin            | Keyin             |
|----------|-----------------:|------------------:|
| negative | 65 475 (18.59%)  | 55 177 (23.69%)   |
| neutral  | 15 801 (4.49%)   | 10 964 (4.71%)    |
| positive | 270 875 (76.92%) | 166 751 (71.60%)  |

| Bo'linma | Jami    | negative | neutral | positive |
|----------|--------:|---------:|--------:|---------:|
| train    | 186 313 | 44 142   | 8 771   | 133 400  |
| val      | 23 289  | 5 517    | 1 097   | 16 675   |
| test     | 23 290  | 5 518    | 1 096   | 16 676   |

### Nega takrorlar split'dan oldin olib tashlanadi

Xom datasetning ~33% i takror ("zor" bir o'zi 7 825 marta uchraydi). Agar avval bo'lib,
keyin tozalasak, bir xil matn ham train'ga, ham test'ga tushadi. Model uni shunchaki
yodlab oladi va test natijasi haqiqiydan yuqori chiqadi (**data leakage**). Shuning uchun
avval normallashtiriladi va takrorlar birlashtiriladi, keyin bo'linadi. Bu shart
`split()` ichida assert bilan tekshiriladi.

### Neutral sinf nega shovqinli

3 yulduz ko'pincha "o'rtacha" emas, balki yumshoq shikoyat ma'nosida qo'yiladi:

- "sifatsiz ekan juda balandga uchib ketib qoldi" (3★): mazmunan salbiy
- "usti qirib ketibdi" (3★): mazmunan salbiy
- "yomon emas", "narxiga yarasha ekan" (3★): ijobiyga yaqin

Neutral sinf bor-yo'g'i ~4.7% ni tashkil qiladi, shuning uchun undan yuqori F1
kutilmaydi.

### Asosiy metrika: macro-F1

Sinflar nomutanosib: positive ~72%. Hamma sharhni "positive" deb belgilaydigan model
~72% accuracy oladi, lekin hech narsani o'rganmagan bo'ladi. Macro-F1 har bir sinfning
F1 qiymatini teng og'irlik bilan o'rtachalaydi, shuning uchun kichik negative va neutral
sinflardagi xatolar ham natijaga to'liq ta'sir qiladi.

## Struktura

```
uz-sentiment/
├── pyproject.toml
├── Makefile              # setup, data, preprocess, test, lint
├── README.md
├── src/uz_sentiment/
│   ├── __init__.py
│   ├── config.py         # yo'llar, dataset ID, ustun nomlari, label xaritasi
│   ├── data.py           # yuklash, label qo'shish, statistika, CLI
│   └── preprocess.py     # normallashtirish, deduplikatsiya, stratified split, CLI
├── tests/
│   ├── test_data.py
│   └── test_preprocess.py
├── reports/              # data_stats.json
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
