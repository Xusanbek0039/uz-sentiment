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
make baseline    # TF-IDF tajribalari (~15 daqiqa), eng yaxshi model -> models/baseline/
make error-analysis              # reports/baseline/error_analysis.md
make predict TEXT="zo'r ekan"    # bitta matn uchun bashorat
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
.venv\Scripts\python -m uz_sentiment.baseline            # yoki: --only E4
.venv\Scripts\python -m uz_sentiment.error_analysis
.venv\Scripts\python -m uz_sentiment.predict "zo'r ekan, tez yetib keldi"
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check src tests
```

Boshqa yo'lga saqlash uchun: `python -m uz_sentiment.data --output data/raw/boshqa.parquet`

### Transformer (ixtiyoriy, GPU tavsiya etiladi)

Transformer bog'liqliklari alohida extra'da (`torch`, `transformers`, `accelerate`), baseline
ularsiz ishlaydi.

**1. CUDA'li torch.** pytorch.org dagi rasmiy buyruq (Windows, pip, CUDA 12.6). CUDA'siz
`pip install torch` faqat CPU versiyasini o'rnatadi:

```powershell
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -e ".[dev,transformer]"
.venv\Scripts\python -c "import torch; print(torch.cuda.is_available())"   # True bo'lishi kerak
```

Linux/macOS: `make setup-transformer` (Linux'da CUDA versiyasini pytorch.org dan tanlang).

**2. O'qitish (lokal).** max_length token uzunligining 99-persentilidan avtomatik tanlanadi.
200-qadamdan keyin taxminiy vaqt chiqadi, 2 soatdan oshsa o'qitish to'xtaydi
(`--allow-long` bilan davom ettiriladi):

```powershell
# smoke test: 2000 ta matn, 1 epoch (~1 daqiqa GPU'da)
.venv\Scripts\python -m uz_sentiment.transformer.train --subset 2000 --epochs 1

# T1-T3
.venv\Scripts\python -m uz_sentiment.transformer.train --model tahrirchi/tahrirchi-bert-base --weighting balanced --experiment-id T1
.venv\Scripts\python -m uz_sentiment.transformer.train --model tahrirchi/tahrirchi-bert-base --weighting sqrt --experiment-id T2
.venv\Scripts\python -m uz_sentiment.transformer.train --model xlm-roberta-base --weighting sqrt --freeze-embeddings --experiment-id T3

# test'da solishtirish (eng yaxshi transformer val macro-F1 bo'yicha tanlanadi)
.venv\Scripts\python -m uz_sentiment.compare
```

Linux/macOS: `make train-transformer MODEL=... WEIGHTING=...` va `make compare`.

**Kichik GPU (4 GB):** fp16 avtomatik faqat tez fp16'li GPU'larda yoqiladi. GTX 16xx da
fp16 fp32 dan ~5 baravar sekin o'lchangan, shuning uchun u yerda fp32 ishlatiladi. XLM-R
4 GB ga faqat `--freeze-embeddings` bilan sig'adi.

**3. O'qitish (Colab/Kaggle).** [`notebooks/train_transformer_colab.ipynb`](notebooks/train_transformer_colab.ipynb)
ni Colab'da oching (T4 GPU), kataklarni ketma-ket ishga tushiring va natija zip'ini loyiha
papkasiga oching.

**4. Bashorat:**

```powershell
.venv\Scripts\python -m uz_sentiment.predict --backend transformer --model models/transformer/tahrirchi-base_sqrt "zo'r ekan, tez yetib keldi"
```

Linux/macOS: `make predict-transformer RUN=tahrirchi-base_sqrt TEXT="zo'r ekan"`.
`--backend` berilmasa, model papkasi tarkibidan aniqlanadi. `--model` ga HF Hub ID ham berish
mumkin.

**5. HuggingFace Hub'ga yuklash** (token: `$env:HF_TOKEN="hf_..."`):

```powershell
.venv\Scripts\python -m uz_sentiment.transformer.push_to_hub models/transformer/<run_id> Xusanbek0039/uz-sentiment-tahrirchi
```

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
├── Makefile              # setup, data, preprocess, baseline, error-analysis, predict, test, lint
├── README.md
├── src/uz_sentiment/
│   ├── __init__.py
│   ├── config.py         # yo'llar, dataset ID, ustun nomlari, label xaritasi
│   ├── data.py           # yuklash, label qo'shish, statistika, CLI
│   ├── preprocess.py     # normallashtirish, deduplikatsiya, stratified split, CLI
│   ├── evaluate.py       # model turiga bog'liq bo'lmagan metrikalar va grafikalar
│   ├── baseline.py       # TF-IDF + chiziqli model tajribalari, CLI
│   ├── predict.py        # saqlangan model bilan bashorat (API shu modulga tayanadi), CLI
│   └── error_analysis.py # test xatolari tahlili -> Markdown hisobot
├── tests/                # test_data, test_preprocess, test_evaluate, test_baseline,
│                         # test_predict, test_error_analysis
├── reports/
│   ├── data_stats.json
│   ├── experiments.csv   # har bir tajriba va grid nuqtasi
│   └── baseline/         # test_metrics.json, PNG grafikalar, error_analysis.md
├── data/raw/             # yuklangan ma'lumotlar (git'ga kirmaydi)
├── data/processed/       # tozalangan ma'lumotlar (git'ga kirmaydi)
├── notebooks/
└── models/               # o'qitilgan modellar (git'ga kirmaydi, MODEL_CARD.md bundan mustasno)
```

## Natijalar

### TF-IDF baseline (4-kun)

Barcha modellar sklearn `Pipeline`, `random_state=42`. Giperparametrlar faqat **val**
to'plamida macro-F1 bo'yicha tanlangan, test'ga eng oxirida bir marta tegilgan.
To'liq grid: [`reports/experiments.csv`](reports/experiments.csv).

| ID | Model | Eng yaxshi parametrlar | Val macro-F1 | Val acc | F1 neg | F1 neu | F1 pos |
|----|-------|------------------------|:---:|:---:|:---:|:---:|:---:|
| D1 | Majority (hammasi positive) | - | 0.278 | 0.716 | 0.000 | 0.000 | 0.835 |
| D2 | Stratified random | - | 0.333 | 0.575 | 0.237 | 0.043 | 0.720 |
| E1 | word 1-2 | C=3, min_df=2 | 0.603 | **0.888** | 0.821 | 0.049 | 0.940 |
| E2 | word 1-2, balanced | C=0.3, min_df=2 | 0.649 | 0.839 | 0.792 | 0.239 | 0.915 |
| E3 | char_wb 2-5, balanced | C=1, min_df=5 | 0.660 | 0.851 | 0.812 | 0.243 | 0.926 |
| **E4** | **word + char_wb, balanced** | **C=0.3, min_df=2** | **0.665** | 0.859 | 0.817 | **0.247** | 0.930 |
| E5 | E4 + sample_weight=log1p(n) | C=0.3, min_df=2 | 0.662 | 0.854 | 0.815 | 0.244 | 0.927 |
| E6 | E4 belgilari + LinearSVC | C=0.3 | 0.650 | 0.878 | 0.822 | 0.186 | 0.941 |
| E4c | E4, C grid kengaytmasi {0.1, 0.03} | C=0.1 | 0.660 | 0.847 | 0.811 | 0.248 | 0.922 |

E1–E5: `OneVsRestClassifier(LogisticRegression(solver="liblinear"))`. `saga` bu hajmda bitta
fit uchun 10 daqiqadan ko'p vaqt oldi. Char lug'ati `min_df=2` da 172k belgi, shuning
uchun `max_features=500k` grid nuqtalari 200k bilan bir xil bo'ladi. Ular o'qitilmagan,
CSV'da izoh bilan qoldirilgan. E4 ning eng yaxshi C qiymati grid chegarasida (0.3) chiqqani uchun 5-kunda
C ∈ {0.1, 0.03} qo'shimcha sinaldi (E4c): val macro-F1 pasaydi (0.660 / 0.649), demak
optimum C=0.3 atrofida va E4 eng yaxshi baseline bo'lib qoladi.

**Eng yaxshi model (E4) test to'plamida:** macro-F1 **0.663**, accuracy 0.855,
weighted-F1 0.869. Sinflar bo'yicha F1: negative 0.813, neutral 0.250, positive 0.928.
Val (0.665) va test (0.663) natijalari deyarli bir xil, overfit belgisi yo'q.

| Chalkashlik matritsasi (test) | Sinflar bo'yicha F1 |
|---|---|
| ![](reports/baseline/confusion_matrix.png) | ![](reports/baseline/per_class_f1.png) |

**Xatolar tahlilidan asosiy xulosalar** (to'liq:
[`reports/baseline/error_analysis.md`](reports/baseline/error_analysis.md)):

- `class_weight="balanced"` eng katta yutuq: neutral F1 0.05 → 0.24 (E1 → E2). Uning
  evaziga accuracy pasayadi, shuning uchun accuracy bu yerda chalg'ituvchi metrika.
- Neutral sinf asosiy muammo: test'dagi neutral sharhlarning 45% i negative deb
  bashorat qilinadi. Qo'lda ko'rilgan 60 ta xatoning **28%** i label shovqini (matn va
  yulduz mos emas). Eng ishonchli 15 ta xato deyarli hammasi aynan shunday: "zo'r gapyo
  rahmat" 1-2★ bilan.
- Xatolarning eng katta guruhi **aralash fikr** (33%): "materiali yaxshi lekin mahkam
  turmas ekan". TF-IDF ijobiy va salbiy belgilarni yig'adi va natija ko'pincha neutral
  chiqadi.
- Qisqa inkor juftliklarini baseline 10/10 to'g'ri ajratadi (`zo'r emas`, `yoqmadi`),
  lekin murakkab gapdagi inkorda adashadi.

### Umumiy jadval

| Model        | Test accuracy | Test macro-F1 | Izoh   |
|--------------|:-------------:|:-------------:|--------|
| TF-IDF (E4)  | 0.855         | 0.663         | 4-kun, [model kartasi](models/baseline/MODEL_CARD.md) |
| XLM-RoBERTa  |               |               | 5-kun  |
