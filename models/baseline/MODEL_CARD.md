# Model kartasi: uz-sentiment TF-IDF baseline (E4)

## Maqsad

O'zbekcha mahsulot sharhlarini (Uzum Market) uch sinfga ajratish: **negative**,
**neutral**, **positive**. Bu model loyihaning klassik baseline'i. U transformer
(XLM-RoBERTa, 5-kun) uchun solishtirish nuqtasi va API (6-kun) uchun tez, yengil
zaxira model sifatida ishlatiladi.

## Model

| | |
|---|---|
| Belgilar | `FeatureUnion`: word TF-IDF (1–2 gram, `token_pattern=[\w']+`, `min_df=2`) + char_wb TF-IDF (2–5 gram, `min_df=2`, `max_features=200k`), `sublinear_tf=True` |
| Klassifikator | `OneVsRestClassifier(LogisticRegression(solver="liblinear", C=0.3, class_weight="balanced"))` |
| Belgilar soni | 309 126 (word 136 805 + char 172 321) |
| Hajmi | ~17 MB (`model.joblib`) |
| O'qitish vaqti | ~1 daqiqa (CPU, 186k matn) |
| Kutubxona | scikit-learn 1.9.1, `random_state=42` |
| Fayllar | `model.joblib` (sklearn Pipeline), `config.json` (parametrlar, versiya, sana) |

Model 6 ta tajriba va grid ichidan **val macro-F1** bo'yicha tanlangan
(`reports/experiments.csv`).

## Ma'lumot

- Manba: [`risqaliyevds/uzbek-sentiment-analysis`](https://huggingface.co/datasets/risqaliyevds/uzbek-sentiment-analysis) (MIT), Uzum Market sharhlari, 352 151 ta.
- Label yulduzlardan olingan: 1–2★ negative, 3★ neutral, 4–5★ positive.
- Tozalash: normallashtirish (apostroflar, o'/g' variantlari, takroriy harflar, URL),
  takrorlarni birlashtirish (label ko'pchilik ovozi bilan), harfsiz matnlarni olib tashlash.
  Natija: 232 892 ta unikal matn.
- Bo'linish: stratified 80/10/10. Train 186 313, val 23 289, test 23 290.
  Bo'linmalar orasida umumiy matn yo'q.
- Sinflar: positive 71.6%, negative 23.7%, neutral 4.7%.

## Metrikalar (test, 23 290 ta unikal matn)

| Metrika | Qiymat |
|---|:---:|
| **Macro-F1** (asosiy) | **0.663** |
| Accuracy | 0.855 |
| Weighted-F1 | 0.869 |
| Log loss | 0.476 |

| Sinf | Precision | Recall | F1 | Support |
|---|:---:|:---:|:---:|--:|
| negative | 0.777 | 0.852 | 0.813 | 5 518 |
| neutral | 0.196 | 0.343 | 0.250 | 1 096 |
| positive | 0.969 | 0.890 | 0.928 | 16 676 |

Taqqoslash uchun: majority baseline macro-F1 0.278, stratified random 0.333 (val).

**Diqqat:** test unikal matnlarda o'tkazilgan. Real oqimda "zo'r", "super" kabi
qisqa, oson sharhlar ko'p takrorlanadi, shuning uchun u yerdagi accuracy bu jadvaldagidan
yuqori bo'lishi kutiladi.

## Cheklovlar

- **Neutral sinf zaif** (F1 0.25). 3★ sharhlar ko'pincha yumshoq shikoyat yoki yumshoq
  maqtov. Neutral sharhlarning 45% i negative deb bashorat qilinadi. Neutral natijani
  ishonchsiz deb qabul qiling.
- **Label shovqini.** Yulduz va matn ko'pincha mos kelmaydi ("zo'r gapyo rahmat" 1★).
  Qo'lda ko'rilgan 60 ta xatoning 28% i shunday. Model bunday holatda "xato" qiladi,
  lekin aslida matnga to'g'ri baho beradi.
- **Aralash fikrlar** ("sifati zo'r, lekin kech keldi") xatolarning eng katta qismi.
  Model so'z tartibini ko'rmaydi va bunday sharhlarni ko'pincha neutral deydi.
- **Faqat Uzum Market domeni.** Model mahsulot sharhlarida o'qitilgan. Yangiliklar,
  ijtimoiy tarmoq yoki siyosiy matnlarda sifat noma'lum.
- **Ruscha va translit matnlar** kam ("otlichno", "tak sebe", "nu sredni"). Ular uchun
  natija sezilarli darajada yomonroq.
- **Yozuv:** model deyarli faqat lotin yozuvida o'qitilgan, kirill o'zbekcha matnlar
  uchun ishonchli emas.
- **Kinoya** va kontekstga bog'liq ma'noni tushunmaydi.
- Harfsiz matnlar (".", "5", emoji) uchun bashorat qilinmaydi: `predict` ularga
  `label=None` qaytaradi.

## Qanday ishlatish

```python
from uz_sentiment.predict import load_model

predictor = load_model()  # models/baseline/model.joblib
predictor.predict(["Zo'r ekan, tez yetib keldi!", "..."])
# [{"text": "Zo'r ekan, tez yetib keldi!", "label": "positive",
#   "scores": {"negative": 0.005, "neutral": 0.158, "positive": 0.837}},
#  {"text": "...", "label": None, "scores": None, "error": "Matnda harf yo'q ..."}]
```

Buyruq qatoridan:

```bash
python -m uz_sentiment.predict "zo'r ekan, tez yetib keldi" "sifati yomon"
```

Kirish matni **xom** holda beriladi, `normalize_text` ichkarida qo'llanadi. Modelni
qayta o'qitish: `python -m uz_sentiment.baseline` (yoki `make baseline`).
