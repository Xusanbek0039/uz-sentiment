# Xatolar tahlili: TF-IDF baseline (test to'plami)

Model: **E4** (word + char_wb, LogReg, balanced), parametrlar `{"min_df": 2, "max_features": 200000, "C": 0.3}`.

Test: 23290 ta matn, **3369 ta xato** (14.5%). Macro-F1 **0.6633**, accuracy 0.8553. Sinflar bo'yicha F1: negative 0.813, neutral 0.250, positive 0.928.

Hisobot `python -m uz_sentiment.error_analysis` bilan yaratilgan. Qo'lda kategoriyalangan namuna `manual_review.csv` faylida.

## 1. Xato turlari

| Haqiqiy → Bashorat | Soni | Barcha xatolardan |
|---|--:|--:|
| positive → neutral | 978 | 29.0% |
| positive → negative | 853 | 25.3% |
| negative → neutral | 563 | 16.7% |
| neutral → negative | 498 | 14.8% |
| negative → positive | 255 | 7.6% |
| neutral → positive | 222 | 6.6% |

### negative → neutral (563 ta)

| Matn | p(bashorat) |
|---|--:|
| natija sezmadim | 0.52 |
| 3 kunda yetib keldi | 0.39 |
| pepsining tami g'alati bop ketibti | 0.49 |
| bo'ladi unchalik zo'r emas | 0.53 |
| boladi yaxshikan | 0.52 |
| ne sootvetsvuyet razmeram | 0.45 |
| ranglari yaxshi chiroyli ammo oq ichida yaltiroqlari bori tewik chiqdi 3tasi | 0.53 |
| lekin rasmdigi perfarator chqmadi? | 0.52 |

### negative → positive (255 ta)

| Matn | p(bashorat) |
|---|--:|
| ishlatib kuramiz | 0.48 |
| bularga faqat 6 smli zapas sigar ekan lekn boshqa narsalari yaxshi ko'rinishi alo | 0.48 |
| hali omadim bunsni | 0.40 |
| idyalni juda yoqdi | 0.87 |
| yaxshi lkn zartad kamga yetarkan | 0.44 |
| qizlar uchun judayam yaxshi sovg'a | 0.86 |
| en boshqacha rang tanlodim mayli mu ham yaxshi ekan | 0.44 |
| juda ajoyib ekan menga yoqti oyoq mushaklariga juda zor ekanda | 0.96 |

### neutral → negative (498 ta)

| Matn | p(bashorat) |
|---|--:|
| soat ishlamayapti ummuman yonmayapti | 0.90 |
| qanaqilip iwlatadi biz iwlatiwni bilmayapmi, | 0.48 |
| sifati yoqmadi bir qavat materiali. ichiga flizdirin yopiwtirib quyipti | 0.57 |
| ichiga latta qo'ysam ham ho'li ishtonchasiga o'tib ketdi maxsulot sifati o'rtacha ekan | 0.48 |
| nme atkaz bo'ldi | 0.69 |
| ozgariw bomadi unaqa zo'r narsa emas | 0.65 |
| kazan ne ochistil, zato rakovinu ot naleta izbavil | 0.51 |
| men aytgan shapmun emas boshqasi kelibdi men tanlaganim suratdagisi edi afsus | 0.63 |

### neutral → positive (222 ta)

| Matn | p(bashorat) |
|---|--:|
| yaxshi zor yumshatib berarkan ketmaydigan qattiq narsalani ketqizarkaan | 0.57 |
| qulay ekan faqat asta kelar ekan biladi yaxshi | 0.54 |
| 1razmer katta | 0.43 |
| yeah i bought this kind of products from online. for the first time i'm satisfied with it's quality and also this platf… | 0.68 |
| endi iwlatvomman koramiza | 0.52 |
| zo'r narmalni ovozi | 0.62 |
| juda ham kulay manga yokdi fakat rangi sal ochikro rang keldi man to'k rang hohlagandim | 0.47 |
| brat materiali prostaoy ekan lekin zvuk zor | 0.59 |

### positive → negative (853 ta)

| Matn | p(bashorat) |
|---|--:|
| 2ta ogandim ikkalasanam proma kod chiqdi 10mindan | 0.56 |
| beqiyos. | 0.39 |
| man spanish pink zakaz qilgandim lekin inked heart keldi | 0.45 |
| yekmadi ishlamas akan aldab sotayabsizlar marazlar | 0.85 |
| yaxshi umuman yopishmadi | 0.90 |
| "yasan" | 0.36 |
| material zo'r lekn ko'k ranglisi omela pijamaga o'xshirkan ! ! ne pokupayte sinego poxoje na pijame! | 0.41 |
| tarozini kg emas boshqa narsa ko'rsatyapti qanday to'g'irlash mumkin. | 0.58 |

### positive → neutral (978 ta)

| Matn | p(bashorat) |
|---|--:|
| ko'rinishi yahwi endi iwlatib ko'rib bilamizade, zaryadka oganda sal qizib ketarkan | 0.50 |
| qizili keldi | 0.44 |
| yaxshi, upakovkasi buzilmagan, kogozlarni sifati yaxshi | 0.43 |
| raxmat yaxshi ishlayapti. lekin kompuyuterga ulaydigan usb kabeli chiqmadi. | 0.43 |
| jestkovat.. | 0.37 |
| sifati juda yaxshimasu lekin bir qaraganda zo'r | 0.50 |
| i̇os uchun shu pragrammadan foydalaning | 0.47 |
| bodrit | 0.36 |

## 2. Xato kategoriyalari

### 2a. Qoidalar bo'yicha (barcha test xatolari)

Har bir xato ustuvorlik tartibida birinchi mos qoidaga tushadi: inkor → aralash → ruscha/translit → qisqa (≤ 2 so'z) → notanish so'zlar (≥ 30% so'z train lug'atida yo'q). Qoidalar taxminiy: label shovqini va kinoyani ular aniqlay olmaydi.

| Kategoriya | Soni | Ulush |
|---|--:|--:|
| Inkor ("yomon emas", "yoqmadi") | 1261 | 37.4% |
| Aniqlanmagan (qoidalarga tushmadi) | 1054 | 31.3% |
| Aralash fikr ("sifati zo'r, lekin ...") | 531 | 15.8% |
| Juda qisqa yoki ma'nosiz matn | 252 | 7.5% |
| Imlo variantlari / notanish so'zlar | 168 | 5.0% |
| Ruscha / translit | 103 | 3.1% |

### 2b. Qo'lda ko'rib chiqilgan namuna (60 ta tasodifiy xato, seed=42)

Har bir xato o'qib chiqilib, asosiy sababi bo'yicha bitta kategoriya berilgan.

| Kategoriya | Soni | Ulush |
|---|--:|--:|
| Aralash fikr ("sifati zo'r, lekin ...") | 20 | 33.3% |
| Label shovqini (yulduz va matn mos emas) | 17 | 28.3% |
| Imlo variantlari / notanish so'zlar | 6 | 10.0% |
| Model xatosi (matn aniq, model adashgan) | 6 | 10.0% |
| Inkor ("yomon emas", "yoqmadi") | 4 | 6.7% |
| Ruscha / translit | 4 | 6.7% |
| Juda qisqa yoki ma'nosiz matn | 3 | 5.0% |

## 3. Eng ishonchli xatolar

| Matn | Haqiqiy | Bashorat | p |
|---|---|---|--:|
| judayam ajoyib ekan rahmat tavsiya qilaman | neutral | positive | 0.986 |
| juda chiroyli va kulay sfatiga gap yuk uzum marketga raxmat | neutral | positive | 0.985 |
| zor vawe gap yo | negative | positive | 0.985 |
| juda zo'r super sifati zo'r | neutral | positive | 0.978 |
| kutganimdan ham zo'r,rahmat | neutral | positive | 0.976 |
| zur yekan uzumga raxmat ishlarga omad | negative | positive | 0.974 |
| zo'r gapyo rahmat | negative | positive | 0.970 |
| umuman bo'lmaydi aldashdi | positive | negative | 0.968 |
| zur rahmat juda yoqti ishinaga omad | negative | positive | 0.967 |
| umuman yaxshimas, olmanglar | neutral | negative | 0.966 |
| raxmat fonar menga yokdi uzum marketga omad | negative | positive | 0.962 |
| ushbu mahsulot yoqimli va mazasiga gap yo'q , yetkazib berishlari ham zo'r | negative | positive | 0.961 |
| zo'r ekan juda yoqdi uzum marketga rahmat | neutral | positive | 0.960 |
| juda ajoyib ekan menga yoqti oyoq mushaklariga juda zor ekanda | negative | positive | 0.959 |
| rahmat, juda qulay va sifatli puliga arziydi! | neutral | positive | 0.959 |

## 4. Model qaysi belgilarga tayanadi

Har bir sinf uchun eng katta musbat og'irlikli 20 ta belgi (char n-grammalarda bo'shliq `·` bilan ko'rsatilgan).

### negative

- **word:** `yaxshi·emas`, `ne`, `sifatsiz`, `0`, `brak`, `juda·yomon`, `past`, `umuman`, `zo'r·emas`, `rasvo`, `yoq`, `qimmat`, `musor`, `siniq`, `yaxshimas`, `yoqmadi`, `yomon`, `noqulay`, `musr`, `man`
- **char:** `may`, `ima`, `madi`, `as·`, `mas`, `ma`, `shlam`, `hlam`, `gan·`, `mas·`, `mad`, `madi·`, `as`, `arzim`, `rzim`, `siz`, `siz·`, `ku·`, `imas`, `gan`

### neutral

- **word:** `lekin`, `yoq·juda`, `zor·emas`, `ajoyib·va`, `no`, `zur·juda`, `keldi·rahmat`, `maxsulot·uchun`, `ekan·tafsiya`, `yoqti·super`, `chiroyli·arzon`, `xa·zor`, `narxi·zor`, `nu`, `zo'r·emas`, `yaxshi·zur`, `yaxshi·omad`, `zo'r·katta`, `sezmadim`, `mahsulot·sifatli`
- **char:** `as·`, `ovat`, `mas`, `gan`, `ro·`, `mas·`, `ladi·`, `·un`, `tac`, `mm·`, `si·`, `rta`, `·n`, `h·`, `rmas·`, `s.·`, `·de`, `ne`, `ha.`, `nu·`

### positive

- **word:** `gap`, `zor`, `yomon·emas`, `zo'r`, `zur`, `raxmat`, `yoqdi`, `super`, `rahmat`, `alo`, `sifatli`, `ajoyib`, `juda·yaxshi`, `omad`, `bomba`, `qulay`, `zorakan`, `tavsiya·qilaman`, `qilaman`, `zo'r·ekan`
- **char:** `·z`, `·zo`, `zo`, `·zu`, `,·`, `·zor`, `gap`, `zor`, `gap·`, `lay`, `!·`, `·gap`, `·gap·`, `aman`, `zu`, `ketm`, `zur`, `·zur`, `·ketm`, `raka`

## 5. Inkor testi

Model 10 / 10 juftlikda inkor qo'shilganda bashoratini o'zgartirdi.

| Asl matn | Bashorat | p(pos) | Inkor | Bashorat | p(pos) |
|---|---|--:|---|---|--:|
| zo'r | positive | 0.99 | zo'r emas | negative | 0.07 |
| yoqdi | positive | 0.87 | yoqmadi | negative | 0.00 |
| sifati yaxshi | positive | 0.72 | sifati yaxshi emas | negative | 0.02 |
| tez yetib keldi | positive | 0.45 | tez yetib kelmadi | negative | 0.02 |
| mahsulot ishlayapti | positive | 0.42 | mahsulot ishlamayapti | negative | 0.01 |
| rasmdagidek ekan | neutral | 0.27 | rasmdagidek emas ekan | negative | 0.01 |
| tavsiya qilaman | positive | 0.95 | tavsiya qilmayman | negative | 0.02 |
| o'lchami to'g'ri keldi | neutral | 0.31 | o'lchami to'g'ri kelmadi | negative | 0.04 |
| pulga arziydi | positive | 0.67 | pulga arzimaydi | negative | 0.01 |
| yomon | negative | 0.04 | yomon emas | neutral | 0.03 |

## 6. Xulosa: transformer (5-kun) nimani tuzatadi

- **Tuzatishi kutiladi (~50% xatolar, qo'lda namuna bo'yicha):** aralash fikr (33%), murakkab gapdagi inkor (7%) va matn aniq bo'lsa ham model adashgan holatlar (10%). TF-IDF so'zlarni og'irliklar yig'indisi sifatida ko'radi: "sifati zo'r, lekin kech keldi" da ijobiy va salbiy belgilar bir-birini yo'qqa chiqaradi va natija ko'pincha neutral bo'ladi. Transformer gapning qaysi qismi asosiy ekanini kontekstdan o'rganishi mumkin.
- **Inkor:** qisqa juftliklarda baseline inkorni ushlaydi (10 / 10), chunki word bigramlar (`yaxshi emas`, `zo'r emas`) va `-ma-` char n-grammalari (`madi`, `may`) eng kuchli negative belgilar orasida. Qoidalar xatolarning ko'p qismida inkor so'zini topadi, lekin qo'lda namunada inkor asosiy sabab bo'lgan xatolar atigi 7%: inkor odatda aralash gap ichida keladi ("rasmdagidek yemas, undanam chiroyli").
- **Qisman tuzatadi:** imlo variantlari va translit (17%). Subword tokenizatsiya "yahwi" / "yaxshi" kabi variantlarni yaqinlashtiradi, lekin XLM-R o'zbekcha lotin translitni kam ko'rgan.
- **Tuzata olmaydi (~28%):** label shovqini. Yulduz bahosi matnga zid bo'lsa (3-bo'limdagi eng ishonchli xatolar deyarli hammasi shunday: "zo'r gapyo rahmat" 1-2★), har qanday model "xato" qiladi. Bu xatolar test metrikasining shiftini pasaytiradi. Qo'lda ko'rilgan namunada kinoya uchramadi.
- **Neutral sinf** eng zaif (test F1 0.250, recall 0.343): 3★ sharhlar ko'pincha yumshoq shikoyat yoki yumshoq maqtov, ya'ni bu sinfning o'zi noaniq. Transformer bilan ham eng past F1 shu sinfda bo'lishi kutiladi.
