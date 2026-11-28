"""Eng yaxshi baseline modelning test xatolarini tahlil qilib, Markdown hisobot yaratadi.

Ishga tushirish:
    python -m uz_sentiment.error_analysis                  # hisobotni yaratadi
    python -m uz_sentiment.error_analysis --export-review  # qo'lda ko'rib chiqish uchun namuna
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uz_sentiment.config import (
    BASELINE_CONFIG_PATH,
    BASELINE_MODEL_PATH,
    BASELINE_REPORTS_DIR,
    LABEL_COLUMN,
    LABELS,
    RANDOM_SEED,
    TEXT_COLUMN,
)
from uz_sentiment.evaluate import PRED_COLUMN, TRUE_COLUMN, compute_metrics, error_samples
from uz_sentiment.predict import load_model, ordered_proba

REPORT_PATH: Path = BASELINE_REPORTS_DIR / "error_analysis.md"
REVIEW_PATH: Path = BASELINE_REPORTS_DIR / "manual_review.csv"
PROBA_COLUMN: str = "pred_proba"
CATEGORY_COLUMN: str = "category"

EXAMPLES_PER_PAIR: int = 8
CONFIDENT_ERRORS: int = 15
TOP_FEATURES: int = 20
REVIEW_SAMPLE_SIZE: int = 60

CATEGORIES: dict[str, str] = {
    "label_noise": "Label shovqini (yulduz va matn mos emas)",
    "negation": 'Inkor ("yomon emas", "yoqmadi")',
    "mixed": 'Aralash fikr ("sifati zo\'r, lekin ...")',
    "short": "Juda qisqa yoki ma'nosiz matn",
    "russian": "Ruscha / translit",
    "spelling": "Imlo variantlari / notanish so'zlar",
    "sarcasm": "Kinoya",
    "model": "Model xatosi (matn aniq, model adashgan)",
    "other": "Aniqlanmagan (qoidalarga tushmadi)",
}

# Qoidaga asoslangan kategoriyalar (ustuvorlik tartibida)
_NEGATION_PATTERN = re.compile(
    r"\b(?:emas\w*|yo'q|yoq|yomas|kerakmas)\b"
    r"|\b(?!ham)\w{2,}ma(?:di|y|s|pti|bdi|gan|yap|sa)\w*\b"  # "-ma-" inkor qo'shimchasi
)
_MIXED_PATTERN = re.compile(r"\b(?:lekin|lekn|ammo|biroq|faqat|no|xullas|ammo)\b")
_RUSSIAN_WORDS: frozenset[str] = frozenset(
    "otlichno xorosho horosho ochen ochin kachestvo normalno normalni spasibo tovar prishel "
    "prishlo ne nu vse vsyo dostavka ploxo plokho razmer malenkiy bolshoy deshevo rekomenduyu "
    "sootvetstvuet prosto takoe tak sebe sredniy ujas uzhas voobshe voobщe pochemu chto eto "
    "kak ya mne ili net da".split()
)
_TOKEN_PATTERN = re.compile(r"[\w']+")

NEGATION_PAIRS: list[tuple[str, str]] = [
    ("zo'r", "zo'r emas"),
    ("yoqdi", "yoqmadi"),
    ("sifati yaxshi", "sifati yaxshi emas"),
    ("tez yetib keldi", "tez yetib kelmadi"),
    ("mahsulot ishlayapti", "mahsulot ishlamayapti"),
    ("rasmdagidek ekan", "rasmdagidek emas ekan"),
    ("tavsiya qilaman", "tavsiya qilmayman"),
    ("o'lchami to'g'ri keldi", "o'lchami to'g'ri kelmadi"),
    ("pulga arziydi", "pulga arzimaydi"),
    ("yomon", "yomon emas"),
]


# ---------------------------------------------------------------- bashorat


def predict_frame(model: Any, df: pd.DataFrame) -> pd.DataFrame:
    """Test DataFrame'iga bashorat, ehtimolliklar va xato belgisini qo'shadi."""
    proba = ordered_proba(model, df[TEXT_COLUMN])
    predicted = np.asarray(LABELS)[proba.argmax(axis=1)]
    frame = df.reset_index(drop=True).copy()
    frame[TRUE_COLUMN] = frame[LABEL_COLUMN]
    frame[PRED_COLUMN] = predicted
    frame[PROBA_COLUMN] = proba.max(axis=1)
    for i, label in enumerate(LABELS):
        frame[f"p_{label}"] = proba[:, i]
    return frame


def errors_only(frame: pd.DataFrame) -> pd.DataFrame:
    """Faqat xato bashorat qilingan qatorlar."""
    return frame[frame[TRUE_COLUMN] != frame[PRED_COLUMN]].reset_index(drop=True)


# ---------------------------------------------------------------- qoidaga asoslangan kategoriya


def tokens(text: str) -> list[str]:
    """Matnni apostrofli so'zlarga ajratadi."""
    return _TOKEN_PATTERN.findall(text)


def train_vocabulary(train: pd.DataFrame, min_count: int = 2) -> set[str]:
    """Train'da kamida min_count marta uchragan so'zlar to'plami."""
    counts = pd.Series([token for text in train[TEXT_COLUMN] for token in tokens(text)])
    frequency = counts.value_counts()
    return set(frequency[frequency >= min_count].index)


def rule_category(text: str, vocabulary: set[str]) -> str:
    """Matnni ustuvorlik tartibida birinchi mos qoida bo'yicha kategoriyaga ajratadi."""
    words = tokens(text)
    if _NEGATION_PATTERN.search(text):
        return "negation"
    if _MIXED_PATTERN.search(text):
        return "mixed"
    if any(word in _RUSSIAN_WORDS for word in words) or re.search(r"[\u0400-\u04ff]", text):
        return "russian"
    if len(words) <= 2:
        return "short"
    unknown = [word for word in words if word not in vocabulary and not word.isdigit()]
    if words and len(unknown) / len(words) >= 0.3:
        return "spelling"
    return "other"


# ---------------------------------------------------------------- model belgilari


def top_features(model: Any, n: int = TOP_FEATURES) -> dict[str, dict[str, list[str]]]:
    """Har bir sinf uchun eng katta musbat og'irlikli belgilar (word va char alohida)."""
    names = np.asarray(model.named_steps["features"].get_feature_names_out())
    coefficients = _class_coefficients(model.named_steps["clf"])
    result: dict[str, dict[str, list[str]]] = {}
    for label, weights in coefficients.items():
        result[label] = {}
        for prefix in ("word", "char"):
            mask = np.char.startswith(names.astype(str), f"{prefix}__")
            if not mask.any() and prefix == "word":
                mask = np.ones(len(names), dtype=bool)
            if not mask.any():
                continue
            order = np.argsort(weights[mask])[::-1][:n]
            stripped = [name.split("__", 1)[-1] for name in names[mask][order]]
            result[label][prefix] = stripped
    return result


def _class_coefficients(classifier: Any) -> dict[str, np.ndarray]:
    """Har bir sinf uchun og'irliklar vektori (OvR yoki ko'p sinfli chiziqli model)."""
    classes = list(classifier.classes_)
    if hasattr(classifier, "estimators_"):
        vectors = [estimator.coef_.ravel() for estimator in classifier.estimators_]
    else:
        vectors = list(classifier.coef_)
    return {label: np.asarray(vectors[classes.index(label)]).ravel() for label in LABELS}


# ---------------------------------------------------------------- inkor testi


def negation_test(model: Any) -> pd.DataFrame:
    """Qo'lda yozilgan ijobiy/inkor juftliklari uchun model bashoratlari."""
    texts = [text for pair in NEGATION_PAIRS for text in pair]
    proba = ordered_proba(model, texts)
    rows = []
    for i, (base, negated) in enumerate(NEGATION_PAIRS):
        base_p, neg_p = proba[2 * i], proba[2 * i + 1]
        rows.append(
            {
                "base": base,
                "base_pred": LABELS[int(base_p.argmax())],
                "base_p_pos": base_p[LABELS.index("positive")],
                "negated": negated,
                "negated_pred": LABELS[int(neg_p.argmax())],
                "negated_p_pos": neg_p[LABELS.index("positive")],
            }
        )
    frame = pd.DataFrame(rows)
    frame["flipped"] = frame["base_pred"] != frame["negated_pred"]
    return frame


# ---------------------------------------------------------------- qo'lda ko'rib chiqish


def review_sample(errors: pd.DataFrame, n: int = REVIEW_SAMPLE_SIZE) -> pd.DataFrame:
    """Qo'lda kategoriyalash uchun tasodifiy xatolar namunasi (bo'sh category ustuni bilan)."""
    sample = errors.sample(min(n, len(errors)), random_state=RANDOM_SEED)
    columns = [TEXT_COLUMN, TRUE_COLUMN, PRED_COLUMN, PROBA_COLUMN]
    return sample[columns].assign(**{CATEGORY_COLUMN: ""}).reset_index(drop=True)


def load_review(path: Path = REVIEW_PATH) -> pd.DataFrame | None:
    """Qo'lda kategoriyalangan namunani o'qiydi, noma'lum kategoriya bo'lsa xato beradi."""
    if not path.exists():
        return None
    review = pd.read_csv(path).fillna({CATEGORY_COLUMN: ""})
    unknown = set(review[CATEGORY_COLUMN]) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"{path} da noma'lum kategoriyalar: {sorted(unknown)}")
    return review


# ---------------------------------------------------------------- Markdown


def _md_text(text: str, width: int = 120) -> str:
    """Matnni Markdown jadvali katagi uchun xavfsiz va qisqa ko'rinishga keltiradi."""
    text = text.replace("|", "\\|").replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def _share_table(counts: pd.Series, total: int) -> list[str]:
    """Kategoriya -> son jadvali (foiz bilan)."""
    lines = ["| Kategoriya | Soni | Ulush |", "|---|--:|--:|"]
    for key, count in counts.items():
        lines.append(f"| {CATEGORIES[key]} | {count} | {100 * count / total:.1f}% |")
    return lines


def section_summary(frame: pd.DataFrame, config: dict[str, Any]) -> list[str]:
    """Hisobot boshi: model va test metrikalari."""
    metrics = compute_metrics(frame[TRUE_COLUMN].tolist(), frame[PRED_COLUMN].tolist())
    n_errors = int((frame[TRUE_COLUMN] != frame[PRED_COLUMN]).sum())
    per_class = ", ".join(f"{label} {metrics['per_class'][label]['f1']:.3f}" for label in LABELS)
    return [
        "# Xatolar tahlili: TF-IDF baseline (test to'plami)",
        "",
        f"Model: **{config['experiment_id']}** ({config['description']}), "
        f"parametrlar `{json.dumps(config['params'])}`.",
        "",
        f"Test: {len(frame)} ta matn, **{n_errors} ta xato** ({100 * n_errors / len(frame):.1f}%). "
        f"Macro-F1 **{metrics['macro_f1']:.4f}**, accuracy {metrics['accuracy']:.4f}. "
        f"Sinflar bo'yicha F1: {per_class}.",
        "",
        "Hisobot `python -m uz_sentiment.error_analysis` bilan yaratilgan. Qo'lda "
        "kategoriyalangan namuna `manual_review.csv` faylida.",
    ]


def section_pairs(frame: pd.DataFrame) -> list[str]:
    """1-bo'lim: har bir xato turi soni va misollari."""
    errors = errors_only(frame)
    counts = errors.groupby([TRUE_COLUMN, PRED_COLUMN]).size()
    lines = [
        "",
        "## 1. Xato turlari",
        "",
        "| Haqiqiy → Bashorat | Soni | Barcha xatolardan |",
        "|---|--:|--:|",
    ]
    for (true, pred), count in counts.sort_values(ascending=False).items():
        lines.append(f"| {true} → {pred} | {count} | {100 * count / len(errors):.1f}% |")
    samples = error_samples(frame, frame[PRED_COLUMN].tolist(), EXAMPLES_PER_PAIR, RANDOM_SEED)
    for (true, pred), group in samples.groupby([TRUE_COLUMN, PRED_COLUMN], sort=False):
        lines += [
            "",
            f"### {true} → {pred} ({counts.get((true, pred), 0)} ta)",
            "",
            "| Matn | p(bashorat) |",
            "|---|--:|",
        ]
        lines += [
            f"| {_md_text(row[TEXT_COLUMN])} | {row[PROBA_COLUMN]:.2f} |"
            for _, row in group.iterrows()
        ]
    return lines


def section_categories(
    errors: pd.DataFrame, vocabulary: set[str], review: pd.DataFrame | None
) -> list[str]:
    """2-bo'lim: qoidaga asoslangan va qo'lda belgilangan kategoriyalar ulushi."""
    rules = errors[TEXT_COLUMN].map(lambda text: rule_category(text, vocabulary))
    lines = [
        "",
        "## 2. Xato kategoriyalari",
        "",
        "### 2a. Qoidalar bo'yicha (barcha test xatolari)",
        "",
        "Har bir xato ustuvorlik tartibida birinchi mos qoidaga tushadi: inkor → aralash → "
        "ruscha/translit → qisqa (≤ 2 so'z) → notanish so'zlar (≥ 30% so'z train lug'atida "
        "yo'q). Qoidalar taxminiy: label shovqini va kinoyani ular aniqlay olmaydi.",
        "",
    ]
    lines += _share_table(rules.value_counts(), len(errors))
    if review is None:
        return lines
    labeled = review[review[CATEGORY_COLUMN] != ""]
    lines += [
        "",
        f"### 2b. Qo'lda ko'rib chiqilgan namuna ({len(labeled)} ta tasodifiy xato, "
        f"seed={RANDOM_SEED})",
        "",
        "Har bir xato o'qib chiqilib, asosiy sababi bo'yicha bitta kategoriya berilgan.",
        "",
    ]
    lines += _share_table(labeled[CATEGORY_COLUMN].value_counts(), len(labeled))
    return lines


def section_confident(errors: pd.DataFrame) -> list[str]:
    """3-bo'lim: model eng yuqori ishonch bilan adashgan misollar."""
    top = errors.sort_values(PROBA_COLUMN, ascending=False).head(CONFIDENT_ERRORS)
    lines = [
        "",
        "## 3. Eng ishonchli xatolar",
        "",
        "| Matn | Haqiqiy | Bashorat | p |",
        "|---|---|---|--:|",
    ]
    lines += [
        f"| {_md_text(row[TEXT_COLUMN])} | {row[TRUE_COLUMN]} | {row[PRED_COLUMN]} | "
        f"{row[PROBA_COLUMN]:.3f} |"
        for _, row in top.iterrows()
    ]
    return lines


def section_features(features: dict[str, dict[str, list[str]]]) -> list[str]:
    """4-bo'lim: har bir sinf uchun eng kuchli belgilar."""
    lines = [
        "",
        "## 4. Model qaysi belgilarga tayanadi",
        "",
        f"Har bir sinf uchun eng katta musbat og'irlikli {TOP_FEATURES} ta belgi "
        "(char n-grammalarda bo'shliq `·` bilan ko'rsatilgan).",
    ]
    for label, groups in features.items():
        lines += ["", f"### {label}", ""]
        for prefix, names in groups.items():
            shown = ", ".join(f"`{name.replace(' ', '·')}`" for name in names)
            lines.append(f"- **{prefix}:** {shown}")
    return lines


def section_negation(test: pd.DataFrame) -> list[str]:
    """5-bo'lim: inkor testi."""
    lines = [
        "",
        "## 5. Inkor testi",
        "",
        f"Model {int(test['flipped'].sum())} / {len(test)} juftlikda inkor qo'shilganda "
        "bashoratini o'zgartirdi.",
        "",
        "| Asl matn | Bashorat | p(pos) | Inkor | Bashorat | p(pos) |",
        "|---|---|--:|---|---|--:|",
    ]
    lines += [
        f"| {row.base} | {row.base_pred} | {row.base_p_pos:.2f} | {row.negated} | "
        f"{row.negated_pred} | {row.negated_p_pos:.2f} |"
        for row in test.itertuples()
    ]
    return lines


def section_conclusions(
    frame: pd.DataFrame, review: pd.DataFrame | None, negation: pd.DataFrame
) -> list[str]:
    """6-bo'lim: transformer nimani tuzatishi va nimani tuzata olmasligi."""
    metrics = compute_metrics(frame[TRUE_COLUMN].tolist(), frame[PRED_COLUMN].tolist())
    neutral = metrics["per_class"]["neutral"]
    shares = _review_shares(review)
    fixable = shares.get("mixed", 0) + shares.get("negation", 0) + shares.get("model", 0)
    return [
        "",
        "## 6. Xulosa: transformer (5-kun) nimani tuzatadi",
        "",
        f"- **Tuzatishi kutiladi (~{fixable:.0f}% xatolar, qo'lda namuna bo'yicha):** aralash "
        f"fikr ({shares.get('mixed', 0):.0f}%), murakkab gapdagi inkor "
        f"({shares.get('negation', 0):.0f}%) va matn aniq bo'lsa ham model adashgan holatlar "
        f"({shares.get('model', 0):.0f}%). TF-IDF so'zlarni og'irliklar yig'indisi sifatida "
        "ko'radi: \"sifati zo'r, lekin kech keldi\" da ijobiy va salbiy belgilar bir-birini "
        "yo'qqa chiqaradi va natija ko'pincha neutral bo'ladi. Transformer gapning qaysi qismi "
        "asosiy ekanini kontekstdan o'rganishi mumkin.",
        _negation_conclusion(negation, shares),
        "- **Qisman tuzatadi:** imlo variantlari va translit "
        f"({shares.get('spelling', 0) + shares.get('russian', 0):.0f}%). Subword tokenizatsiya "
        '"yahwi" / "yaxshi" kabi variantlarni yaqinlashtiradi, lekin XLM-R o\'zbekcha lotin '
        "translitni kam ko'rgan.",
        f"- **Tuzata olmaydi (~{shares.get('label_noise', 0):.0f}%):** label shovqini. Yulduz "
        "bahosi matnga zid bo'lsa (3-bo'limdagi eng ishonchli xatolar deyarli hammasi shunday: "
        '"zo\'r gapyo rahmat" 1-2★), har qanday model "xato" qiladi. Bu xatolar test '
        "metrikasining shiftini pasaytiradi." + _sarcasm_note(review),
        f"- **Neutral sinf** eng zaif (test F1 {neutral['f1']:.3f}, recall "
        f"{neutral['recall']:.3f}): 3★ sharhlar ko'pincha yumshoq shikoyat yoki yumshoq maqtov, "
        "ya'ni bu sinfning o'zi noaniq. Transformer bilan ham eng past F1 shu sinfda "
        "bo'lishi kutiladi.",
    ]


def _negation_conclusion(negation: pd.DataFrame, shares: dict[str, float]) -> str:
    """Inkor testi va qo'lda namuna natijasiga qarab inkor haqidagi xulosa."""
    flipped, total = int(negation["flipped"].sum()), len(negation)
    if flipped >= 0.8 * total:
        head = (
            f"- **Inkor:** qisqa juftliklarda baseline inkorni ushlaydi ({flipped} / {total}), "
            "chunki word bigramlar (`yaxshi emas`, `zo'r emas`) va `-ma-` char n-grammalari "
            "(`madi`, `may`) eng kuchli negative belgilar orasida."
        )
    else:
        head = (
            f"- **Inkor:** baseline qisqa juftliklarning ham atigi {flipped} / {total} tasida "
            "inkorni sezdi, transformer bu yerda katta yaxshilanish berishi kutiladi."
        )
    return (
        head + " Qoidalar xatolarning ko'p qismida inkor so'zini topadi, lekin qo'lda namunada "
        f"inkor asosiy sabab bo'lgan xatolar atigi {shares.get('negation', 0):.0f}%: inkor "
        'odatda aralash gap ichida keladi ("rasmdagidek yemas, undanam chiroyli").'
    )


def _sarcasm_note(review: pd.DataFrame | None) -> str:
    """Qo'lda namunada kinoya bo'lmasa, shuni qayd etadi."""
    if review is None or (review[CATEGORY_COLUMN] == "sarcasm").any():
        return ""
    return " Qo'lda ko'rilgan namunada kinoya uchramadi."


def _review_shares(review: pd.DataFrame | None) -> dict[str, float]:
    """Qo'lda namunadagi kategoriyalar ulushi (%)."""
    if review is None:
        return {}
    labeled = review[review[CATEGORY_COLUMN] != ""]
    if labeled.empty:
        return {}
    return (labeled[CATEGORY_COLUMN].value_counts(normalize=True) * 100).to_dict()


def build_report(
    frame: pd.DataFrame,
    model: Any,
    config: dict[str, Any],
    vocabulary: set[str],
    review: pd.DataFrame | None,
) -> str:
    """Barcha bo'limlarni bitta Markdown hisobotga yig'adi."""
    errors = errors_only(frame)
    negation = negation_test(model)
    sections = [
        section_summary(frame, config),
        section_pairs(frame),
        section_categories(errors, vocabulary, review),
        section_confident(errors),
        section_features(top_features(model)),
        section_negation(negation),
        section_conclusions(frame, review, negation),
    ]
    return "\n".join(line for section in sections for line in section) + "\n"


# ---------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    parser = argparse.ArgumentParser(description="Baseline xatolarini tahlil qiladi.")
    parser.add_argument(
        "--export-review",
        action="store_true",
        help=f"Qo'lda kategoriyalash uchun {REVIEW_SAMPLE_SIZE} ta xato namunasini yozadi",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Hisobotni yoki qo'lda ko'rib chiqish namunasini yaratadi."""
    from uz_sentiment.baseline import load_split

    args = parse_args(argv)
    try:
        model = load_model(BASELINE_MODEL_PATH).model
        test, train = load_split("test"), load_split("train")
    except FileNotFoundError as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    frame = predict_frame(model, test)
    if args.export_review:
        if REVIEW_PATH.exists():
            print(f"Xato: {REVIEW_PATH} allaqachon bor, ustiga yozilmaydi.", file=sys.stderr)
            return 1
        review_sample(errors_only(frame)).to_csv(REVIEW_PATH, index=False)
        print(f"Saqlandi: {REVIEW_PATH}. `category` ustunini to'ldiring: {list(CATEGORIES)}")
        return 0
    config = json.loads(BASELINE_CONFIG_PATH.read_text(encoding="utf-8"))
    report = build_report(frame, model, config, train_vocabulary(train), load_review())
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Saqlandi: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
