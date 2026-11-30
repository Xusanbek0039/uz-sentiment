"""Eng yaxshi transformer va TF-IDF baseline (E4) ni test to'plamida solishtirish.

Test to'plamiga faqat val macro-F1 bo'yicha tanlangan bitta transformer bilan tegiladi.

Ishga tushirish: python -m uz_sentiment.compare [--run-id tahrirchi-base_sqrt]
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uz_sentiment.config import (
    BASELINE_MODEL_PATH,
    COMPARISON_REPORTS_DIR,
    EXPERIMENTS_PATH,
    LABEL_COLUMN,
    LABELS,
    RANDOM_SEED,
    TEXT_COLUMN,
    TRANSFORMER_EXPERIMENTS_PATH,
    TRANSFORMER_MODELS_DIR,
    TRANSFORMER_REPORTS_DIR,
)
from uz_sentiment.error_analysis import CATEGORIES, NEGATION_PAIRS, REVIEW_PATH
from uz_sentiment.evaluate import (
    compute_metrics,
    mcnemar_test,
    plot_confusion_matrix,
    plot_per_class_f1,
    save_metrics,
)
from uz_sentiment.predict import Predictor, TransformerClassifier, load_model, ordered_proba

BASELINE_ID: str = "E4"
SPEED_SAMPLE_SIZE: int = 1000
SPEED_WARMUP_SIZE: int = 32
SIGNIFICANCE_LEVEL: float = 0.05

# Murakkabroq juftliklar: (matn, kutilgan sinf). Kutilgan sinf - inson bahosi (taxminiy)
HARD_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    (
        ("sifati yaxshi lekin kech keldi", "neutral"),
        ("kech keldi lekin sifati juda zo'r", "positive"),
    ),
    (("yomon emas lekin zo'r ham emas", "neutral"), ("yomon emas, juda zo'r ekan", "positive")),
    (
        ("rasmdagidek emas, undan ham chiroyli", "positive"),
        ("rasmdagidek emas, ancha xunuk", "negative"),
    ),
    (
        ("yoqmaydi deb o'ylagandim, lekin juda yoqdi", "positive"),
        ("avval yoqdi, lekin bir haftada buzildi", "negative"),
    ),
    (
        ("narxiga arzimaydi, sifati past", "negative"),
        ("narxi qimmat, lekin sifati bunga arziydi", "positive"),
    ),
    (
        ("hech qanday muammo yo'q", "positive"),
        ("muammosi ko'p, hech narsasi ishlamaydi", "negative"),
    ),
    (
        ("sotuvchi yaxshi, lekin mahsulot sifatsiz", "negative"),
        ("mahsulot sifatsiz emas, o'rtacha", "neutral"),
    ),
    (("kutganimdek emas", "negative"), ("kutganimdan ham yaxshi chiqdi", "positive")),
    (
        ("tavsiya qilmayman, pulingizga achinasiz", "negative"),
        ("tavsiya qilaman, pulingizga achinmaysiz", "positive"),
    ),
    (("zo'r emas", "negative"), ("zo'r emas deganlar adashadi, juda zo'r", "positive")),
]


# ---------------------------------------------------------------- tanlash va yuklash


def best_transformer_run(path: Path = TRANSFORMER_EXPERIMENTS_PATH) -> pd.Series:
    """Val macro-F1 bo'yicha eng yaxshi transformer tajribasi."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} topilmadi. Avval transformer o'qiting: "
            "`python -m uz_sentiment.transformer.train` yoki Colab notebook."
        )
    table = pd.read_csv(path)
    return table.sort_values("val_macro_f1", ascending=False).iloc[0]


def baseline_row(path: Path = EXPERIMENTS_PATH) -> pd.Series:
    """experiments.csv dagi E4 ning eng yaxshi grid nuqtasi."""
    table = pd.read_csv(path)
    rows = table[(table["id"] == BASELINE_ID) & table["best_in_experiment"]]
    return rows.iloc[0]


def test_proba(predictor: Predictor, texts: list[str]) -> np.ndarray:
    """Test matnlari uchun ehtimolliklar (LABELS tartibida). Matnlar allaqachon normallashgan."""
    return ordered_proba(predictor.model, texts)


def labels_from_proba(proba: np.ndarray) -> list[str]:
    """Har bir qator uchun eng ehtimolli sinf."""
    return [LABELS[i] for i in proba.argmax(axis=1)]


# ---------------------------------------------------------------- trivial baseline'lar (test)


def dummy_test_metrics(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """D1 (majority) va D2 (stratified random) ning test metrikalari."""
    from sklearn.dummy import DummyClassifier

    results = {}
    for name, strategy in (("D1", "most_frequent"), ("D2", "stratified")):
        model = DummyClassifier(strategy=strategy, random_state=RANDOM_SEED)
        model.fit(train[[TEXT_COLUMN]], train[LABEL_COLUMN])
        results[name] = compute_metrics(
            test[LABEL_COLUMN].tolist(), model.predict(test[[TEXT_COLUMN]]).tolist()
        )
    return results


# ---------------------------------------------------------------- tezlik va hajm


def cpu_seconds_per_1000(predictor: Predictor, texts: list[str]) -> float:
    """Predictor.predict (normalizatsiya bilan) 1000 ta matn uchun sarflagan vaqt (s)."""
    predictor.predict(texts[:SPEED_WARMUP_SIZE])
    start = time.perf_counter()
    predictor.predict(texts)
    return (time.perf_counter() - start) * SPEED_SAMPLE_SIZE / len(texts)


def model_size_mb(path: Path) -> float:
    """Model fayli yoki papkasining hajmi (MB)."""
    files = [path] if path.is_file() else [file for file in path.rglob("*") if file.is_file()]
    return sum(file.stat().st_size for file in files) / 1024**2


# ---------------------------------------------------------------- inkor testlari


def negation_rows(predictors: dict[str, Predictor]) -> pd.DataFrame:
    """4-kundagi 10 ta juftlik + 10 ta murakkab juftlik uchun har bir model bashorati."""
    rows = []
    for i, (base, negated) in enumerate(NEGATION_PAIRS, start=1):
        rows += [_case("oddiy", i, base, None), _case("oddiy", i, negated, None)]
    for i, (first, second) in enumerate(HARD_PAIRS, start=1):
        rows += [_case("murakkab", i, *first), _case("murakkab", i, *second)]
    frame = pd.DataFrame(rows)
    for name, predictor in predictors.items():
        results = predictor.predict(frame["text"].tolist())
        frame[name] = [result["label"] for result in results]
        frame[f"{name}_p"] = [result["scores"][result["label"]] for result in results]
    return frame


def _case(kind: str, pair: int, text: str, expected: str | None) -> dict[str, Any]:
    """Inkor testi uchun bitta qator."""
    return {"kind": kind, "pair": pair, "text": text, "expected": expected}


def flipped_pairs(frame: pd.DataFrame, model: str) -> int:
    """Oddiy juftliklarda inkor qo'shilganda bashorat o'zgargan juftliklar soni."""
    simple = frame[frame["kind"] == "oddiy"]
    return int((simple.groupby("pair")[model].nunique() > 1).sum())


def hard_accuracy(frame: pd.DataFrame, model: str) -> int:
    """Murakkab juftliklarda kutilgan sinfga mos bashoratlar soni (20 tadan)."""
    hard = frame[frame["kind"] == "murakkab"]
    return int((hard[model] == hard["expected"]).sum())


# ---------------------------------------------------------------- qo'lda ko'rilgan 60 ta xato


def review_followup(review: pd.DataFrame, predictor: Predictor) -> pd.DataFrame:
    """E4 xato qilgan 60 ta misolda transformer bashorati va tuzatildimi."""
    results = predictor.predict(review[TEXT_COLUMN].tolist())
    followup = review.copy()
    followup["transformer_label"] = [result["label"] for result in results]
    followup["fixed"] = followup["transformer_label"] == followup["true_label"]
    return followup


def followup_by_category(followup: pd.DataFrame) -> pd.DataFrame:
    """Kategoriya bo'yicha: jami, tuzatilgan, ulush."""
    grouped = followup.groupby("category")["fixed"].agg(total="size", fixed="sum")
    grouped["share"] = grouped["fixed"] / grouped["total"]
    return grouped.sort_values("total", ascending=False)


# ---------------------------------------------------------------- Markdown


def _md_escape(text: str) -> str:
    """Markdown jadvali katagi uchun."""
    return text.replace("|", "\\|").replace("\n", " ")


def _f1_cells(metrics: dict[str, Any]) -> str:
    """Sinflar bo'yicha F1 kataklari."""
    return " | ".join(f"{metrics['per_class'][label]['f1']:.3f}" for label in LABELS)


def summary_markdown(info: dict[str, Any]) -> str:
    """reports/comparison/summary.md matni."""
    t_name, results = info["transformer_name"], info["test_metrics"]
    mcnemar = info["mcnemar"]
    significant = mcnemar["p_value"] < SIGNIFICANCE_LEVEL
    lines = [
        "# Baseline va transformer solishtirmasi (test to'plami)",
        "",
        f"Test: {info['test_size']} ta unikal matn. Transformer val macro-F1 bo'yicha tanlangan "
        f"(**{t_name}**, val macro-F1 {info['transformer_val_macro_f1']:.4f}) va test'da bir marta "
        "baholangan.",
        "",
        "| Model | Macro-F1 | Accuracy | F1 neg | F1 neu | F1 pos | O'qitish "
        "| CPU, 1000 matn | Hajm, MB |",
        "|---|:-:|:-:|:-:|:-:|:-:|--:|--:|--:|",
    ]
    for name, metrics in results.items():
        extra = info["costs"].get(name, {})
        lines.append(
            f"| {name} | {metrics['macro_f1']:.3f} | {metrics['accuracy']:.3f} | "
            f"{_f1_cells(metrics)} | {extra.get('train', '-')} | {extra.get('cpu', '-')} | "
            f"{extra.get('size', '-')} |"
        )
    lines += [
        "",
        "CPU tezligi `Predictor.predict` orqali (normalizatsiya bilan) o'lchangan, "
        f"{SPEED_SAMPLE_SIZE} ta test matni, {info['cpu_name']}. "
        "D1/D2 trivial baseline'lar test'da qayta hisoblangan.",
        "",
        "## McNemar testi (E4 va transformer)",
        "",
        "| | Soni |",
        "|---|--:|",
        f"| Ikkalasi to'g'ri | {mcnemar['both_correct']} |",
        f"| Faqat E4 to'g'ri | {mcnemar['a_correct_b_wrong']} |",
        f"| Faqat transformer to'g'ri | {mcnemar['a_wrong_b_correct']} |",
        f"| Ikkalasi xato | {mcnemar['both_wrong']} |",
        "",
        f"Statistika ({mcnemar['method']}): {mcnemar['statistic']:.2f}, "
        f"p-qiymat **{mcnemar['p_value']:.2e}**. "
        + (
            f"p < {SIGNIFICANCE_LEVEL}: farq statistik ahamiyatli."
            if significant
            else f"p ≥ {SIGNIFICANCE_LEVEL}: farq statistik ahamiyatli emas."
        ),
        "",
        "## Grafiklar",
        "",
        "![Sinflar bo'yicha F1](per_class_f1.png)",
        "",
        "![Transformer chalkashlik matritsasi](../transformer/confusion_matrix.png)",
        "",
    ]
    return "\n".join(lines)


def followup_markdown(followup: pd.DataFrame) -> str:
    """reports/comparison/manual_review_followup.md matni."""
    by_category = followup_by_category(followup)
    total_fixed = int(followup["fixed"].sum())
    lines = [
        "# Qo'lda ko'rilgan 60 ta E4 xatosi: transformer nechtasini tuzatdi",
        "",
        "Namuna: `reports/baseline/manual_review.csv` (E4 ning test xatolaridan tasodifiy 60 ta, "
        'seed=42). "Tuzatdi" = transformer bashorati haqiqiy labelga teng.',
        "",
        f"**Jami: {total_fixed} / {len(followup)} tuzatildi.**",
        "",
        "| Kategoriya | Jami | Tuzatildi | Ulush |",
        "|---|--:|--:|--:|",
    ]
    for category, row in by_category.iterrows():
        lines.append(
            f"| {CATEGORIES[category]} | {int(row['total'])} | {int(row['fixed'])} | "
            f"{row['share']:.0%} |"
        )
    lines += [
        "",
        'Label shovqini kategoriyasida "tuzatish" yaxshi belgi emas: u yerda matn mazmuni labelga '
        "zid, ya'ni labelga mos bashorat qilgan model matnni emas, shovqinni takrorlagan bo'ladi.",
        "",
        "## Barcha misollar",
        "",
        "| Kategoriya | Matn | Haqiqiy | E4 | Transformer | |",
        "|---|---|---|---|---|:-:|",
    ]
    for _, row in followup.sort_values(["category", "fixed"]).iterrows():
        mark = "✓" if row["fixed"] else ""
        lines.append(
            f"| {row['category']} | {_md_escape(row[TEXT_COLUMN][:110])} | {row['true_label']} | "
            f"{row['pred_label']} | {row['transformer_label']} | {mark} |"
        )
    return "\n".join(lines) + "\n"


def negation_markdown(frame: pd.DataFrame, models: list[str]) -> str:
    """reports/comparison/negation_test.md matni."""
    lines = [
        "# Inkor testi: E4 va transformer",
        "",
        "**Oddiy** juftliklar - 4-kundagi 10 ta (asl matn va uning inkori). Mezon: inkor "
        "qo'shilganda bashorat o'zgardimi. **Murakkab** juftliklar - aralash fikr va ikki "
        'qatlamli inkor; "kutilgan" sinf inson bahosi (taxminiy, bahsli bo\'lishi mumkin).',
        "",
        "| Model | Oddiy: bashorat o'zgardi | Murakkab: kutilganga mos |",
        "|---|:-:|:-:|",
    ]
    for model in models:
        lines.append(
            f"| {model} | {flipped_pairs(frame, model)} / 10 | {hard_accuracy(frame, model)} / 20 |"
        )
    for kind in ("oddiy", "murakkab"):
        part = frame[frame["kind"] == kind]
        header_expected = " Kutilgan |" if kind == "murakkab" else ""
        lines += [
            "",
            f"## {kind.capitalize()} juftliklar",
            "",
            "| # | Matn |" + header_expected + "".join(f" {m} |" for m in models),
            "|--:|---|" + (":-:|" if kind == "murakkab" else "") + ":-:|" * len(models),
        ]
        for _, row in part.iterrows():
            expected = f" {row['expected']} |" if kind == "murakkab" else ""
            cells = "".join(f" {row[m]} ({row[f'{m}_p']:.2f}) |" for m in models)
            lines.append(f"| {row['pair']} | {row['text']} |{expected}{cells}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- asosiy oqim


def _cpu_name() -> str:
    """Protsessor nomi (hisobot uchun)."""
    import platform

    return platform.processor() or platform.machine()


def run(run_id: str | None = None) -> dict[str, Any]:
    """Solishtirishni to'liq bajaradi va barcha hisobotlarni yozadi."""
    from uz_sentiment.baseline import load_split

    row = best_transformer_run()
    if run_id is not None:
        table = pd.read_csv(TRANSFORMER_EXPERIMENTS_PATH)
        row = table[table["run_id"] == run_id].iloc[0]
    run_dir = TRANSFORMER_MODELS_DIR / row["run_id"]
    t_name = f"{row['id']} ({row['run_id']})"
    train, test = load_split("train"), load_split("test")
    texts, y_true = test[TEXT_COLUMN].tolist(), test[LABEL_COLUMN].tolist()

    baseline = load_model(BASELINE_MODEL_PATH, backend="baseline")
    transformer = load_model(run_dir, backend="transformer")
    proba = {BASELINE_ID: test_proba(baseline, texts), t_name: test_proba(transformer, texts)}
    preds = {name: labels_from_proba(p) for name, p in proba.items()}
    metrics = {name: compute_metrics(y_true, preds[name], proba[name]) for name in proba}

    TRANSFORMER_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    save_metrics(
        {"run_id": row["run_id"], **metrics[t_name]}, TRANSFORMER_REPORTS_DIR / "test_metrics.json"
    )
    plot_confusion_matrix(y_true, preds[t_name], TRANSFORMER_REPORTS_DIR / "confusion_matrix.png")

    all_metrics = {**dummy_test_metrics(train, test), **metrics}
    COMPARISON_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_per_class_f1(all_metrics, COMPARISON_REPORTS_DIR / "per_class_f1.png")

    speed_texts = test.sample(SPEED_SAMPLE_SIZE, random_state=RANDOM_SEED)[TEXT_COLUMN].tolist()
    cpu_transformer = Predictor(TransformerClassifier.from_pretrained(run_dir, device="cpu"))
    base_row = baseline_row()
    costs = {
        BASELINE_ID: {
            "train": f"{base_row['vectorize_seconds'] + base_row['fit_seconds']:.0f} s (CPU)",
            "cpu": f"{cpu_seconds_per_1000(baseline, speed_texts):.2f} s",
            "size": f"{model_size_mb(BASELINE_MODEL_PATH):.0f}",
        },
        t_name: {
            "train": f"{row['train_minutes']:.0f} daq ({row['gpu_name']})",
            "cpu": f"{cpu_seconds_per_1000(cpu_transformer, speed_texts):.2f} s",
            "size": f"{model_size_mb(run_dir / 'model.safetensors'):.0f}",
        },
    }
    mcnemar = mcnemar_test(y_true, preds[BASELINE_ID], preds[t_name])
    info = {
        "transformer_name": t_name,
        "transformer_run_id": row["run_id"],
        "transformer_val_macro_f1": float(row["val_macro_f1"]),
        "baseline_val_macro_f1": float(base_row["val_macro_f1"]),
        "test_size": len(test),
        "test_metrics": all_metrics,
        "costs": costs,
        "mcnemar": mcnemar,
        "cpu_name": _cpu_name(),
    }
    (COMPARISON_REPORTS_DIR / "summary.md").write_text(summary_markdown(info), encoding="utf-8")

    review = pd.read_csv(REVIEW_PATH)
    followup = review_followup(review, transformer)
    (COMPARISON_REPORTS_DIR / "manual_review_followup.md").write_text(
        followup_markdown(followup), encoding="utf-8"
    )
    negation = negation_rows({BASELINE_ID: baseline, t_name: transformer})
    (COMPARISON_REPORTS_DIR / "negation_test.md").write_text(
        negation_markdown(negation, [BASELINE_ID, t_name]), encoding="utf-8"
    )
    info["review_fixed"] = followup_by_category(followup).to_dict(orient="index")
    info["negation"] = {
        model: {
            "simple_flipped": flipped_pairs(negation, model),
            "hard_correct": hard_accuracy(negation, model),
        }
        for model in (BASELINE_ID, t_name)
    }
    save_metrics(info, COMPARISON_REPORTS_DIR / "comparison.json")
    return info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    parser = argparse.ArgumentParser(description="E4 va eng yaxshi transformer'ni solishtiradi.")
    parser.add_argument(
        "--run-id", default=None, help="Berilmasa, val macro-F1 bo'yicha eng yaxshisi olinadi"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Solishtirishni ishga tushiradi va qisqa natijani chiqaradi."""
    args = parse_args(argv)
    try:
        info = run(args.run_id)
    except FileNotFoundError as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    for name, metrics in info["test_metrics"].items():
        print(f"{name:<40} macro-F1 {metrics['macro_f1']:.4f}  accuracy {metrics['accuracy']:.4f}")
    print(f"McNemar p = {info['mcnemar']['p_value']:.3e}")
    print(f"Saqlandi: {COMPARISON_REPORTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
