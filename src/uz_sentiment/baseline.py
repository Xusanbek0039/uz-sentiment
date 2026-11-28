"""TF-IDF + chiziqli model baseline tajribalari: grid, val bo'yicha tanlash, test va saqlash.

Ishga tushirish:
    python -m uz_sentiment.baseline            # barcha tajribalar, eng yaxshisi test'da
    python -m uz_sentiment.baseline --only E4  # bitta tajriba, model saqlanmaydi
"""

import argparse
import json
import pickle
import sys
import time
from dataclasses import dataclass
from datetime import date
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uz_sentiment.config import (
    BASELINE_CONFIG_PATH,
    BASELINE_MODEL_PATH,
    BASELINE_REPORTS_DIR,
    EXPERIMENTS_PATH,
    LABEL_COLUMN,
    LABELS,
    N_OCCURRENCES_COLUMN,
    PROCESSED_DIR,
    RANDOM_SEED,
    TEXT_COLUMN,
)
from uz_sentiment.evaluate import (
    align_proba,
    compute_metrics,
    plot_confusion_matrix,
    plot_per_class_f1,
    save_metrics,
)

# Belgilar sozlamalari. Word tokenlarida apostrof saqlanadi: "zo'r" -> "zo'r" (standart
# naqsh "zo" ga kesib qo'yadi).
WORD_TOKEN_PATTERN: str = r"(?u)[\w']+"
WORD_NGRAM_RANGE: tuple[int, int] = (1, 2)
CHAR_NGRAM_RANGE: tuple[int, int] = (2, 5)

# Kichik grid
GRID_C: tuple[float, ...] = (0.3, 1.0, 3.0)
# 5-kun: E4 ning eng yaxshi C qiymati grid chegarasida (0.3) chiqdi, pastroq qiymatlar
GRID_C_EXTENSION: tuple[float, ...] = (0.1, 0.03)
GRID_MIN_DF: tuple[int, ...] = (2, 5)
GRID_MAX_FEATURES: tuple[int, ...] = (200_000, 500_000)

# liblinear 3 sinfni to'g'ridan-to'g'ri qo'llamaydi, shuning uchun OneVsRest bilan o'raladi.
# saga bu hajmda bitta fit uchun 10 daqiqadan ko'p vaqt oldi, OvR+liblinear esa ~45 s.
LOGREG_SOLVER: str = "liblinear"
LOGREG_MAX_ITER: int = 1000
SVC_MAX_ITER: int = 5000

FEATURE_SETS: tuple[str, ...] = ("word", "char", "word+char")
BEST_FEATURES_SOURCE: str = "E4"


@dataclass(frozen=True)
class Experiment:
    """Bitta tajriba ta'rifi."""

    id: str
    description: str
    features: str
    classifier: str
    class_weight: str | None
    sample_weight: bool = False
    reuse_best_of: str | None = None
    # None: manba tajribaning eng yaxshi C qiymati ishlatiladi
    c_grid: tuple[float, ...] | None = GRID_C


EXPERIMENTS: dict[str, Experiment] = {
    exp.id: exp
    for exp in (
        Experiment("E1", "word TF-IDF (1-2), LogReg", "word", "logreg", None),
        Experiment("E2", "word TF-IDF (1-2), LogReg, balanced", "word", "logreg", "balanced"),
        Experiment("E3", "char_wb TF-IDF (2-5), LogReg, balanced", "char", "logreg", "balanced"),
        Experiment("E4", "word + char_wb, LogReg, balanced", "word+char", "logreg", "balanced"),
        Experiment(
            "E4c",
            "E4 eng yaxshi belgilari, kichikroq C (grid kengaytmasi)",
            "word+char",
            "logreg",
            "balanced",
            reuse_best_of=BEST_FEATURES_SOURCE,
            c_grid=GRID_C_EXTENSION,
        ),
        Experiment(
            "E5",
            "E4 eng yaxshisi + sample_weight=log1p(n_occurrences)",
            "word+char",
            "logreg",
            "balanced",
            sample_weight=True,
            reuse_best_of=BEST_FEATURES_SOURCE,
            c_grid=None,
        ),
        Experiment(
            "E6",
            "E4 belgilari + LinearSVC, balanced",
            "word+char",
            "linearsvc",
            "balanced",
            reuse_best_of=BEST_FEATURES_SOURCE,
        ),
    )
}

DUMMY_EXPERIMENTS: dict[str, tuple[str, str]] = {
    "D1": ("Majority class (hammasi positive)", "most_frequent"),
    "D2": ("Stratified random", "stratified"),
}


# ---------------------------------------------------------------- ma'lumot


def load_split(name: str, directory: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Bitta bo'linmani o'qiydi. Fayl yo'q bo'lsa preprocess'ni ishga tushirishni aytadi."""
    path = directory / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} topilmadi. Avval `python -m uz_sentiment.preprocess` ni ishga tushiring."
        )
    return pd.read_parquet(path)


def occurrence_weights(df: pd.DataFrame) -> np.ndarray:
    """Har bir matn uchun og'irlik: log1p(n_occurrences)."""
    return np.log1p(df[N_OCCURRENCES_COLUMN].to_numpy(dtype="float64"))


# ---------------------------------------------------------------- model qismlari


def build_features(features: str, min_df: int, max_features: int | None) -> Any:
    """Belgilar ajratuvchini yaratadi: word, char_wb yoki ularning FeatureUnion'i.

    `max_features` faqat char qismiga qo'llanadi.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion

    if features not in FEATURE_SETS:
        raise ValueError(f"Noma'lum belgilar turi: {features!r}. Mumkin: {FEATURE_SETS}")
    word = TfidfVectorizer(
        token_pattern=WORD_TOKEN_PATTERN,
        ngram_range=WORD_NGRAM_RANGE,
        min_df=min_df,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=CHAR_NGRAM_RANGE,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
    )
    if features == "word":
        return word
    if features == "char":
        return char
    return FeatureUnion([("word", word), ("char", char)])


def build_classifier(classifier: str, c: float, class_weight: str | None) -> Any:
    """Chiziqli klassifikatorni yaratadi: OvR LogisticRegression (liblinear) yoki LinearSVC.

    OvR'da class_weight har bir ikkilik masala (sinf / qolganlari) uchun alohida qo'llanadi.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.svm import LinearSVC

    if classifier == "logreg":
        return OneVsRestClassifier(
            LogisticRegression(
                C=c,
                class_weight=class_weight,
                solver=LOGREG_SOLVER,
                max_iter=LOGREG_MAX_ITER,
                random_state=RANDOM_SEED,
            )
        )
    if classifier == "linearsvc":
        return LinearSVC(
            C=c, class_weight=class_weight, max_iter=SVC_MAX_ITER, random_state=RANDOM_SEED
        )
    raise ValueError(f"Noma'lum klassifikator: {classifier!r}. Mumkin: logreg, linearsvc")


def build_pipeline(features: Any, classifier: Any) -> Any:
    """Belgilar va klassifikatorni bitta sklearn Pipeline'ga birlashtiradi."""
    from sklearn.pipeline import Pipeline

    return Pipeline([("features", features), ("clf", classifier)])


def model_size_mb(model: Any) -> float:
    """Modelning pickle ko'rinishidagi hajmi (MB)."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1024**2


def n_features(features: Any) -> int:
    """O'rgatilgan belgilar ajratuvchidagi belgilar soni."""
    return len(features.get_feature_names_out())


# ---------------------------------------------------------------- grid


def grid_points(experiment: Experiment, best_params: dict[str, Any] | None) -> list[dict]:
    """Tajriba uchun grid nuqtalari ro'yxati."""
    if experiment.reuse_best_of is not None:
        if best_params is None:
            raise ValueError(
                f"{experiment.id} uchun {experiment.reuse_best_of} ning eng yaxshi parametrlari "
                f"kerak. Avval `python -m uz_sentiment.baseline --only "
                f"{experiment.reuse_best_of}` ni ishga tushiring."
            )
        base = {key: best_params[key] for key in ("min_df", "max_features")}
        c_values = experiment.c_grid or (best_params["C"],)
        return [{**base, "C": c} for c in c_values]
    caps: tuple[int | None, ...] = (None,) if experiment.features == "word" else GRID_MAX_FEATURES
    return [
        {"min_df": min_df, "max_features": cap, "C": c}
        for min_df, cap, c in product(GRID_MIN_DF, caps, experiment.c_grid or GRID_C)
    ]


@dataclass
class FittedFeatures:
    """Bir marta o'rgatilgan belgilar va ularning train/val matritsalari."""

    features: Any
    x_train: Any
    x_val: Any
    seconds: float
    char_vocab: int | None


def fit_features(
    features: str, min_df: int, max_features: int | None, train: pd.DataFrame, val: pd.DataFrame
) -> FittedFeatures:
    """Belgilarni train'da o'rgatadi va train/val'ni o'zgartiradi, vaqtni o'lchaydi."""
    start = time.perf_counter()
    extractor = build_features(features, min_df, max_features)
    x_train = extractor.fit_transform(train[TEXT_COLUMN])
    x_val = extractor.transform(val[TEXT_COLUMN])
    seconds = time.perf_counter() - start
    return FittedFeatures(extractor, x_train, x_val, seconds, _char_vocab_size(extractor))


def _char_vocab_size(extractor: Any) -> int | None:
    """Char qismining lug'at hajmi (char qismi bo'lmasa None)."""
    char = dict(getattr(extractor, "transformer_list", [])).get("char", extractor)
    if getattr(char, "analyzer", None) != "char_wb":
        return None
    return len(char.vocabulary_)


def is_redundant_cap(point: dict, char_vocab_sizes: dict[int, int]) -> bool:
    """max_features lug'at hajmidan katta bo'lsa, kichikroq cap bilan natija bir xil bo'ladi."""
    cap = point["max_features"]
    smaller = [c for c in GRID_MAX_FEATURES if cap is not None and c < cap]
    vocab = char_vocab_sizes.get(point["min_df"])
    return bool(smaller) and vocab is not None and vocab < max(smaller)


# ---------------------------------------------------------------- bitta nuqtani o'qitish


def fit_point(
    experiment: Experiment, point: dict, fitted: FittedFeatures, train: pd.DataFrame
) -> tuple[Any, float]:
    """Klassifikatorni tayyor belgilarda o'qitadi va Pipeline hamda o'qitish vaqtini qaytaradi."""
    classifier = build_classifier(experiment.classifier, point["C"], experiment.class_weight)
    weights = occurrence_weights(train) if experiment.sample_weight else None
    start = time.perf_counter()
    fit_classifier(classifier, fitted.x_train, train[LABEL_COLUMN], weights)
    seconds = time.perf_counter() - start
    return build_pipeline(fitted.features, classifier), seconds


def fit_classifier(classifier: Any, x: Any, y: pd.Series, weights: np.ndarray | None) -> Any:
    """Klassifikatorni o'qitadi. OvR ichidagi modelga sample_weight metadata routing orqali
    uzatiladi (sklearn OneVsRestClassifier boshqacha qabul qilmaydi)."""
    import sklearn

    if weights is None:
        return classifier.fit(x, y)
    inner = getattr(classifier, "estimator", None)
    if inner is None:
        return classifier.fit(x, y, sample_weight=weights)
    with sklearn.config_context(enable_metadata_routing=True):
        inner.set_fit_request(sample_weight=True)
        return classifier.fit(x, y, sample_weight=weights)


def result_row(
    experiment_id: str,
    description: str,
    params: dict,
    metrics: dict[str, Any] | None,
    timing: tuple[float, float],
    size: float | None,
    feature_count: int | None,
    note: str = "",
) -> dict[str, Any]:
    """experiments.csv uchun bitta qator."""
    per_class = metrics["per_class"] if metrics else {}
    return {
        "id": experiment_id,
        "description": description,
        "params": json.dumps(params, ensure_ascii=False),
        "val_macro_f1": metrics["macro_f1"] if metrics else np.nan,
        "val_accuracy": metrics["accuracy"] if metrics else np.nan,
        **{f"val_f1_{label}": per_class[label]["f1"] if metrics else np.nan for label in LABELS},
        "vectorize_seconds": round(timing[0], 1),
        "fit_seconds": round(timing[1], 1),
        "size_mb": round(size, 2) if size is not None else np.nan,
        "n_features": feature_count if feature_count is not None else np.nan,
        "note": note,
    }


# ---------------------------------------------------------------- tajribalarni ishga tushirish


@dataclass
class ExperimentResult:
    """Tajriba natijasi: CSV qatorlari va eng yaxshi grid nuqtasi."""

    rows: list[dict[str, Any]]
    best_params: dict[str, Any] | None
    best_metrics: dict[str, Any] | None
    best_model: Any


def run_dummy(experiment_id: str, train: pd.DataFrame, val: pd.DataFrame) -> ExperimentResult:
    """Trivial baseline: DummyClassifier (majority yoki stratified random)."""
    from sklearn.dummy import DummyClassifier

    description, strategy = DUMMY_EXPERIMENTS[experiment_id]
    model = DummyClassifier(strategy=strategy, random_state=RANDOM_SEED)
    start = time.perf_counter()
    model.fit(train[[TEXT_COLUMN]], train[LABEL_COLUMN])
    seconds = time.perf_counter() - start
    metrics = compute_metrics(val[LABEL_COLUMN].tolist(), model.predict(val[[TEXT_COLUMN]]))
    params = {"strategy": strategy}
    row = result_row(
        experiment_id, description, params, metrics, (0.0, seconds), model_size_mb(model), 0
    )
    return ExperimentResult([row], params, metrics, model)


def run_experiment(
    experiment: Experiment,
    train: pd.DataFrame,
    val: pd.DataFrame,
    best_params: dict[str, Any] | None = None,
    log: Any = print,
) -> ExperimentResult:
    """Grid nuqtalarini o'qitadi va val macro-F1 bo'yicha eng yaxshisini tanlaydi."""
    rows: list[dict[str, Any]] = []
    best = ExperimentResult(rows, None, None, None)
    char_vocab_sizes: dict[int, int] = {}
    cache: dict[tuple, FittedFeatures] = {}
    for point in grid_points(experiment, best_params):
        if is_redundant_cap(point, char_vocab_sizes):
            note = "o'tkazildi: char lug'ati kichikroq max_features'dan ham kichik, natija bir xil"
            rows.append(
                result_row(
                    experiment.id,
                    experiment.description,
                    point,
                    None,
                    (0.0, 0.0),
                    None,
                    None,
                    note,
                )
            )
            continue
        key = (experiment.features, point["min_df"], point["max_features"])
        if key not in cache:
            cache.clear()
            cache[key] = fit_features(*key, train, val)
        fitted = cache[key]
        if fitted.char_vocab is not None:
            char_vocab_sizes.setdefault(point["min_df"], fitted.char_vocab)
        model, fit_seconds = fit_point(experiment, point, fitted, train)
        metrics = compute_metrics(
            val[LABEL_COLUMN].tolist(), model.named_steps["clf"].predict(fitted.x_val)
        )
        rows.append(
            result_row(
                experiment.id,
                experiment.description,
                point,
                metrics,
                (fitted.seconds, fit_seconds),
                model_size_mb(model),
                n_features(fitted.features),
            )
        )
        log(
            f"  {experiment.id} {point} -> val macro-F1 {metrics['macro_f1']:.4f} "
            f"({fitted.seconds:.0f}+{fit_seconds:.0f} s)"
        )
        if best.best_metrics is None or metrics["macro_f1"] > best.best_metrics["macro_f1"]:
            best.best_params, best.best_metrics, best.best_model = point, metrics, model
    return best


# ---------------------------------------------------------------- natijalarni yig'ish


def experiments_table(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """CSV qatorlarini DataFrame'ga aylantiradi, har tajribaning eng yaxshi nuqtasini belgilaydi."""
    table = pd.DataFrame(rows)
    scores = table["val_macro_f1"].fillna(-1.0)
    best_index = scores.groupby(table["id"]).idxmax()
    table["best_in_experiment"] = table.index.isin(best_index.to_numpy())
    return table


def _experiment_order(ids: pd.Series) -> pd.Series:
    """Tajribalarni D1, D2, E1 ... E6 tartibida saralash uchun kalit."""
    order = {name: i for i, name in enumerate([*DUMMY_EXPERIMENTS, *EXPERIMENTS])}
    return ids.map(order)


def merge_with_existing(table: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Mavjud CSV'dagi shu tajriba qatorlarini yangilari bilan almashtiradi (--only rejimi)."""
    if not path.exists():
        return table
    existing = pd.read_csv(path)
    kept = existing[~existing["id"].isin(table["id"].unique())]
    merged = pd.concat([kept, table], ignore_index=True)
    merged = merged.sort_values("id", key=_experiment_order, kind="stable")
    return merged.reset_index(drop=True)


def best_params_from_csv(experiment_id: str, path: Path = EXPERIMENTS_PATH) -> dict | None:
    """CSV'dan tajribaning eng yaxshi grid nuqtasi parametrlarini o'qiydi."""
    if not path.exists():
        return None
    table = pd.read_csv(path)
    rows = table[(table["id"] == experiment_id) & table["best_in_experiment"]]
    return None if rows.empty else json.loads(rows.iloc[0]["params"])


def format_table(table: pd.DataFrame, overall_best: str | None) -> str:
    """Har bir tajribaning eng yaxshi nuqtasini konsol jadvaliga aylantiradi."""
    header = (
        f"{'ID':<4} {'macro-F1':>8} {'acc':>6} {'F1 neg':>7} {'F1 neu':>7} {'F1 pos':>7} "
        f"{'vaqt,s':>7} {'MB':>6}  parametrlar"
    )
    lines = [header, "-" * len(header)]
    for _, row in table[table["best_in_experiment"]].iterrows():
        marker = "  <-- eng yaxshi" if row["id"] == overall_best else ""
        seconds = row["vectorize_seconds"] + row["fit_seconds"]
        lines.append(
            f"{row['id']:<4} {row['val_macro_f1']:>8.4f} {row['val_accuracy']:>6.3f} "
            f"{row['val_f1_negative']:>7.3f} {row['val_f1_neutral']:>7.3f} "
            f"{row['val_f1_positive']:>7.3f} {seconds:>7.1f} {row['size_mb']:>6.1f}  "
            f"{row['params']}{marker}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------- yakuniy model


def save_model(model: Any, config: dict[str, Any], model_path: Path, config_path: Path) -> None:
    """Modelni joblib, sozlamalarni JSON sifatida saqlaydi."""
    import joblib

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", "utf-8")


def model_config(
    experiment: Experiment, params: dict, val_metrics: dict, train_size: int
) -> dict[str, Any]:
    """Saqlanadigan model haqidagi ma'lumot (config.json)."""
    import sklearn

    return {
        "experiment_id": experiment.id,
        "description": experiment.description,
        "params": params,
        "features": experiment.features,
        "classifier": experiment.classifier,
        "solver": LOGREG_SOLVER if experiment.classifier == "logreg" else None,
        "class_weight": experiment.class_weight,
        "sample_weight": "log1p(n_occurrences)" if experiment.sample_weight else None,
        "word_token_pattern": WORD_TOKEN_PATTERN,
        "word_ngram_range": list(WORD_NGRAM_RANGE),
        "char_ngram_range": list(CHAR_NGRAM_RANGE),
        "labels": list(LABELS),
        "val_macro_f1": val_metrics["macro_f1"],
        "train_size": train_size,
        "sklearn_version": sklearn.__version__,
        "random_seed": RANDOM_SEED,
        "created": date.today().isoformat(),
    }


def evaluate_on_test(model: Any, test: pd.DataFrame, reports_dir: Path) -> dict[str, Any]:
    """Eng yaxshi modelni test'da bir marta baholaydi, metrikalar va matritsani saqlaydi."""
    y_true = test[LABEL_COLUMN].tolist()
    y_pred = model.predict(test[TEXT_COLUMN])
    has_proba = hasattr(model, "predict_proba")
    y_proba = (
        align_proba(model.predict_proba(test[TEXT_COLUMN]), model.classes_) if has_proba else None
    )
    metrics = compute_metrics(y_true, y_pred, y_proba)
    save_metrics(metrics, reports_dir / "test_metrics.json")
    plot_confusion_matrix(y_true, y_pred, reports_dir / "confusion_matrix.png")
    return metrics


# ---------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    parser = argparse.ArgumentParser(description="TF-IDF baseline tajribalarini ishga tushiradi.")
    parser.add_argument(
        "--only",
        choices=[*DUMMY_EXPERIMENTS, *EXPERIMENTS],
        help="Faqat bitta tajriba (model saqlanmaydi, test'ga tegilmaydi)",
    )
    return parser.parse_args(argv)


def run_one(
    experiment_id: str,
    train: pd.DataFrame,
    val: pd.DataFrame,
    previous: dict[str, ExperimentResult],
) -> ExperimentResult:
    """ID bo'yicha bitta tajribani (trivial yoki asosiy) ishga tushiradi."""
    if experiment_id in DUMMY_EXPERIMENTS:
        return run_dummy(experiment_id, train, val)
    experiment = EXPERIMENTS[experiment_id]
    best_params = None
    if experiment.reuse_best_of is not None:
        source = previous.get(experiment.reuse_best_of)
        if source is not None:
            best_params = source.best_params
        else:
            best_params = best_params_from_csv(experiment.reuse_best_of)
    return run_experiment(experiment, train, val, best_params)


def finalize(
    results: dict[str, ExperimentResult], train: pd.DataFrame, test: pd.DataFrame
) -> tuple[str, dict[str, Any]]:
    """Eng yaxshi tajriba modelini saqlaydi, test'da baholaydi va grafikalarni chizadi."""
    best_id = max(EXPERIMENTS, key=lambda key: results[key].best_metrics["macro_f1"])
    best = results[best_id]
    config = model_config(EXPERIMENTS[best_id], best.best_params, best.best_metrics, len(train))
    save_model(best.best_model, config, BASELINE_MODEL_PATH, BASELINE_CONFIG_PATH)
    test_metrics = evaluate_on_test(best.best_model, test, BASELINE_REPORTS_DIR)
    comparison = {key: result.best_metrics for key, result in results.items()}
    comparison[f"{best_id} (test)"] = test_metrics
    plot_per_class_f1(comparison, BASELINE_REPORTS_DIR / "per_class_f1.png")
    return best_id, test_metrics


def main(argv: list[str] | None = None) -> int:
    """Tajribalarni ishga tushiradi, natijalarni saqlaydi va jadvalni chiqaradi."""
    args = parse_args(argv)
    try:
        train, val = load_split("train"), load_split("val")
    except FileNotFoundError as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    ids = [args.only] if args.only else [*DUMMY_EXPERIMENTS, *EXPERIMENTS]
    results: dict[str, ExperimentResult] = {}
    for experiment_id in ids:
        print(f"{experiment_id} boshlandi...", flush=True)
        start = time.perf_counter()
        try:
            results[experiment_id] = run_one(experiment_id, train, val, results)
        except ValueError as exc:
            print(f"Xato: {exc}", file=sys.stderr)
            return 1
        print(f"{experiment_id} tugadi: {time.perf_counter() - start:.0f} s", flush=True)
    table = experiments_table([row for result in results.values() for row in result.rows])
    if args.only:
        table = merge_with_existing(table, EXPERIMENTS_PATH)
    EXPERIMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(EXPERIMENTS_PATH, index=False)
    best_id = None
    if not args.only:
        best_id, test_metrics = finalize(results, train, load_split("test"))
        print(
            f"\nTest ({best_id}): macro-F1 {test_metrics['macro_f1']:.4f}, "
            f"accuracy {test_metrics['accuracy']:.4f}"
        )
    print(f"\nSaqlandi: {EXPERIMENTS_PATH}\n")
    print(format_table(table, best_id))
    return 0


if __name__ == "__main__":
    sys.exit(main())
