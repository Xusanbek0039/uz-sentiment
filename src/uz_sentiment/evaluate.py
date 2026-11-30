"""Model turiga bog'liq bo'lmagan baholash: metrikalar, grafikalar va xato misollar.

Funksiyalar faqat y_true / y_pred (ixtiyoriy y_proba) qabul qiladi, shuning uchun
TF-IDF baseline uchun ham, transformer uchun ham bir xil ishlatiladi.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uz_sentiment.config import LABEL_COLUMN, LABELS, RANDOM_SEED

TRUE_COLUMN: str = "true_label"
PRED_COLUMN: str = "pred_label"

# Grafikalar uchun ranglar: oq fon, yumshoq chiziqlar, har bir sinf uchun alohida rang
_SURFACE: str = "#ffffff"
_INK: str = "#0b0b0b"
_INK_SECONDARY: str = "#52514e"
_GRID: str = "#e1e0d9"
_AXIS: str = "#c3c2b7"
_CLASS_COLORS: dict[str, str] = {
    "negative": "#2a78d6",
    "neutral": "#eb6834",
    "positive": "#1baf7a",
}
_SEQUENTIAL_BLUES: list[str] = ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
_DPI: int = 150


def _check_lengths(y_true: Sequence[str], y_pred: Sequence[str]) -> None:
    """Haqiqiy va bashorat qilingan labellar soni tengligini tekshiradi."""
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true ({len(y_true)} ta) va y_pred ({len(y_pred)} ta) uzunliklari teng emas"
        )
    if len(y_true) == 0:
        raise ValueError("Baholash uchun kamida bitta misol kerak")


def compute_metrics(
    y_true: Sequence[str], y_pred: Sequence[str], y_proba: np.ndarray | None = None
) -> dict[str, Any]:
    """Accuracy, macro-F1, weighted-F1 va har bir sinf uchun precision/recall/F1/support.

    y_proba berilsa (ustunlar tartibi LABELS bo'yicha), log_loss ham hisoblanadi.
    """
    from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_recall_fscore_support

    _check_lengths(y_true, y_pred)
    labels = list(LABELS)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(labels)
        },
    }
    if y_proba is not None:
        metrics["log_loss"] = float(log_loss(y_true, y_proba, labels=labels))
    return metrics


def align_proba(proba: np.ndarray, classes: Sequence[str]) -> np.ndarray:
    """Ehtimolliklar ustunlarini model tartibidan (`classes`) LABELS tartibiga keltiradi."""
    classes = list(classes)
    missing = [label for label in LABELS if label not in classes]
    if missing:
        raise ValueError(f"Model sinflari orasida yo'q: {missing}. Model sinflari: {classes}")
    return np.asarray(proba)[:, [classes.index(label) for label in LABELS]]


def _confusion(y_true: Sequence[str], y_pred: Sequence[str], normalize: bool) -> np.ndarray:
    """LABELS tartibidagi chalkashlik matritsasini (ixtiyoriy qator bo'yicha ulush) qaytaradi."""
    from sklearn.metrics import confusion_matrix

    _check_lengths(y_true, y_pred)
    return confusion_matrix(
        y_true, y_pred, labels=list(LABELS), normalize="true" if normalize else None
    )


def _new_figure(width: float, height: float) -> tuple[Any, Any]:
    """Oq fonli bo'sh grafika yaratadi."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(width, height), facecolor=_SURFACE)
    ax.set_facecolor(_SURFACE)
    return fig, ax


def _save_figure(fig: Any, path: Path) -> None:
    """Grafikani PNG sifatida saqlaydi va xotiradan bo'shatadi."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI, facecolor=_SURFACE, bbox_inches="tight")
    plt.close(fig)


def _cell_text(count: int, share: float, normalize: bool) -> str:
    """Matritsa katagidagi yozuv: ulush va son yoki faqat son."""
    return f"{share:.1%}\n({count})" if normalize else f"{count}"


def plot_confusion_matrix(
    y_true: Sequence[str], y_pred: Sequence[str], path: Path, normalize: bool = True
) -> None:
    """Chalkashlik matritsasini PNG faylga chizadi (sinflar tartibi LABELS bo'yicha)."""
    from matplotlib.colors import LinearSegmentedColormap

    counts = _confusion(y_true, y_pred, normalize=False)
    values = _confusion(y_true, y_pred, normalize=True) if normalize else counts
    fig, ax = _new_figure(5.6, 4.8)
    cmap = LinearSegmentedColormap.from_list("ko'k", _SEQUENTIAL_BLUES)
    vmax = 1.0 if normalize else max(int(counts.max()), 1)
    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=vmax)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            dark_cell = values[i, j] > 0.55 * vmax
            ax.text(
                j,
                i,
                _cell_text(int(counts[i, j]), float(values[i, j]), normalize),
                ha="center",
                va="center",
                fontsize=10,
                color="#ffffff" if dark_cell else _INK,
            )
    ax.set_xticks(range(len(LABELS)), labels=list(LABELS))
    ax.set_yticks(range(len(LABELS)), labels=list(LABELS))
    ax.set_xlabel("Bashorat qilingan sinf", color=_INK_SECONDARY)
    ax.set_ylabel("Haqiqiy sinf", color=_INK_SECONDARY)
    suffix = " (qator bo'yicha ulush)" if normalize else ""
    ax.set_title(f"Chalkashlik matritsasi{suffix}", color=_INK, fontsize=12, pad=12)
    ax.tick_params(colors=_INK_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=_INK_SECONDARY, length=0)
    _save_figure(fig, path)


def _style_bar_axes(ax: Any) -> None:
    """Bar chart o'qlarini yengil ko'rinishga keltiradi: faqat gorizontal to'r chiziqlari."""
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=_GRID, linewidth=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_AXIS)
    ax.tick_params(colors=_INK_SECONDARY, length=0)


def plot_per_class_f1(results: dict[str, dict[str, Any]], path: Path) -> None:
    """Bir nechta modelni har bir sinf F1 qiymati bo'yicha guruhlangan bar chartda solishtiradi.

    `results` kaliti model nomi, qiymati `compute_metrics` natijasi.
    """
    if not results:
        raise ValueError("Solishtirish uchun kamida bitta model natijasi kerak")
    names = list(results)
    positions = np.arange(len(names))
    bar_width = 0.26
    fig, ax = _new_figure(max(6.0, 1.05 * len(names) + 2), 4.6)
    for offset, label in enumerate(LABELS):
        scores = [results[name]["per_class"][label]["f1"] for name in names]
        ax.bar(
            positions + (offset - 1) * bar_width,
            scores,
            width=bar_width * 0.9,
            color=_CLASS_COLORS[label],
            label=label,
        )
    rotate = len(names) > 5
    ax.set_xticks(
        positions, labels=names, rotation=30 if rotate else 0, ha="right" if rotate else "center"
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1", color=_INK_SECONDARY)
    ax.set_title("Sinflar bo'yicha F1: modellar solishtirmasi", color=_INK, fontsize=12, pad=30)
    _style_bar_axes(ax)
    ax.legend(
        frameon=False,
        ncol=len(LABELS),
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        labelcolor=_INK_SECONDARY,
    )
    _save_figure(fig, path)


def save_metrics(metrics: dict[str, Any], path: Path) -> None:
    """Metrikalarni JSON faylga yozadi."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def error_samples(
    df: pd.DataFrame, y_pred: Sequence[str], n: int, seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """Har bir (haqiqiy, bashorat) xato juftligi uchun ko'pi bilan n ta tasodifiy misol.

    Natijada df ustunlari va `true_label`, `pred_label` bo'ladi, juftliklar LABELS tartibida.
    """
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"DataFrame'da '{LABEL_COLUMN}' ustuni yo'q")
    _check_lengths(df[LABEL_COLUMN].tolist(), list(y_pred))
    frame = df.reset_index(drop=True).assign(
        **{TRUE_COLUMN: df[LABEL_COLUMN].to_numpy(), PRED_COLUMN: np.asarray(y_pred)}
    )
    errors = frame[frame[TRUE_COLUMN] != frame[PRED_COLUMN]]
    parts = []
    for true_label, pred_label in _error_pairs():
        group = errors[(errors[TRUE_COLUMN] == true_label) & (errors[PRED_COLUMN] == pred_label)]
        if not group.empty:
            parts.append(group.sample(min(n, len(group)), random_state=seed))
    if not parts:
        return errors.reset_index(drop=True)
    return pd.concat(parts, ignore_index=True)


def _error_pairs() -> list[tuple[str, str]]:
    """LABELS tartibidagi barcha (haqiqiy, bashorat) xato juftliklari."""
    return [(true, pred) for true in LABELS for pred in LABELS if true != pred]


# ---------------------------------------------------------------- ikki modelni solishtirish

# b + c shundan kam bo'lsa, chi-kvadrat o'rniga aniq binomial test ishlatiladi
MCNEMAR_EXACT_THRESHOLD: int = 25


def mcnemar_test(
    y_true: Sequence[str], pred_a: Sequence[str], pred_b: Sequence[str]
) -> dict[str, Any]:
    """Ikki model bir xil test to'plamidagi xatolari bo'yicha statistik farq qiladimi (McNemar).

    b: A to'g'ri, B xato; c: A xato, B to'g'ri. b + c < 25 bo'lsa aniq binomial test,
    aks holda uzluksizlik tuzatmali chi-kvadrat (df=1): p = erfc(sqrt(chi2 / 2)).
    """
    _check_lengths(y_true, pred_a)
    _check_lengths(y_true, pred_b)
    truth = np.asarray(y_true)
    correct_a, correct_b = np.asarray(pred_a) == truth, np.asarray(pred_b) == truth
    b = int((correct_a & ~correct_b).sum())
    c = int((~correct_a & correct_b).sum())
    if b + c < MCNEMAR_EXACT_THRESHOLD:
        method, statistic, p_value = "exact_binomial", float(min(b, c)), _binomial_p(b, c)
    else:
        statistic = (abs(b - c) - 1) ** 2 / (b + c)
        method, p_value = "chi2_continuity", math.erfc(math.sqrt(statistic / 2))
    return {
        "a_correct_b_wrong": b,
        "a_wrong_b_correct": c,
        "both_correct": int((correct_a & correct_b).sum()),
        "both_wrong": int((~correct_a & ~correct_b).sum()),
        "method": method,
        "statistic": float(statistic),
        "p_value": float(p_value),
    }


def _binomial_p(b: int, c: int) -> float:
    """Ikki tomonlama aniq binomial p-qiymati (p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)
