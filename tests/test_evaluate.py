"""evaluate moduli uchun testlar: qo'lda hisoblangan kichik misollar."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from uz_sentiment.evaluate import (
    align_proba,
    compute_metrics,
    error_samples,
    mcnemar_test,
    plot_confusion_matrix,
    plot_per_class_f1,
    save_metrics,
)

# 6 ta misol: negative 2/2 to'g'ri, neutral 0/2, positive 2/2
Y_TRUE = ["negative", "negative", "neutral", "neutral", "positive", "positive"]
Y_PRED = ["negative", "negative", "negative", "positive", "positive", "positive"]


def test_compute_metrics_values() -> None:
    metrics = compute_metrics(Y_TRUE, Y_PRED)
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    per_class = metrics["per_class"]
    # negative: precision 2/3, recall 1, f1 0.8
    assert per_class["negative"]["precision"] == pytest.approx(2 / 3)
    assert per_class["negative"]["recall"] == pytest.approx(1.0)
    assert per_class["negative"]["f1"] == pytest.approx(0.8)
    assert per_class["neutral"]["f1"] == pytest.approx(0.0)
    assert per_class["positive"]["f1"] == pytest.approx(0.8)
    assert metrics["macro_f1"] == pytest.approx((0.8 + 0.0 + 0.8) / 3)
    assert metrics["weighted_f1"] == pytest.approx((0.8 * 2 + 0.0 * 2 + 0.8 * 2) / 6)
    assert [per_class[label]["support"] for label in per_class] == [2, 2, 2]
    assert "log_loss" not in metrics


def test_compute_metrics_with_proba_adds_log_loss() -> None:
    proba = np.full((len(Y_TRUE), 3), 1 / 3)
    metrics = compute_metrics(Y_TRUE, Y_PRED, proba)
    assert metrics["log_loss"] == pytest.approx(np.log(3))


def test_compute_metrics_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="uzunliklari teng emas"):
        compute_metrics(Y_TRUE, Y_PRED[:-1])


def test_plots_are_created(tmp_path: Path) -> None:
    matrix_path = tmp_path / "cm.png"
    f1_path = tmp_path / "f1.png"
    plot_confusion_matrix(Y_TRUE, Y_PRED, matrix_path)
    plot_confusion_matrix(Y_TRUE, Y_PRED, tmp_path / "cm_counts.png", normalize=False)
    metrics = compute_metrics(Y_TRUE, Y_PRED)
    plot_per_class_f1({"A": metrics, "B": metrics}, f1_path)
    for path in (matrix_path, f1_path, tmp_path / "cm_counts.png"):
        assert path.exists()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_save_metrics_writes_json(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "metrics.json"
    save_metrics(compute_metrics(Y_TRUE, Y_PRED), path)
    assert '"macro_f1"' in path.read_text(encoding="utf-8")


def test_error_samples_groups_by_pair() -> None:
    df = pd.DataFrame({"text": [f"matn {i}" for i in range(6)], "label": Y_TRUE})
    samples = error_samples(df, Y_PRED, n=5, seed=42)
    pairs = list(zip(samples["true_label"], samples["pred_label"], strict=True))
    assert pairs == [("neutral", "negative"), ("neutral", "positive")]
    assert samples["text"].tolist() == ["matn 2", "matn 3"]


def test_error_samples_limits_per_pair() -> None:
    df = pd.DataFrame({"text": [f"m{i}" for i in range(10)], "label": ["neutral"] * 10})
    samples = error_samples(df, ["negative"] * 10, n=3, seed=42)
    assert len(samples) == 3


def test_align_proba_reorders_columns() -> None:
    proba = np.array([[0.7, 0.2, 0.1]])
    aligned = align_proba(proba, ["positive", "negative", "neutral"])
    assert aligned.tolist() == [[0.2, 0.1, 0.7]]
    with pytest.raises(ValueError, match="yo'q"):
        align_proba(proba, ["positive", "negative", "other"])


def _mcnemar_case(b: int, c: int, both_right: int, both_wrong: int) -> tuple[list, list, list]:
    """Berilgan b/c/ikkalasi to'g'ri/ikkalasi xato sonlari bilan soxta bashoratlar."""
    truth = ["positive"] * (b + c + both_right + both_wrong)
    pred_a = ["positive"] * b + ["negative"] * c + ["positive"] * both_right
    pred_b = ["negative"] * b + ["positive"] * c + ["positive"] * both_right
    pred_a += ["neutral"] * both_wrong
    pred_b += ["negative"] * both_wrong
    return truth, pred_a, pred_b


def test_mcnemar_chi2_hand_computed() -> None:
    # b=30, c=10: chi2 = (|30-10|-1)^2 / 40 = 9.025, p = 0.002663 (chi2 df=1 jadvali)
    result = mcnemar_test(*_mcnemar_case(30, 10, 5, 5))
    assert result["a_correct_b_wrong"] == 30 and result["a_wrong_b_correct"] == 10
    assert result["both_correct"] == 5 and result["both_wrong"] == 5
    assert result["method"] == "chi2_continuity"
    assert result["statistic"] == pytest.approx(9.025)
    assert result["p_value"] == pytest.approx(0.002663, abs=1e-6)


def test_mcnemar_exact_hand_computed() -> None:
    # b=10, c=2, n=12: p = 2 * (C(12,0) + C(12,1) + C(12,2)) / 2^12 = 158 / 4096
    result = mcnemar_test(*_mcnemar_case(10, 2, 3, 0))
    assert result["method"] == "exact_binomial"
    assert result["p_value"] == pytest.approx(158 / 4096)


def test_mcnemar_identical_models() -> None:
    truth, pred_a, _ = _mcnemar_case(5, 5, 10, 2)
    result = mcnemar_test(truth, pred_a, pred_a)
    assert result["a_correct_b_wrong"] == result["a_wrong_b_correct"] == 0
    assert result["p_value"] == 1.0
