"""Sinf og'irliklari uchun testlar (numpy qismi torch'siz ishlaydi)."""

import numpy as np
import pytest

from uz_sentiment.transformer.weights import class_counts, class_weights_array

# 100 ta: negative 20, neutral 5, positive 75
IMBALANCED = ["negative"] * 20 + ["neutral"] * 5 + ["positive"] * 75
UNIFORM = ["negative", "neutral", "positive"] * 10


def test_class_counts_follow_labels_order() -> None:
    assert class_counts(IMBALANCED).tolist() == [20, 5, 75]
    assert class_counts([0, 0, 1, 2, 2, 2]).tolist() == [2, 1, 3]


def test_none_scheme_is_all_ones() -> None:
    assert class_weights_array(IMBALANCED, "none").tolist() == [1.0, 1.0, 1.0]


def test_balanced_scheme_values() -> None:
    weights = class_weights_array(IMBALANCED, "balanced")
    # n / (k * count) = 100 / (3 * count)
    assert weights == pytest.approx([100 / 60, 100 / 15, 100 / 225])


def test_sqrt_scheme_is_normalized_root_of_balanced() -> None:
    weights = class_weights_array(IMBALANCED, "sqrt")
    root = np.sqrt([100 / 60, 100 / 15, 100 / 225])
    assert weights == pytest.approx(root / root.mean())
    assert weights.mean() == pytest.approx(1.0)
    assert weights[1] > weights[0] > weights[2]


def test_sqrt_is_softer_than_balanced() -> None:
    balanced = class_weights_array(IMBALANCED, "balanced")
    sqrt = class_weights_array(IMBALANCED, "sqrt")
    assert sqrt.max() / sqrt.min() == pytest.approx(np.sqrt(balanced.max() / balanced.min()))


@pytest.mark.parametrize("scheme", ["none", "balanced", "sqrt"])
def test_uniform_distribution_gives_equal_weights(scheme: str) -> None:
    assert class_weights_array(UNIFORM, scheme) == pytest.approx([1.0, 1.0, 1.0])


def test_errors_are_clear() -> None:
    with pytest.raises(ValueError, match="Noma'lum og'irlik"):
        class_weights_array(UNIFORM, "focal")
    with pytest.raises(ValueError, match="neutral"):
        class_weights_array(["negative", "positive"], "balanced")
    with pytest.raises(ValueError, match="kamida bitta"):
        class_weights_array([], "balanced")


def test_compute_class_weights_returns_tensor() -> None:
    torch = pytest.importorskip("torch")
    from uz_sentiment.transformer.weights import compute_class_weights

    tensor = compute_class_weights(IMBALANCED, "sqrt")
    assert tensor.dtype == torch.float32
    assert tensor.tolist() == pytest.approx(class_weights_array(IMBALANCED, "sqrt").tolist())
