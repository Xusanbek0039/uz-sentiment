"""Sinf og'irliklari: avval numpy'da hisoblanadi (torch'siz test qilinadi), keyin tensorga."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from uz_sentiment.config import LABELS
from uz_sentiment.transformer.config import WEIGHTING_SCHEMES


def class_counts(labels: Sequence[str] | Sequence[int]) -> np.ndarray:
    """LABELS tartibidagi sinflar soni. Labellar matn yoki LABELS indekslari bo'lishi mumkin."""
    values = np.asarray(labels)
    if values.size == 0:
        raise ValueError("Sinf og'irliklari uchun kamida bitta label kerak")
    if values.dtype.kind in "iu":
        counts = np.bincount(values, minlength=len(LABELS))[: len(LABELS)]
    else:
        counts = np.array([(values == label).sum() for label in LABELS])
    if (counts == 0).any():
        missing = [label for label, count in zip(LABELS, counts, strict=True) if count == 0]
        raise ValueError(f"Bu sinflarda birorta ham misol yo'q: {missing}")
    return counts.astype("float64")


def class_weights_array(labels: Sequence[str] | Sequence[int], scheme: str) -> np.ndarray:
    """Og'irliklar (LABELS tartibida).

    - "none": hammasi 1
    - "balanced": n / (k * count)
    - "sqrt": balanced'ning kvadrat ildizi, o'rtachasi 1 ga normallashtirilgan
    """
    if scheme not in WEIGHTING_SCHEMES:
        raise ValueError(f"Noma'lum og'irlik sxemasi: {scheme!r}. Mumkin: {WEIGHTING_SCHEMES}")
    counts = class_counts(labels)
    if scheme == "none":
        return np.ones(len(LABELS))
    balanced = counts.sum() / (len(LABELS) * counts)
    if scheme == "balanced":
        return balanced
    root = np.sqrt(balanced)
    return root / root.mean()


def compute_class_weights(labels: Sequence[str] | Sequence[int], scheme: str) -> Any:
    """Og'irliklarni float32 torch.Tensor ko'rinishida qaytaradi."""
    import torch

    return torch.tensor(class_weights_array(labels, scheme), dtype=torch.float32)
