"""compare modulidagi sof funksiyalar uchun testlar (model yuklanmaydi)."""

from pathlib import Path

import numpy as np
import pandas as pd

from uz_sentiment.compare import (
    HARD_PAIRS,
    best_transformer_run,
    flipped_pairs,
    followup_by_category,
    hard_accuracy,
    labels_from_proba,
)


def test_labels_from_proba_uses_labels_order() -> None:
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8], [0.2, 0.5, 0.3]])
    assert labels_from_proba(proba) == ["negative", "positive", "neutral"]


def test_best_transformer_run_by_val_macro_f1(tmp_path: Path) -> None:
    path = tmp_path / "experiments.csv"
    pd.DataFrame({"id": ["T1", "T2"], "run_id": ["a", "b"], "val_macro_f1": [0.60, 0.70]}).to_csv(
        path, index=False
    )
    assert best_transformer_run(path)["run_id"] == "b"


def test_negation_scores() -> None:
    frame = pd.DataFrame(
        {
            "kind": ["oddiy"] * 4 + ["murakkab"] * 2,
            "pair": [1, 1, 2, 2, 1, 1],
            "expected": [None] * 4 + ["neutral", "positive"],
            "M": ["positive", "negative", "positive", "positive", "neutral", "negative"],
        }
    )
    assert flipped_pairs(frame, "M") == 1
    assert hard_accuracy(frame, "M") == 1


def test_followup_by_category() -> None:
    followup = pd.DataFrame(
        {"category": ["mixed", "mixed", "label_noise"], "fixed": [True, False, False]}
    )
    table = followup_by_category(followup)
    assert table.loc["mixed", "total"] == 2
    assert table.loc["mixed", "fixed"] == 1
    assert table.loc["label_noise", "share"] == 0.0


def test_hard_pairs_have_valid_expected_labels() -> None:
    assert len(HARD_PAIRS) == 10
    for pair in HARD_PAIRS:
        for _, expected in pair:
            assert expected in {"negative", "neutral", "positive"}
