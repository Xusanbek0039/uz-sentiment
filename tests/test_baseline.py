"""baseline moduli uchun tez testlar: kichik sintetik dataset, tarmoqsiz."""

import pandas as pd
import pytest

from uz_sentiment.baseline import (
    EXPERIMENTS,
    build_classifier,
    build_features,
    build_pipeline,
    experiments_table,
    grid_points,
    is_redundant_cap,
    run_dummy,
    run_experiment,
)

_PHRASES: dict[str, list[str]] = {
    "positive": ["zo'r ekan", "juda yaxshi", "ajoyib mahsulot", "rahmat sotuvchiga", "super"],
    "negative": ["yomon sifat", "buzilgan keldi", "pulga achinaman", "umuman yoqmadi", "sifatsiz"],
    "neutral": ["o'rtacha", "normalni", "bo'ladi", "narxiga yarasha", "yomon emas"],
}


def _synthetic(n_per_class: int = 20, offset: int = 0) -> pd.DataFrame:
    """Har bir sinf uchun n ta takrorlanmas sintetik matn."""
    rows = [
        (f"{phrases[i % len(phrases)]} {i + offset}", label, 1 + i % 3)
        for label, phrases in _PHRASES.items()
        for i in range(n_per_class)
    ]
    return pd.DataFrame(rows, columns=["text", "label", "n_occurrences"])


@pytest.mark.parametrize("features", ["word", "char", "word+char"])
@pytest.mark.parametrize("classifier", ["logreg", "linearsvc"])
def test_pipeline_fits_and_predicts(features: str, classifier: str) -> None:
    train = _synthetic()
    model = build_pipeline(
        build_features(features, min_df=1, max_features=None),
        build_classifier(classifier, c=1.0, class_weight="balanced"),
    )
    model.fit(train["text"], train["label"])
    predictions = model.predict(["zo'r ekan 999", "yomon sifat 999"])
    assert len(predictions) == 2
    assert set(predictions) <= {"negative", "neutral", "positive"}


def test_word_features_keep_apostrophe_tokens() -> None:
    word = build_features("word", min_df=1, max_features=None)
    word.fit(["zo'r ekan g'isht"])
    assert {"zo'r", "g'isht", "zo'r ekan"} <= set(word.get_feature_names_out())


def test_unknown_options_raise() -> None:
    with pytest.raises(ValueError, match="Noma'lum belgilar"):
        build_features("bpe", min_df=1, max_features=None)
    with pytest.raises(ValueError, match="Noma'lum klassifikator"):
        build_classifier("xgboost", c=1.0, class_weight=None)


def test_grid_points_shapes() -> None:
    assert len(grid_points(EXPERIMENTS["E1"], None)) == 6
    assert len(grid_points(EXPERIMENTS["E4"], None)) == 12
    best = {"min_df": 2, "max_features": 200_000, "C": 1.0}
    assert grid_points(EXPERIMENTS["E5"], best) == [best]
    assert len(grid_points(EXPERIMENTS["E6"], best)) == 3
    extension = grid_points(EXPERIMENTS["E4c"], best)
    assert [point["C"] for point in extension] == [0.1, 0.03]
    assert all(point["min_df"] == 2 for point in extension)


def test_grid_points_requires_source_params() -> None:
    with pytest.raises(ValueError, match="E4"):
        grid_points(EXPERIMENTS["E5"], None)


def test_redundant_cap_detection() -> None:
    small_vocab = {2: 150_000}
    assert is_redundant_cap({"min_df": 2, "max_features": 500_000}, small_vocab)
    assert not is_redundant_cap({"min_df": 2, "max_features": 200_000}, small_vocab)
    assert not is_redundant_cap({"min_df": 2, "max_features": 500_000}, {2: 300_000})


def test_run_experiment_result_shape() -> None:
    train, val = _synthetic(20), _synthetic(4, offset=1000)
    result = run_experiment(
        EXPERIMENTS["E5"],
        train,
        val,
        {"min_df": 1, "max_features": None, "C": 1.0},
        log=lambda _: None,
    )
    assert len(result.rows) == 1
    row = result.rows[0]
    assert 0.0 <= row["val_macro_f1"] <= 1.0
    assert {"val_f1_negative", "val_f1_neutral", "val_f1_positive", "size_mb"} <= set(row)
    assert result.best_model.predict(["zo'r ekan"])[0] in {"negative", "neutral", "positive"}


def test_dummy_and_table() -> None:
    train, val = _synthetic(20), _synthetic(4, offset=1000)
    majority = run_dummy("D1", train, val)
    rows = [*majority.rows, *run_dummy("D2", train, val).rows]
    table = experiments_table(rows)
    assert table["best_in_experiment"].sum() == 2
    assert list(table["id"]) == ["D1", "D2"]
