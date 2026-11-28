"""preprocess moduli uchun tarmoqsiz testlar."""

import pandas as pd
import pytest

from uz_sentiment.preprocess import (
    clean,
    deduplicate,
    detect_script,
    drop_non_text,
    normalize_text,
    split,
)


@pytest.mark.parametrize("apostrophe", ["ʻ", "ʼ", "‘", "’", "`", "´", "′", "'"])
def test_normalize_text_unifies_apostrophes(apostrophe: str) -> None:
    assert normalize_text(f"zo{apostrophe}r g{apostrophe}isht") == "zo'r g'isht"


def test_normalize_text_keeps_uzbek_letters() -> None:
    assert normalize_text("O‘zbekiston") == "o'zbekiston"


def test_normalize_text_applies_nfc() -> None:
    decomposed = "café"
    assert normalize_text(decomposed) == "café"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("zooooor", "zoor"),
        ("ZOOOR!!!", "zoor!!!"),
        ("yaxshii", "yaxshii"),
        ("1000 so'm", "1000 so'm"),
    ],
)
def test_normalize_text_shortens_repeated_letters(text: str, expected: str) -> None:
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    "url", ["https://uzum.uz/product/123", "http://example.com", "www.uzum.uz/abc"]
)
def test_normalize_text_replaces_urls(url: str) -> None:
    assert normalize_text(f"Bu yerda {url} ko'ring") == "bu yerda <url> ko'ring"


def test_normalize_text_collapses_whitespace() -> None:
    assert normalize_text("  juda   yaxshi\t\nmahsulot  ") == "juda yaxshi mahsulot"


def test_normalize_text_keeps_emoji_and_punctuation() -> None:
    assert normalize_text("Zo'r 👍👍, rahmat!") == "zo'r 👍👍, rahmat!"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("zo'r mahsulot", "latin"),
        ("ajoyib, rahmat!", "latin"),
        ("зўр маҳсулот", "cyrillic"),
        ("отлично", "cyrillic"),
        ("zo'r качество", "mixed"),
        ("👍👍👍", "other"),
        ("12345 !!!", "other"),
        ("", "other"),
        ("<url>", "other"),
    ],
)
def test_detect_script(text: str, expected: str) -> None:
    assert detect_script(text) == expected


def _frame(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["text", "label"])


def _row(result: pd.DataFrame, text: str) -> pd.Series:
    return result.set_index("text").loc[text]


def test_deduplicate_majority_vote() -> None:
    raw = _frame([("zo'r", "positive"), ("zo'r", "positive"), ("zo'r", "neutral")])
    result, stats = deduplicate(raw)
    assert list(result.columns) == ["text", "label", "n_occurrences", "script"]
    assert _row(result, "zo'r")["label"] == "positive"
    assert stats["conflicting_texts"] == 1
    assert stats["tie_removed_texts"] == 0


def test_deduplicate_drops_ties() -> None:
    raw = _frame([("normal", "positive"), ("normal", "negative"), ("yomon", "negative")])
    result, stats = deduplicate(raw)
    assert result["text"].tolist() == ["yomon"]
    assert stats["tie_removed_texts"] == 1
    assert stats["conflicting_texts"] == 1


def test_deduplicate_counts_occurrences() -> None:
    raw = _frame(
        [("super", "positive")] * 3 + [("yomon", "negative")] + [("o'rtacha", "neutral")] * 2
    )
    result, stats = deduplicate(raw)
    counts = result.set_index("text")["n_occurrences"].to_dict()
    assert counts == {"super": 3, "yomon": 1, "o'rtacha": 2}
    assert stats["input_rows"] == 6
    assert stats["duplicate_rows"] == 3
    assert stats["output_rows"] == 3


def test_deduplicate_merges_texts_equal_after_normalization() -> None:
    raw = _frame([("Zo‘r", "positive"), ("zo'r", "positive"), ("  ZO`R ", "positive")])
    result, _ = deduplicate(raw)
    assert result["text"].tolist() == ["zo'r"]
    assert int(_row(result, "zo'r")["n_occurrences"]) == 3


def test_deduplicate_drops_texts_empty_after_normalization() -> None:
    raw = _frame([("   ", "positive"), ("yaxshi", "positive")])
    result, stats = deduplicate(raw)
    assert result["text"].tolist() == ["yaxshi"]
    assert stats["empty_after_normalization"] == 1


def test_deduplicate_adds_script() -> None:
    raw = _frame([("yaxshi", "positive"), ("отлично", "positive")])
    result, _ = deduplicate(raw)
    assert result.set_index("text")["script"].to_dict() == {
        "yaxshi": "latin",
        "отлично": "cyrillic",
    }


def _balanced_frame() -> pd.DataFrame:
    counts = {"positive": 700, "negative": 200, "neutral": 100}
    rows = [(f"{label} matn {i}", label) for label, n in counts.items() for i in range(n)]
    return _frame(rows)


def test_split_ratios() -> None:
    splits = split(_balanced_frame())
    sizes = {name: len(part) for name, part in splits.items()}
    assert sizes == {"train": 800, "val": 100, "test": 100}


def test_split_preserves_class_shares() -> None:
    df = _balanced_frame()
    expected = df["label"].value_counts(normalize=True)
    for part in split(df).values():
        shares = part["label"].value_counts(normalize=True)
        for label, share in expected.items():
            assert abs(shares[label] - share) < 0.02


def test_split_has_no_shared_texts() -> None:
    splits = split(_balanced_frame())
    seen: set[str] = set()
    for part in splits.values():
        texts = set(part["text"])
        assert not seen & texts
        seen |= texts
    assert len(seen) == 1000


def test_split_is_deterministic_for_same_seed() -> None:
    df = _balanced_frame()
    first, second = split(df, seed=7), split(df, seed=7)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])
    assert not first["train"].equals(split(df, seed=8)["train"])


@pytest.mark.parametrize("variant", ["ò", "ó", "ô", "ŏ", "ō", "õ"])
def test_normalize_text_unifies_o_variants(variant: str) -> None:
    assert normalize_text(f"z{variant}r") == "zo'r"


@pytest.mark.parametrize("variant", ["ğ", "ǵ", "ĝ"])
def test_normalize_text_unifies_g_variants(variant: str) -> None:
    assert normalize_text(f"{variant}isht") == "g'isht"


def test_normalize_text_handles_uppercase_and_decomposed_variants() -> None:
    assert normalize_text("ZÒR") == "zo'r"
    assert normalize_text("zòr") == "zo'r"


def test_normalize_text_does_not_unify_word_variants() -> None:
    assert normalize_text("zor zur") == "zor zur"


def test_drop_non_text_removes_other_script() -> None:
    df = pd.DataFrame(
        {
            "text": ["zo'r", ".", "5", "отлично"],
            "script": ["latin", "other", "other", "cyrillic"],
        }
    )
    result, removed = drop_non_text(df)
    assert removed == 2
    assert result["text"].tolist() == ["zo'r", "отлично"]


def test_clean_reports_non_text_removed() -> None:
    raw = _frame(
        [(".", "negative"), (".", "negative"), ("5", "positive"), ("yaxshi", "positive")]
    )
    deduplicated, cleaned, stats = clean(raw)
    assert len(deduplicated) == 3
    assert cleaned["text"].tolist() == ["yaxshi"]
    assert stats["non_text_removed"] == 2
    assert stats["final_rows"] == 1
