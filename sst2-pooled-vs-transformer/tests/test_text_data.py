import pandas as pd
import pytest

from sentproj.data import exact_overlap, load_split, split_sha256, subsample
from sentproj.text import has_negation, normalize, shuffle_text, tokenize

SAMPLES = [
    "It's a charming and often affecting journey.",
    "I didn't hate it... not at all!",
    "a stirring , funny and finally transporting re-imagining of beauty and the beast",
    "He can't, won't, and shouldn't go -- really (3.5 stars).",
    "",
    "   ",
    "😀😀",
]


@pytest.mark.parametrize("s", SAMPLES)
def test_normalize_is_idempotent(s):
    assert normalize(normalize(s)) == normalize(s)


def test_ptb_style_splitting():
    assert normalize("It's fine.") == "it 's fine ."
    assert normalize("I didn't like it") == "i did n't like it"
    assert normalize("can't") == "ca n't"
    assert "..." in tokenize("wait... what")
    assert "3.5" in tokenize("rated 3.5 stars")


def test_negation_flag():
    assert has_negation("it does n't work")
    assert has_negation("It isn't good")
    assert has_negation("never again")
    assert not has_negation("a charming film")
    assert not has_negation("")


def test_shuffle_is_deterministic_and_a_permutation():
    s = "this film is not good at all , really ."
    a = shuffle_text(s, 0, "test-00001")
    assert a == shuffle_text(s, 0, "test-00001")
    assert sorted(a.split()) == sorted(tokenize(s))
    assert any(shuffle_text(s, v, "test-00001") != a for v in range(1, 6))


def _write(tmp_path, name, rows):
    pd.DataFrame(rows, columns=["id", "text", "label"]).to_csv(tmp_path / f"{name}.csv", index=False)


def test_test_split_is_guarded(tmp_path):
    _write(tmp_path, "train", [("train-00000", "good", 1)])
    _write(tmp_path, "test", [("test-00000", "bad", 0)])
    assert len(load_split("train", tmp_path)) == 1
    with pytest.raises(PermissionError):
        load_split("test", tmp_path)
    assert len(load_split("test", tmp_path, allow_test=True)) == 1


def test_load_split_keeps_literal_nan_text(tmp_path):
    _write(tmp_path, "train", [("train-00000", "nan", 1), ("train-00001", "None", 0)])
    df = load_split("train", tmp_path)
    assert list(df["text"]) == ["nan", "None"]


def test_overlap_hash_and_subsample():
    a = pd.DataFrame({"id": ["a0", "a1"], "text": ["Good film.", "bad"], "label": [1, 0]})
    b = pd.DataFrame({"id": ["b0"], "text": ["good film ."], "label": [1]})
    assert exact_overlap({"a": a, "b": b}) == {"a&b": 1}
    assert split_sha256(a) == split_sha256(a.copy()) != split_sha256(b)
    big = pd.DataFrame({"id": [str(i) for i in range(50)], "text": ["x"] * 50, "label": [0, 1] * 25})
    s1, s2 = subsample(big, 10, 0), subsample(big, 10, 0)
    assert list(s1["id"]) == list(s2["id"]) and len(s1) == 10
