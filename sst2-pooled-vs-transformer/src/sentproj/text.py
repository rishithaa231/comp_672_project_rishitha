"""Text normalization, tokenization, negation flag, and word-order shuffling.

The SST release is lowercased and PTB-style tokenized ("does n't", "it 's", "a , b ."). The
normalizer below maps raw user text to that same style so that training text and inference text
look alike. It is idempotent: normalize(normalize(x)) == normalize(x).
"""
from __future__ import annotations

import random
import re
import unicodedata

_RUNS = re.compile(r"(\.{2,}|-{2,})")                 # "..." and "--" stay single tokens
_PUNCT = re.compile(r"([,!?;:()\[\]\"])")
_PERIOD = re.compile(r"(?<![\d.])\.(?![\d.])")        # split sentence periods, keep "3.5" and "..."
_NT = re.compile(r"(\w)n't\b")                        # didn't -> did n't ; can't -> ca n't (PTB style)
_CLITIC = re.compile(r"(\w)('s|'re|'ve|'ll|'d|'m)\b")  # it's -> it 's

NEGATION_WORDS = frozenset(
    {"no", "not", "never", "none", "nothing", "nobody", "nowhere", "neither", "nor",
     "cannot", "hardly", "barely", "scarcely"}
)


def normalize(text: str) -> str:
    """Unicode-normalize, lowercase, and split punctuation / clitics PTB-style."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.lower()
    t = _RUNS.sub(r" \1 ", t)
    t = _NT.sub(r"\1 n't", t)
    t = _CLITIC.sub(r"\1 \2", t)
    t = _PUNCT.sub(r" \1 ", t)
    t = _PERIOD.sub(" . ", t)
    return " ".join(t.split())


def tokenize(text: str) -> list[str]:
    return normalize(text).split()


def has_negation(text: str) -> bool:
    """Rule used for the negation subset (fixed in docs/preregistration.md)."""
    return any(tok in NEGATION_WORDS or tok.endswith("n't") for tok in tokenize(text))


def shuffle_text(text: str, variant: int, example_id: str) -> str:
    """Deterministically permute the tokens of a sentence (diagnostic for word-order use).

    The same (variant, example_id) always yields the same permutation, independent of
    PYTHONHASHSEED, so the shuffled test sets are reproducible.
    """
    toks = tokenize(text)
    rng = random.Random(f"{variant}|{example_id}")
    rng.shuffle(toks)
    return " ".join(toks)
