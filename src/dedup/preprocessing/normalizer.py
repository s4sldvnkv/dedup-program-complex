"""Text normalization pipeline for TF-IDF input."""

from __future__ import annotations

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


def _ensure_nltk_data() -> None:
    for resource in ("stopwords", "punkt"):
        try:
            nltk.data.find(f"corpora/{resource}" if resource == "stopwords" else f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


_ensure_nltk_data()

_STEMMER = PorterStemmer()
_HTML_TAG = re.compile(r"<[^>]+>")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)

try:
    _STOP_EN = set(stopwords.words("english"))
    _STOP_RU = set(stopwords.words("russian"))
    _STOPWORDS = _STOP_EN | _STOP_RU
except Exception:
    _STOPWORDS = set()


def normalize(text: str, *, stem: bool = True) -> str:
    """Return a normalized, stemmed, stopword-free version of *text*."""
    text = _HTML_TAG.sub(" ", text)
    text = text.lower()
    text = text.translate(_PUNCT_TABLE)
    tokens = text.split()
    tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 1]
    if stem:
        tokens = [_STEMMER.stem(t) for t in tokens]
    return " ".join(tokens)
