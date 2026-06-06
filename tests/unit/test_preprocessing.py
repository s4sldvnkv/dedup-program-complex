"""Unit tests for text normalizer."""

from dedup.preprocessing import normalize


def test_lowercase():
    assert normalize("SQL INJECTION", stem=False) == "sql injection"


def test_html_stripped():
    result = normalize("<b>XSS</b> vulnerability", stem=False)
    assert "<b>" not in result
    assert "xss" in result


def test_punctuation_removed():
    result = normalize("path/traversal: ../etc", stem=False)
    assert "/" not in result
    assert ":" not in result


def test_short_tokens_removed():
    result = normalize("a b c foo bar", stem=False)
    assert "foo" in result
    assert "bar" in result
    # single-char tokens removed
    assert " a " not in f" {result} "


def test_empty_string():
    assert normalize("") == ""


def test_stemming():
    stemmed = normalize("running vulnerabilities exploited")
    unstemmed = normalize("running vulnerabilities exploited", stem=False)
    assert stemmed != unstemmed  # stemming changes the output


def test_idempotent_on_already_normalized():
    text = "sql injection login"
    first = normalize(text, stem=False)
    second = normalize(first, stem=False)
    assert first == second
