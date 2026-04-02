"""Tests for synthesizer helpers — no LLM calls."""

from __future__ import annotations

import json

import pytest

from news_pipeline.synthesizer import _build_articles_prompt, _parse_json_response


# ---------------------------------------------------------------------------
# _parse_json_response
# ---------------------------------------------------------------------------


class TestParseJsonResponse:
    def test_plain_json(self):
        raw = '{"key": "value", "num": 42}'
        assert _parse_json_response(raw) == {"key": "value", "num": 42}

    def test_json_with_markdown_fences(self):
        raw = '```json\n{"key": "value"}\n```'
        assert _parse_json_response(raw) == {"key": "value"}

    def test_json_with_bare_fences(self):
        raw = '```\n{"key": "value"}\n```'
        assert _parse_json_response(raw) == {"key": "value"}

    def test_json_with_surrounding_whitespace(self):
        raw = '  \n  {"key": "value"}  \n  '
        assert _parse_json_response(raw) == {"key": "value"}

    def test_malformed_json_raises(self):
        with pytest.raises(json.JSONDecodeError):
            _parse_json_response("not json at all")

    def test_json_with_control_characters(self):
        """LLMs sometimes emit unescaped control chars inside strings."""
        raw = '{"summary": "line one\nline two\ttabbed"}'
        result = _parse_json_response(raw)
        assert "line one" in result["summary"]

    def test_json_with_null_bytes(self):
        raw = '{"key": "val\x00ue"}'
        result = _parse_json_response(raw)
        assert result["key"] in ("val\x00ue", "value")  # stripped or kept

    def test_nested_json(self):
        raw = '```json\n{"themes": [{"name": "A"}, {"name": "B"}]}\n```'
        result = _parse_json_response(raw)
        assert len(result["themes"]) == 2


# ---------------------------------------------------------------------------
# _build_articles_prompt
# ---------------------------------------------------------------------------


def _make_article_row(
    id: int = 1,
    translated_title: str = "Test Article",
    source_url: str = "https://example.com/news",
    original_language: str = "en",
    bias_label: str = "Center",
    core_facts: list[str] | None = None,
    bias_justification: str = "Neutral reporting with balanced sources.",
):
    """Create a dict that quacks like a sqlite3.Row for testing."""
    return {
        "id": id,
        "translated_title": translated_title,
        "source_url": source_url,
        "original_language": original_language,
        "bias_label": bias_label,
        "core_facts": json.dumps(core_facts or ["Fact one", "Fact two"]),
        "bias_justification": bias_justification,
    }


class TestBuildArticlesPrompt:
    def test_single_article(self):
        articles = [_make_article_row()]
        prompt = _build_articles_prompt(articles)
        assert "Article [1]:" in prompt
        assert "Test Article" in prompt
        assert "https://example.com/news" in prompt
        assert "- Fact one" in prompt
        assert "- Fact two" in prompt
        assert "Bias: Center" in prompt

    def test_multiple_articles(self):
        articles = [
            _make_article_row(id=1, translated_title="First"),
            _make_article_row(id=2, translated_title="Second"),
        ]
        prompt = _build_articles_prompt(articles)
        assert "Article [1]:" in prompt
        assert "Article [2]:" in prompt
        assert "First" in prompt
        assert "Second" in prompt

    def test_empty_list(self):
        prompt = _build_articles_prompt([])
        assert prompt == ""
