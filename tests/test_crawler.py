"""Tests for the crawler module (read_sources only — no network calls)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from news_pipeline.config import Settings
from news_pipeline.crawler import read_sources, _extract_article_links


def _settings_with_sources(sources_file: Path) -> Settings:
    """Return a Settings instance pointing at a custom sources file."""
    return Settings(sources_file=sources_file)


def test_read_sources_parses_urls(tmp_path: Path):
    sf = tmp_path / "sources.txt"
    sf.write_text(
        "# News sources\n"
        "https://example.com/feed1\n"
        "\n"
        "https://example.com/feed2\n"
        "# another comment\n"
        "https://example.com/feed3\n",
        encoding="utf-8",
    )

    urls = read_sources(_settings_with_sources(sf))
    assert urls == [
        "https://example.com/feed1",
        "https://example.com/feed2",
        "https://example.com/feed3",
    ]


def test_read_sources_skips_comments_and_blanks(tmp_path: Path):
    sf = tmp_path / "sources.txt"
    sf.write_text(
        "# comment\n"
        "\n"
        "   \n"
        "# another comment\n",
        encoding="utf-8",
    )

    urls = read_sources(_settings_with_sources(sf))
    assert urls == []


def test_extract_article_links_filters_correctly():
    """Test that link extraction picks real articles and skips junk."""
    result = MagicMock()
    result.links = {
        "internal": [
            {"href": "/news/2026/climate-deal-signed"},       # good: depth >= 2
            {"href": "/world/middle-east/crisis-update"},      # good
            {"href": "/login"},                                 # bad: skip pattern
            {"href": "/about"},                                 # bad: skip pattern
            {"href": "/news"},                                  # bad: only 1 segment
            {"href": "/subscribe/premium"},                     # bad: skip pattern
            {"href": "/sports/football/transfer-news"},         # good
            {"href": "https://other.com/news/article"},         # bad: different domain
        ],
    }

    links = _extract_article_links(result, "https://example.com/news", max_links=10)
    assert "https://example.com/news/2026/climate-deal-signed" in links
    assert "https://example.com/world/middle-east/crisis-update" in links
    assert "https://example.com/sports/football/transfer-news" in links
    assert len(links) == 3


def test_extract_article_links_respects_max():
    result = MagicMock()
    result.links = {
        "internal": [
            {"href": f"/news/article-{i}"} for i in range(20)
        ],
    }

    links = _extract_article_links(result, "https://example.com", max_links=3)
    assert len(links) == 3
