"""Tests for the crawler module (read_sources only — no network calls)."""

from __future__ import annotations

from pathlib import Path

from news_pipeline.config import Settings
from news_pipeline.crawler import read_sources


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
