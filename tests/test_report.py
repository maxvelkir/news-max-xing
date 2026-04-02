"""Tests for report rendering and saving."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from news_pipeline.models import DailyGlobalReport, ThemeObject
from news_pipeline.report import render_report, render_status_table, save_report


def _make_theme(**overrides) -> ThemeObject:
    defaults = {
        "theme": "Climate Summit",
        "summary": "Leaders gathered to discuss climate targets.",
        "regional_perspectives": ["EU pushes strict caps", "US cautious"],
        "related_article_ids": [1, 2],
    }
    defaults.update(overrides)
    return ThemeObject(**defaults)


def _make_report(**overrides) -> DailyGlobalReport:
    defaults = {
        "report_date": date(2026, 3, 31),
        "major_themes": [_make_theme()],
        "bias_analysis": "Overall balanced coverage.",
        "source_map": {},
    }
    defaults.update(overrides)
    return DailyGlobalReport(**defaults)


def _make_article_row(
    id: int = 1,
    translated_title: str = "Test Article",
    source_url: str = "https://www.bbc.com/news/article-1",
    original_language: str = "en",
    bias_label: str = "Center",
    core_facts: list[str] | None = None,
):
    """Create a dict that quacks like a sqlite3.Row."""
    return {
        "id": id,
        "translated_title": translated_title,
        "source_url": source_url,
        "original_language": original_language,
        "bias_label": bias_label,
        "core_facts": json.dumps(core_facts or ["Fact one"]),
        "bias_justification": "Neutral reporting.",
    }


# ------------------------------------------------------------------
# render_report — without articles (backward compat)
# ------------------------------------------------------------------

def test_render_report_without_articles():
    md = render_report(_make_report())

    assert md.startswith("# 🌍 Daily Global News Report — 2026-03-31")
    assert "## Themes" in md
    assert "### 1. Climate Summit" in md
    assert "## Bias Analysis" in md
    assert "Overall balanced coverage." in md


def test_render_report_empty_themes():
    report = _make_report(major_themes=[])
    md = render_report(report)

    assert "*No major themes identified for this date.*" in md


# ------------------------------------------------------------------
# render_report — with articles (new rich format)
# ------------------------------------------------------------------

def test_render_report_with_articles_overview():
    articles = [
        _make_article_row(id=1, bias_label="Center", original_language="en"),
        _make_article_row(id=2, bias_label="Left", original_language="fr",
                          source_url="https://www.lemonde.fr/article"),
    ]
    md = render_report(_make_report(), articles=articles)

    assert "## Overview" in md
    assert "**2** articles" in md
    assert "**2** languages" in md
    assert "Center" in md
    assert "Left" in md


def test_render_report_with_articles_theme_sources():
    articles = [
        _make_article_row(id=1, translated_title="BBC Article",
                          source_url="https://www.bbc.com/news/test",
                          bias_label="Center"),
        _make_article_row(id=2, translated_title="Guardian Article",
                          source_url="https://www.theguardian.com/test",
                          bias_label="Center-Left"),
    ]
    report = _make_report(major_themes=[_make_theme(related_article_ids=[1, 2])])
    md = render_report(report, articles=articles)

    assert "**What sources say:**" in md
    assert "bbc.com" in md
    assert "theguardian.com" in md
    assert "[link](https://www.bbc.com/news/test)" in md
    assert "🔵" in md  # Center emoji
    assert "🟠" in md  # Center-Left emoji


def test_render_report_with_articles_coverage_map():
    articles = [
        _make_article_row(id=1, original_language="en",
                          source_url="https://www.bbc.com/a"),
        _make_article_row(id=2, original_language="en",
                          source_url="https://www.bbc.com/b"),
        _make_article_row(id=3, original_language="fr",
                          source_url="https://www.lemonde.fr/x"),
    ]
    md = render_report(_make_report(), articles=articles)

    assert "## Coverage Map" in md
    assert "| en |" in md
    assert "| fr |" in md
    assert "bbc.com" in md


def test_render_report_no_source_map_section():
    """Source Map section should no longer appear."""
    md = render_report(_make_report())
    assert "## Source Map" not in md


# ------------------------------------------------------------------
# save_report
# ------------------------------------------------------------------

def test_save_report_creates_file(tmp_path: Path):
    report = _make_report()
    path = save_report(report, output_dir=tmp_path)

    assert path.exists()
    assert path.name == "2026-03-31.md"
    content = path.read_text(encoding="utf-8")
    assert "Daily Global News Report" in content


def test_save_report_with_articles(tmp_path: Path):
    articles = [_make_article_row()]
    report = _make_report()
    path = save_report(report, output_dir=tmp_path, articles=articles)

    content = path.read_text(encoding="utf-8")
    assert "## Overview" in content
    assert "## Coverage Map" in content


# ------------------------------------------------------------------
# render_status_table
# ------------------------------------------------------------------

def test_render_status_table_format():
    status = {
        "date": "2026-03-31",
        "raw_articles": {"pending": 5, "done": 10, "failed": 2},
        "processed_count": 10,
        "report_generated": True,
    }
    output = render_status_table(status)

    assert "Pipeline Status for 2026-03-31" in output
    assert "pending:   5" in output
    assert "processed: 10" in output
    assert "failed:    2" in output
    assert "Processed:     10" in output
    assert "✅ yes" in output


def test_render_status_table_no_report():
    status = {
        "date": "2026-03-31",
        "raw_articles": {},
        "processed_count": 0,
        "report_generated": False,
    }
    output = render_status_table(status)
    assert "❌ no" in output
