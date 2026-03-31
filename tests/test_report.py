"""Tests for report rendering and saving."""

from __future__ import annotations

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
        "source_map": {"Claim A": ["https://a.com", "https://b.com"]},
    }
    defaults.update(overrides)
    return DailyGlobalReport(**defaults)


# ------------------------------------------------------------------
# render_report
# ------------------------------------------------------------------

def test_render_report_markdown_structure():
    md = render_report(_make_report())

    assert md.startswith("# 🌍 Daily Global News Report — 2026-03-31")
    assert "## Major Themes" in md
    assert "### 1. Climate Summit" in md
    assert "**Regional Perspectives:**" in md
    assert "- EU pushes strict caps" in md
    assert "## Bias Analysis" in md
    assert "Overall balanced coverage." in md
    assert "## Source Map" in md
    assert "Claim A" in md
    assert "[Source 1](https://a.com)" in md


def test_render_report_empty_themes_and_source_map():
    report = _make_report(major_themes=[], source_map={})
    md = render_report(report)

    assert "*No major themes identified for this date.*" in md
    assert "*No source map available.*" in md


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
