"""Tests for Pydantic models."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from news_pipeline.models import (
    BiasLabel,
    DailyGlobalReport,
    MiniSummary,
    StoryDetail,
    ThemeObject,
)


# ------------------------------------------------------------------
# BiasLabel
# ------------------------------------------------------------------

def test_bias_label_values():
    assert BiasLabel.LEFT.value == "Left"
    assert BiasLabel.CENTER_LEFT.value == "Center-Left"
    assert BiasLabel.CENTER.value == "Center"
    assert BiasLabel.CENTER_RIGHT.value == "Center-Right"
    assert BiasLabel.RIGHT.value == "Right"


def test_bias_label_from_value():
    assert BiasLabel("Center") is BiasLabel.CENTER


# ------------------------------------------------------------------
# StoryDetail
# ------------------------------------------------------------------

def test_story_detail_valid():
    detail = StoryDetail(
        original_language="fr",
        translated_title="France Protests",
        core_facts=["fact1", "fact2", "fact3"],
        bias_label=BiasLabel.CENTER_LEFT,
        bias_justification="Uses emotive language.",
    )
    assert detail.original_language == "fr"
    assert detail.bias_label is BiasLabel.CENTER_LEFT
    assert len(detail.core_facts) == 3


def test_story_detail_accepts_string_bias_label():
    detail = StoryDetail(
        original_language="en",
        translated_title="Title",
        core_facts=["f"],
        bias_label="Right",
        bias_justification="reason",
    )
    assert detail.bias_label is BiasLabel.RIGHT


def test_story_detail_rejects_invalid_bias_label():
    with pytest.raises(ValidationError):
        StoryDetail(
            original_language="en",
            translated_title="Title",
            core_facts=["f"],
            bias_label="InvalidLabel",
            bias_justification="reason",
        )


def test_story_detail_missing_required_field():
    with pytest.raises(ValidationError):
        StoryDetail(
            original_language="en",
            # translated_title intentionally omitted
            core_facts=["f"],
            bias_label="Center",
            bias_justification="reason",
        )


# ------------------------------------------------------------------
# ThemeObject
# ------------------------------------------------------------------

def test_theme_object_creation():
    theme = ThemeObject(
        theme="EU Climate Policy",
        summary="Across the continent, debates rage.",
        regional_perspectives=["France opposes", "Germany supports"],
        related_article_ids=[1, 2, 3],
    )
    assert theme.theme == "EU Climate Policy"
    assert len(theme.regional_perspectives) == 2
    assert theme.related_article_ids == [1, 2, 3]


# ------------------------------------------------------------------
# DailyGlobalReport
# ------------------------------------------------------------------

def _make_theme(**overrides) -> ThemeObject:
    defaults = {
        "theme": "Test Theme",
        "summary": "Summary text.",
        "regional_perspectives": ["perspective1"],
        "related_article_ids": [1],
    }
    defaults.update(overrides)
    return ThemeObject(**defaults)


def test_daily_global_report_serialization():
    report = DailyGlobalReport(
        report_date=date(2026, 3, 31),
        major_themes=[_make_theme()],
        bias_analysis="Balanced.",
        source_map={"claim1": ["https://a.com"]},
    )

    data = report.model_dump()
    assert data["report_date"] == date(2026, 3, 31)
    assert len(data["major_themes"]) == 1

    restored = DailyGlobalReport.model_validate(data)
    assert restored == report


def test_daily_global_report_json_round_trip():
    report = DailyGlobalReport(
        report_date=date(2026, 3, 31),
        major_themes=[_make_theme()],
        bias_analysis="Analysis.",
        source_map={},
    )
    json_str = report.model_dump_json()
    restored = DailyGlobalReport.model_validate_json(json_str)
    assert restored == report


# ------------------------------------------------------------------
# MiniSummary
# ------------------------------------------------------------------

def test_mini_summary_creation():
    ms = MiniSummary(
        themes=[_make_theme()],
        article_count=5,
        batch_index=0,
    )
    assert ms.article_count == 5
    assert ms.batch_index == 0
    assert len(ms.themes) == 1
