"""Pydantic schemas for the news pipeline."""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field


class BiasLabel(str, Enum):
    LEFT = "Left"
    CENTER_LEFT = "Center-Left"
    CENTER = "Center"
    CENTER_RIGHT = "Center-Right"
    RIGHT = "Right"


class StoryDetail(BaseModel):
    """Phase 2 output: structured extraction from a single article."""

    original_language: str = Field(
        description="ISO 639-1 language code of the original article (e.g., 'fr', 'ar', 'en')"
    )
    translated_title: str = Field(
        description="Article title normalized/translated to English"
    )
    core_facts: list[str] = Field(
        description="3-7 key factual claims from the article"
    )
    bias_label: BiasLabel = Field(
        description="Political bias classification of the article"
    )
    bias_justification: str = Field(
        description="Explanation of why this bias label was chosen, citing specific linguistic markers"
    )


class SourcePerspective(BaseModel):
    """How a specific source covered a theme."""

    source_name: str = Field(description="Outlet name (e.g., 'BBC', 'Le Monde')")
    bias_label: str = Field(description="Outlet's bias classification")
    perspective: str = Field(
        description="1-2 sentences on what this outlet emphasized or how it framed the story"
    )
    article_ids: list[int] = Field(
        default_factory=list,
        description="IDs of this outlet's articles related to the theme",
    )


class ThemeObject(BaseModel):
    """A major theme identified across multiple articles."""

    theme: str = Field(description="Theme headline (e.g., 'US Tariffs Spark Global Trade Tensions')")
    summary: str = Field(
        description=(
            "A comprehensive, multi-paragraph newspaper-style synthesis. "
            "Write 3-5 paragraphs weaving together facts from multiple sources. "
            "Attribute claims to specific outlets inline (e.g., 'according to BBC', 'Le Monde reports')."
        )
    )
    regional_perspectives: list[str] = Field(
        default_factory=list,
        description="How different regions/outlets covered this theme",
    )
    source_perspectives: list[SourcePerspective] = Field(
        default_factory=list,
        description="Per-outlet breakdown of how each source covered this theme",
    )
    related_article_ids: list[int] = Field(
        default_factory=list,
        description="IDs of processed articles related to this theme",
    )


class DailyGlobalReport(BaseModel):
    """Phase 3 output: synthesized daily report."""

    report_date: date
    major_themes: list[ThemeObject] = Field(
        description="3-8 major themes identified across all articles"
    )
    bias_analysis: str = Field(
        description="Cross-outlet bias comparison summarizing how different outlets covered the same events"
    )
    source_map: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Mapping of specific claims to their source URLs",
    )


class MiniSummary(BaseModel):
    """Intermediate summary used when batching large article sets."""

    themes: list[ThemeObject]
    article_count: int = 0
    batch_index: int = 0
