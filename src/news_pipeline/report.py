from __future__ import annotations

import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlparse

from news_pipeline.models import DailyGlobalReport, ThemeObject

# Bias label → emoji for visual scanning
_BIAS_EMOJI = {
    "Left": "🔴",
    "Center-Left": "🟠",
    "Center": "🔵",
    "Center-Right": "🟡",
    "Right": "🟣",
}


def _domain(url: str) -> str:
    """Extract a short domain name from a URL."""
    host = urlparse(url).netloc
    # Strip www. prefix for cleaner display
    return host.removeprefix("www.")


def _render_overview(articles: list) -> list[str]:
    """Render the Overview section from raw article rows."""
    lines: list[str] = []
    if not articles:
        lines.append("*No article data available.*")
        lines.append("")
        return lines

    # Count unique sources and languages
    domains = {_domain(a["source_url"]) for a in articles}
    languages = Counter(a["original_language"] for a in articles)
    bias_counts = Counter(a["bias_label"] for a in articles)

    lines.append(
        f"**{len(articles)}** articles from **{len(domains)}** sources "
        f"across **{len(languages)}** languages"
    )
    lines.append("")
    lines.append("| Bias | Count |")
    lines.append("|------|------:|")
    for label in ["Left", "Center-Left", "Center", "Center-Right", "Right"]:
        count = bias_counts.get(label, 0)
        if count:
            emoji = _BIAS_EMOJI.get(label, "")
            lines.append(f"| {emoji} {label} | {count} |")
    lines.append("")
    return lines


def _render_theme_sources(theme: ThemeObject, articles_by_id: dict) -> list[str]:
    """Render the per-source details for a theme using real DB data."""
    lines: list[str] = []
    matched = [articles_by_id[aid] for aid in theme.related_article_ids if aid in articles_by_id]
    if not matched:
        return lines

    lines.append("**What sources say:**")
    for a in matched:
        emoji = _BIAS_EMOJI.get(a["bias_label"], "⚪")
        domain = _domain(a["source_url"])
        title = a["translated_title"]
        lang = a["original_language"]
        url = a["source_url"]
        lines.append(
            f"- {emoji} **{domain}** [{a['bias_label']}, {lang}]: "
            f"\"{title}\" — [link]({url})"
        )
    lines.append("")
    return lines


def _render_coverage_map(articles: list) -> list[str]:
    """Render the Coverage Map section from article rows."""
    lines: list[str] = []
    if not articles:
        return lines

    # Group by language
    lang_articles: dict[str, list] = {}
    for a in articles:
        lang_articles.setdefault(a["original_language"], []).append(a)

    lines.append("| Language | Articles | Top Sources |")
    lines.append("|----------|--------:|-------------|")

    for lang, arts in sorted(lang_articles.items(), key=lambda x: -len(x[1])):
        count = len(arts)
        # Count articles per domain
        domain_counts = Counter(_domain(a["source_url"]) for a in arts)
        top = ", ".join(f"{d} ({c})" for d, c in domain_counts.most_common(4))
        lines.append(f"| {lang} | {count} | {top} |")

    lines.append("")
    return lines


def render_report(report: DailyGlobalReport, articles: list | None = None) -> str:
    """Render a DailyGlobalReport as formatted Markdown.

    Args:
        report: The synthesized report from the LLM.
        articles: Optional list of sqlite3.Row objects with processed article data.
                  When provided, enables per-source details, overview stats, and coverage map.
    """
    lines: list[str] = []
    lines.append(f"# 🌍 Daily Global News Report — {report.report_date.isoformat()}")
    lines.append("")

    # --- Overview ---
    if articles:
        lines.append("## Overview")
        lines.append("")
        lines.extend(_render_overview(articles))

    # Build article lookup by ID
    articles_by_id: dict[int, dict] = {}
    if articles:
        for a in articles:
            articles_by_id[a["id"]] = a

    # --- Major Themes ---
    lines.append("## Themes")
    lines.append("")

    if not report.major_themes:
        lines.append("*No major themes identified for this date.*")
        lines.append("")
    else:
        for idx, theme in enumerate(report.major_themes, start=1):
            lines.append(f"### {idx}. {theme.theme}")
            lines.append("")
            lines.append(f"{theme.summary}")
            lines.append("")
            if theme.regional_perspectives:
                lines.append("**Regional perspectives:** " + " · ".join(theme.regional_perspectives))
                lines.append("")
            # Per-source details from DB
            if articles_by_id:
                lines.extend(_render_theme_sources(theme, articles_by_id))
            lines.append("---")
            lines.append("")

    # --- Bias Analysis ---
    lines.append("## Bias Analysis")
    lines.append("")
    if report.bias_analysis:
        lines.append(report.bias_analysis)
    else:
        lines.append("*No bias analysis available.*")
    lines.append("")

    # --- Coverage Map ---
    if articles:
        lines.append("## Coverage Map")
        lines.append("")
        lines.extend(_render_coverage_map(articles))

    # --- Footer ---
    lines.append("---")
    lines.append(f"*Generated by News Pipeline on {datetime.now().strftime('%Y-%m-%d %H:%M')}*")
    lines.append("")

    return "\n".join(lines)


def save_report(
    report: DailyGlobalReport,
    output_dir: Path = Path("reports"),
    articles: list | None = None,
) -> Path:
    """Render the report to Markdown and save it to *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_report(report, articles=articles)
    path = output_dir / f"{report.report_date.isoformat()}.md"
    path.write_text(markdown, encoding="utf-8")
    return path


def render_status_table(status: dict) -> str:
    """Return a rich-compatible formatted string for pipeline status."""
    lines: list[str] = []
    lines.append(f"Pipeline Status for {status.get('date', 'unknown')}")
    lines.append("=" * 45)

    # Raw articles breakdown
    raw: dict[str, int] = status.get("raw_articles", {})
    pending = raw.get("pending", 0)
    processed = raw.get("done", 0)
    failed = raw.get("failed", 0)
    total_raw = sum(raw.values())

    lines.append("")
    lines.append(f"  Raw articles:  {total_raw}")
    lines.append(f"    ├─ pending:   {pending}")
    lines.append(f"    ├─ processed: {processed}")
    lines.append(f"    └─ failed:    {failed}")

    # Processed articles
    processed_count: int = status.get("processed_count", 0)
    lines.append(f"  Processed:     {processed_count}")

    # Report status
    report_generated: bool = status.get("report_generated", False)
    marker = "✅ yes" if report_generated else "❌ no"
    lines.append(f"  Report ready:  {marker}")
    lines.append("")

    return "\n".join(lines)
