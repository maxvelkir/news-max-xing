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
    return host.removeprefix("www.")


def _outlet_name(url: str) -> str:
    """Derive a human-friendly outlet name from a URL."""
    domain = _domain(url)
    name_map = {
        "bbc.com": "BBC",
        "theguardian.com": "The Guardian",
        "lemonde.fr": "Le Monde",
        "france24.com": "France 24",
        "rfi.fr": "RFI",
        "reuters.com": "Reuters",
        "aljazeera.com": "Al Jazeera",
        "dw.com": "DW",
        "elpais.com": "El País",
        "zeit.de": "Die Zeit",
    }
    return name_map.get(domain, domain)


def _render_at_a_glance(articles: list) -> list[str]:
    """Render the At a Glance section from processed article rows."""
    lines: list[str] = []
    if not articles:
        lines.append("*No article data available.*")
        lines.append("")
        return lines

    domains = {_domain(a["source_url"]) for a in articles}
    languages = Counter(a["original_language"] for a in articles)
    bias_counts = Counter(a["bias_label"] for a in articles)

    lang_display = ", ".join(
        f"{lang} ({count})" for lang, count in languages.most_common()
    )

    lines.append(
        f"**{len(articles)}** articles · **{len(domains)}** outlets · "
        f"**{len(languages)}** languages ({lang_display})"
    )
    lines.append("")

    # Inline bias breakdown
    bias_parts = []
    for label in ["Left", "Center-Left", "Center", "Center-Right", "Right"]:
        count = bias_counts.get(label, 0)
        if count:
            emoji = _BIAS_EMOJI.get(label, "")
            bias_parts.append(f"{emoji} {label}: {count}")
    if bias_parts:
        lines.append("**Political spectrum:** " + " · ".join(bias_parts))
        lines.append("")

    return lines


def _render_theme_narrative(theme: ThemeObject, articles_by_id: dict) -> list[str]:
    """Render a single theme as a newspaper article section."""
    lines: list[str] = []

    # Theme headline
    lines.append(f"### {theme.theme}")
    lines.append("")

    # Main narrative (multi-paragraph)
    if theme.summary:
        # Ensure paragraph breaks render properly
        paragraphs = theme.summary.split("\n\n")
        for para in paragraphs:
            cleaned = para.strip().replace("\n", " ")
            if cleaned:
                lines.append(cleaned)
                lines.append("")

    # Source perspectives (how each outlet covered it)
    if theme.source_perspectives:
        lines.append("#### How outlets covered this")
        lines.append("")
        for sp in theme.source_perspectives:
            emoji = _BIAS_EMOJI.get(sp.bias_label, "⚪")
            # Find the actual URLs for this outlet's articles
            urls = []
            for aid in sp.article_ids:
                if aid in articles_by_id:
                    urls.append(articles_by_id[aid]["source_url"])
            url_links = ""
            if urls:
                link_parts = [f"[↗]({u})" for u in urls[:3]]
                url_links = " " + " ".join(link_parts)
            lines.append(
                f"- {emoji} **{sp.source_name}** ({sp.bias_label}): "
                f"{sp.perspective}{url_links}"
            )
        lines.append("")

    # Source citations (from DB data)
    matched = [articles_by_id[aid] for aid in theme.related_article_ids if aid in articles_by_id]
    if matched:
        lines.append("📰 **Sources:** ")
        source_links = []
        for a in matched:
            outlet = _outlet_name(a["source_url"])
            source_links.append(f"[{outlet}: {a['translated_title']}]({a['source_url']})")
        lines.append(" · ".join(source_links))
        lines.append("")

    return lines


def _render_bias_analysis(report: DailyGlobalReport) -> list[str]:
    """Render the Bias Analysis section."""
    lines: list[str] = []
    if report.bias_analysis:
        paragraphs = report.bias_analysis.split("\n\n")
        for para in paragraphs:
            cleaned = para.strip().replace("\n", " ")
            if cleaned:
                lines.append(cleaned)
                lines.append("")
    else:
        lines.append("*No bias analysis available.*")
        lines.append("")
    return lines


def _render_coverage_map(articles: list) -> list[str]:
    """Render the Coverage Map — which outlets covered what, grouped by language."""
    lines: list[str] = []
    if not articles:
        return lines

    # Group by outlet
    outlet_data: dict[str, dict] = {}
    for a in articles:
        domain = _domain(a["source_url"])
        name = _outlet_name(a["source_url"])
        if domain not in outlet_data:
            outlet_data[domain] = {
                "name": name,
                "articles": 0,
                "languages": set(),
                "bias_labels": Counter(),
            }
        outlet_data[domain]["articles"] += 1
        outlet_data[domain]["languages"].add(a["original_language"])
        outlet_data[domain]["bias_labels"][a["bias_label"]] += 1

    lines.append("| Outlet | Articles | Language | Bias Profile |")
    lines.append("|--------|--------:|----------|--------------|")

    for _domain_key, data in sorted(outlet_data.items(), key=lambda x: -x[1]["articles"]):
        langs = ", ".join(sorted(data["languages"]))
        bias_profile = ", ".join(
            f"{_BIAS_EMOJI.get(label, '')} {label}"
            for label, _ in data["bias_labels"].most_common()
        )
        lines.append(f"| {data['name']} | {data['articles']} | {langs} | {bias_profile} |")

    lines.append("")
    return lines


def render_report(report: DailyGlobalReport, articles: list | None = None) -> str:
    """Render a DailyGlobalReport as a newspaper-style Markdown document."""
    lines: list[str] = []
    lines.append(f"# 🌍 Daily Global News Briefing — {report.report_date.isoformat()}")
    lines.append("")

    # --- At a Glance ---
    if articles:
        lines.append("## At a Glance")
        lines.append("")
        lines.extend(_render_at_a_glance(articles))

    # Build article lookup by ID
    articles_by_id: dict[int, dict] = {}
    if articles:
        for a in articles:
            articles_by_id[a["id"]] = a

    # --- Themes as newspaper sections ---
    if not report.major_themes:
        lines.append("## Today's Stories")
        lines.append("")
        lines.append("*No major themes identified for this date.*")
        lines.append("")
    else:
        lines.append("## Today's Stories")
        lines.append("")
        for theme in report.major_themes:
            lines.extend(_render_theme_narrative(theme, articles_by_id))
            lines.append("---")
            lines.append("")

    # --- Bias Analysis ---
    lines.append("## Across the Political Spectrum")
    lines.append("")
    lines.extend(_render_bias_analysis(report))

    # --- Coverage Map ---
    if articles:
        lines.append("## Source Overview")
        lines.append("")
        lines.extend(_render_coverage_map(articles))

    # --- Footer ---
    lines.append("---")
    lines.append(
        f"*Generated by News Pipeline on {datetime.now().strftime('%Y-%m-%d %H:%M')} · "
        f"{len(report.major_themes)} stories · "
        f"{len(articles) if articles else '?'} sources analyzed*"
    )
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
