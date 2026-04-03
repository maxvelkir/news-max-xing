"""Phase 3 – Synthesize processed articles into a DailyGlobalReport."""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import date

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from rich.console import Console

from news_pipeline.config import Settings
from news_pipeline.db import (
    get_connection,
    get_processed_articles_for_date,
    init_db,
    insert_daily_report,
)
from news_pipeline.models import DailyGlobalReport, MiniSummary, ThemeObject
from news_pipeline.observability import init_logfire, log_info

console = Console()

_TAG = "[bold cyan]\\[SYNTH][/bold cyan]"


def _log(msg: str) -> None:
    """Print a synthesizer log line with phase tag."""
    console.print(f"{_TAG} {msg}")

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYNTHESIZER_PROMPT = """\
You are a veteran international news editor writing a daily briefing for an informed audience. \
Given a collection of analyzed news articles (each with an ID, title, core facts, bias label, \
bias justification, and source URL), produce a comprehensive daily report as a JSON object.

WRITING STYLE:
- Write like a quality broadsheet newspaper: factual, detailed, and objective.
- Each theme's summary should be 3-5 SUBSTANTIAL paragraphs that weave together facts from \
  multiple sources into a coherent narrative.
- Attribute specific claims to their sources inline: "According to BBC...", "Le Monde reports...", \
  "As The Guardian notes..."
- Include concrete details: names, numbers, dates, quotes from the articles' core facts.
- Present contrasting viewpoints side by side without editorializing.
- When sources disagree or frame events differently, describe both framings neutrally.

Your tasks:
1. IDENTIFY MAJOR THEMES: Group related articles into 3-8 major themes.
   For each theme, write a HEADLINE (newspaper-style, not a category label) and a detailed \
   multi-paragraph SUMMARY that reads like a newspaper article.
   Also provide source_perspectives: for each outlet covering this theme, note their name, \
   bias label, and 1-2 sentences on what they specifically emphasized or how they framed it.
2. BIAS ANALYSIS: Write 2-3 paragraphs analyzing how outlets with different bias labels \
   covered the same events. Be specific — reference outlet names, their bias labels, and \
   concrete examples of differing framing, word choice, or emphasis.

Respond with ONLY a JSON object (no markdown fences) with these keys:
- "report_date": today's date as "YYYY-MM-DD"
- "major_themes": array of objects with keys:
    - "theme": newspaper headline string
    - "summary": multi-paragraph narrative string (use \\n\\n between paragraphs)
    - "source_perspectives": array of {"source_name": str, "bias_label": str, "perspective": str, "article_ids": [int]}
    - "related_article_ids": array of ints matching Article [N] IDs
- "bias_analysis": multi-paragraph string analyzing cross-outlet coverage differences"""

MINI_SUMMARY_PROMPT = """\
You are a news grouping expert. Given a batch of analyzed articles, identify the major \
themes and group articles accordingly. This is an intermediate step — keep it concise.

For each theme, write a 2-3 sentence summary noting the key facts and which outlets covered it.

Respond with ONLY a JSON object (no markdown fences) with these keys:
- "themes": array of objects, each with:
    - "theme": short headline string
    - "summary": 2-3 sentence summary string
    - "related_article_ids": array of article ID ints from this batch
- "article_count": number of articles in this batch
- "batch_index": the batch number provided"""

# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------


def create_synthesizer_agent(settings: Settings, system_prompt: str) -> Agent:
    """Create a PydanticAI Agent with text output for manual JSON parsing."""
    provider = OllamaProvider(base_url=settings.ollama_base_url)
    model = OpenAIChatModel(settings.ollama_model, provider=provider)
    return Agent(
        model=model,
        output_type=str,
        system_prompt=system_prompt,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_articles_prompt(articles: list, *, verbose: bool = False) -> str:
    """Format a list of sqlite3.Row objects into a prompt string.

    When *verbose* is True, include bias_justification (used for the final
    synthesis pass).  Batch prompts use verbose=False to keep token count low.
    """
    parts: list[str] = []
    for article in articles:
        facts = json.loads(article["core_facts"])
        facts_str = "\n".join(f"  - {fact}" for fact in facts)
        block = (
            f"Article [{article['id']}]: {article['translated_title']}\n"
            f"Source: {article['source_url']}\n"
            f"Language: {article['original_language']}\n"
            f"Bias: {article['bias_label']}\n"
        )
        if verbose and article.get("bias_justification"):
            block += f"Bias justification: {article['bias_justification']}\n"
        block += f"Key facts:\n{facts_str}\n---"
        parts.append(block)
    return "\n".join(parts)


def _extract_json_object(text: str) -> str:
    """Extract the outermost JSON object from text, ignoring preamble/postscript."""
    # Find the first { and last } to extract the JSON body
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return text.strip()
    return text[start : end + 1]


def _repair_json(text: str) -> str:
    """Attempt common structural repairs on broken LLM JSON."""
    s = text
    # Remove trailing commas before } or ]
    s = re.sub(r",\s*([}\]])", r"\1", s)
    # Strip control characters (except \n \r \t which are valid-ish)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", s)
    # Fix missing colon between "key" and "value" → "key": "value"
    s = re.sub(r'"(\s*)\n(\s*)"', r'"\1\n\2"', s)  # preserve structure first
    s = re.sub(r'"\s+"(?=[^:])', '": "', s)  # "key" "value" → "key": "value"
    # Fix unquoted keys: word followed by colon at start of line or after { or ,
    s = re.sub(r'(?<=[{,\n])\s*(\w+)\s*:', r' "\1":', s)
    return s


def _parse_json_response(text: str) -> dict:
    """Parse JSON from LLM response with aggressive fallback chain."""
    # Step 0: strip markdown fences
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    # Step 1: try direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Step 2: strict=False (allows control chars in strings)
    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        pass

    # Step 3: extract outermost JSON object
    extracted = _extract_json_object(cleaned)
    try:
        return json.loads(extracted, strict=False)
    except json.JSONDecodeError:
        pass

    # Step 4: structural repairs + extract
    repaired = _repair_json(extracted)
    return json.loads(repaired, strict=False)


_MAX_RETRIES = 2


async def _run_with_retry(agent: Agent, prompt: str, label: str = "call") -> dict:
    """Run agent and parse JSON response, retrying on parse failures."""
    last_error = None
    for attempt in range(1, _MAX_RETRIES + 1):
        result = await agent.run(prompt)
        try:
            return _parse_json_response(result.output)
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            snippet = result.output[:200].replace("\n", " ")
            _log(
                f"    [yellow]⟳ {label} JSON parse failed (attempt {attempt}/{_MAX_RETRIES}): "
                f"{exc}[/yellow]"
            )
            _log(f"      [dim]Output started with: {snippet}…[/dim]")
    raise last_error  # type: ignore[misc]


async def _process_batch(
    agent: Agent,
    articles: list,
    batch_index: int,
) -> MiniSummary:
    """Run the mini-summary agent on a single batch of articles."""
    prompt = f"Batch {batch_index}:\n\n" + _build_articles_prompt(articles)
    data = await _run_with_retry(agent, prompt, label=f"Batch {batch_index}")
    return MiniSummary.model_validate(data)


# ---------------------------------------------------------------------------
# Main synthesis pipeline
# ---------------------------------------------------------------------------


async def run_synthesizer(settings: Settings, target_date: date | None = None) -> dict:
    """Synthesize processed articles for the given date into a DailyGlobalReport."""
    init_logfire(settings)
    conn = get_connection(settings)
    init_db(conn)

    today = target_date or date.today()
    articles = get_processed_articles_for_date(conn, today)

    if not articles:
        _log(
            f"[yellow]No processed articles found for {today}. Nothing to synthesize.[/yellow]"
        )
        conn.close()
        return {"articles_processed": 0, "themes_found": 0, "batches_used": 0}

    _log(
        f"[cyan]Synthesizing {len(articles)} articles for {today} "
        f"(model={settings.ollama_model}, workers={settings.llm_concurrency})…[/cyan]"
    )

    batches_used = 1
    t0 = time.monotonic()

    try:
        if len(articles) <= settings.batch_threshold:
            # --- Single-pass synthesis ---
            agent = create_synthesizer_agent(settings, system_prompt=SYNTHESIZER_PROMPT)
            prompt = _build_articles_prompt(articles, verbose=True)
            _log("  [dim]Running single-pass synthesis…[/dim]")
            data = await _run_with_retry(agent, prompt, label="Single-pass")
            data.setdefault("report_date", today.isoformat())
            report = DailyGlobalReport.model_validate(data)
        else:
            # --- Multi-pass batched synthesis ---
            mini_agent = create_synthesizer_agent(settings, system_prompt=MINI_SUMMARY_PROMPT)

            batches = [
                articles[i : i + settings.batch_size]
                for i in range(0, len(articles), settings.batch_size)
            ]
            batches_used = len(batches)

            _log(
                f"  [dim]Large article set – splitting into {batches_used} batches.[/dim]"
            )

            mini_summaries: list[MiniSummary] = []
            sem = asyncio.Semaphore(settings.llm_concurrency)

            async def _run_batch(idx: int, batch: list) -> MiniSummary:
                async with sem:
                    _log(
                        f"  [dim]Batch {idx + 1}/{batches_used} ({len(batch)} articles)…[/dim]"
                    )
                    return await _process_batch(mini_agent, batch, idx)

            mini_summaries = await asyncio.gather(
                *[_run_batch(idx, batch) for idx, batch in enumerate(batches)]
            )

            # Phase B: final synthesis from mini-summaries
            combined_parts: list[str] = []
            for ms in mini_summaries:
                for theme in ms.themes:
                    perspectives_str = ""
                    if theme.source_perspectives:
                        persp_lines = []
                        for sp in theme.source_perspectives:
                            persp_lines.append(
                                f"  - {sp.source_name} [{sp.bias_label}]: {sp.perspective}"
                            )
                        perspectives_str = "\nSource perspectives:\n" + "\n".join(persp_lines)
                    elif theme.regional_perspectives:
                        perspectives_str = (
                            "\nRegional perspectives: " + "; ".join(theme.regional_perspectives)
                        )
                    combined_parts.append(
                        f"Theme: {theme.theme}\n"
                        f"Summary: {theme.summary}\n"
                        f"{perspectives_str}\n"
                        f"Article IDs: {theme.related_article_ids}\n"
                        f"---"
                    )
            combined_prompt = (
                "Below are intermediate theme summaries from multiple batches. "
                "Merge overlapping themes, preserve source attributions and details, "
                "and produce a single comprehensive daily report with rich multi-paragraph "
                "narratives for each theme.\n\n"
                + "\n".join(combined_parts)
            )

            final_agent = create_synthesizer_agent(settings, system_prompt=SYNTHESIZER_PROMPT)
            _log("  [dim]Running final synthesis pass…[/dim]")
            data = await _run_with_retry(final_agent, combined_prompt, label="Final pass")
            data.setdefault("report_date", today.isoformat())
            report = DailyGlobalReport.model_validate(data)

    except Exception as exc:
        elapsed = time.monotonic() - t0
        _log(f"  [red]✗ Synthesis failed ({elapsed:.1f}s):[/red] {type(exc).__name__}: {exc}")
        conn.close()
        return {"articles_processed": len(articles), "themes_found": 0, "batches_used": batches_used, "error": str(exc)}

    elapsed = time.monotonic() - t0

    # Persist the report
    from news_pipeline.report import render_report

    report_md = render_report(report)
    insert_daily_report(
        conn,
        report_date=today,
        major_themes=json.dumps(
            [t.model_dump(mode="json") for t in report.major_themes]
        ),
        bias_analysis=report.bias_analysis,
        source_map=json.dumps(report.source_map),
        report_markdown=report_md,
    )
    conn.close()

    stats = {
        "articles_processed": len(articles),
        "themes_found": len(report.major_themes),
        "batches_used": batches_used,
    }
    _log(
        f"  [green]✓ Report generated ({elapsed:.1f}s) — "
        f"{stats['themes_found']} themes from {stats['articles_processed']} articles[/green]"
    )
    log_info("daily_report_generated", themes=len(report.major_themes), articles=len(articles))
    return stats


# ---------------------------------------------------------------------------
# Synchronous wrapper
# ---------------------------------------------------------------------------


def synthesize(settings: Settings, target_date: date | None = None) -> dict:
    """Synchronous entry-point for the synthesizer."""
    return asyncio.run(run_synthesizer(settings, target_date=target_date))
