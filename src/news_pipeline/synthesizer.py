"""Phase 3 – Synthesize processed articles into a DailyGlobalReport."""

from __future__ import annotations

import asyncio
import json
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

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYNTHESIZER_PROMPT = """\
You are a global news synthesis expert. Given a collection of analyzed news articles \
(each with title, core facts, bias label, and source URL), produce a comprehensive \
daily report.

Your tasks:
1. IDENTIFY MAJOR THEMES: Group related articles into 3-8 major themes. For each theme,
   provide a neutral synthesis and note how different regions/outlets covered it.
2. BIAS ANALYSIS: Summarize how outlets with different bias labels covered the same events.
   Be specific — cite which outlets said what. Example: "The London move was described as
   'strategic' by Right-leaning outlets (Source A) but 'risky' by Left-leaning sources (Source B)."
3. SOURCE MAP: For each major claim in your report, cite the original source URLs.

Be analytical, neutral, and precise. Your audience is an informed reader who wants
to understand global news through multiple perspectives."""

MINI_SUMMARY_PROMPT = """\
You are a news grouping expert. Given a batch of analyzed articles, identify the major
themes and group articles accordingly. This is an intermediate step — be thorough but concise.
Preserve all source URLs and article IDs for the final synthesis."""

# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------


def create_synthesizer_agent(
    settings: Settings,
    output_type: type,
    system_prompt: str,
) -> Agent:
    """Create a PydanticAI Agent configured for the given output type and prompt."""
    provider = OllamaProvider(base_url=settings.ollama_base_url)
    model = OpenAIChatModel(settings.ollama_model, provider=provider)
    return Agent(
        model=model,
        output_type=output_type,
        system_prompt=system_prompt,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_articles_prompt(articles: list) -> str:
    """Format a list of sqlite3.Row objects into a prompt string."""
    parts: list[str] = []
    for article in articles:
        facts = json.loads(article["core_facts"])
        facts_str = "\n".join(f"- {fact}" for fact in facts)
        parts.append(
            f"Article [{article['id']}]: {article['translated_title']}\n"
            f"Source: {article['source_url']}\n"
            f"Language: {article['original_language']}\n"
            f"Bias: {article['bias_label']}\n"
            f"Facts:\n{facts_str}\n"
            f"---"
        )
    return "\n".join(parts)


async def _process_batch(
    agent: Agent,
    articles: list,
    batch_index: int,
) -> MiniSummary:
    """Run the mini-summary agent on a single batch of articles."""
    prompt = _build_articles_prompt(articles)
    result = await agent.run(prompt)
    return result.output


# ---------------------------------------------------------------------------
# Main synthesis pipeline
# ---------------------------------------------------------------------------


async def run_synthesizer(settings: Settings) -> dict:
    """Synthesize today's processed articles into a DailyGlobalReport."""
    init_logfire(settings)
    conn = get_connection(settings)
    init_db(conn)

    today = date.today()
    articles = get_processed_articles_for_date(conn, today)

    if not articles:
        console.print(
            f"[yellow]No processed articles found for {today}. Nothing to synthesize.[/yellow]"
        )
        return {"articles_processed": 0, "themes_found": 0, "batches_used": 0}

    console.print(
        f"[cyan]Synthesizing {len(articles)} articles for {today}…[/cyan]"
    )

    batches_used = 1

    if len(articles) <= settings.batch_threshold:
        # --- Single-pass synthesis ---
        agent = create_synthesizer_agent(
            settings,
            output_type=DailyGlobalReport,
            system_prompt=SYNTHESIZER_PROMPT,
        )
        prompt = _build_articles_prompt(articles)
        result = await agent.run(prompt)
        report: DailyGlobalReport = result.output
    else:
        # --- Multi-pass batched synthesis ---
        # Phase A: produce MiniSummary per batch
        mini_agent = create_synthesizer_agent(
            settings,
            output_type=MiniSummary,
            system_prompt=MINI_SUMMARY_PROMPT,
        )

        batches = [
            articles[i : i + settings.batch_size]
            for i in range(0, len(articles), settings.batch_size)
        ]
        batches_used = len(batches)

        console.print(
            f"[cyan]Large article set – splitting into {batches_used} batches.[/cyan]"
        )

        mini_summaries: list[MiniSummary] = []
        for idx, batch in enumerate(batches):
            console.print(
                f"  [dim]Processing batch {idx + 1}/{batches_used} "
                f"({len(batch)} articles)…[/dim]"
            )
            summary = await _process_batch(mini_agent, batch, idx)
            mini_summaries.append(summary)

        # Phase B: final synthesis from mini-summaries
        combined_parts: list[str] = []
        for ms in mini_summaries:
            for theme in ms.themes:
                combined_parts.append(
                    f"Theme: {theme.theme}\n"
                    f"Summary: {theme.summary}\n"
                    f"Perspectives: {'; '.join(theme.regional_perspectives)}\n"
                    f"Article IDs: {theme.related_article_ids}\n"
                    f"---"
                )
        combined_prompt = (
            "Below are intermediate theme summaries from multiple batches. "
            "Merge and synthesize them into a single comprehensive daily report.\n\n"
            + "\n".join(combined_parts)
        )

        final_agent = create_synthesizer_agent(
            settings,
            output_type=DailyGlobalReport,
            system_prompt=SYNTHESIZER_PROMPT,
        )
        result = await final_agent.run(combined_prompt)
        report = result.output

    # Persist the report
    insert_daily_report(
        conn,
        report_date=today,
        major_themes=json.dumps(
            [t.model_dump(mode="json") for t in report.major_themes]
        ),
        bias_analysis=report.bias_analysis,
        source_map=json.dumps(report.source_map),
        report_markdown=report.model_dump_json(indent=2),
    )

    stats = {
        "articles_processed": len(articles),
        "themes_found": len(report.major_themes),
        "batches_used": batches_used,
    }
    console.print(f"[green]✓ Daily report saved – {stats}[/green]")
    log_info("daily_report_generated", themes=len(report.major_themes), articles=len(articles))
    return stats


# ---------------------------------------------------------------------------
# Synchronous wrapper
# ---------------------------------------------------------------------------


def synthesize(settings: Settings) -> dict:
    """Synchronous entry-point for the synthesizer."""
    return asyncio.run(run_synthesizer(settings))
