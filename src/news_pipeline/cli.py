"""CLI entrypoint for the news pipeline."""

from __future__ import annotations

from datetime import date

import typer
from rich.console import Console

from news_pipeline.config import get_settings

app = typer.Typer(
    name="news-pipeline",
    help="Local-first news aggregation and bias analysis pipeline.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def crawl() -> None:
    """Phase 1: Crawl news sources and store raw markdown."""
    from news_pipeline.crawler import crawl as run_crawl

    settings = get_settings()
    console.print("[bold]Phase 1: Stealth Crawl[/bold]\n")
    stats = run_crawl(settings)
    console.print(f"\n[green]Crawl complete:[/green] {stats}")


@app.command()
def extract() -> None:
    """Phase 2: Extract structured data from raw articles via LLM."""
    from news_pipeline.extractor import extract as run_extract

    settings = get_settings()
    console.print("[bold]Phase 2: Structured Extraction[/bold]\n")
    stats = run_extract(settings)
    console.print(f"\n[green]Extraction complete:[/green] {stats}")


@app.command()
def synthesize() -> None:
    """Phase 3: Generate daily synthesis report."""
    from news_pipeline.synthesizer import synthesize as run_synthesize
    from news_pipeline.report import save_report
    from news_pipeline.db import get_connection, init_db, get_daily_report, insert_daily_report
    from news_pipeline.models import DailyGlobalReport

    import json

    settings = get_settings()
    console.print("[bold]Phase 3: Daily Synthesis[/bold]\n")
    stats = run_synthesize(settings)

    if stats["articles_processed"] > 0:
        # Fetch the report from DB and generate markdown file
        conn = get_connection(settings)
        init_db(conn)
        row = get_daily_report(conn, date.today())
        if row:
            report = DailyGlobalReport(
                report_date=date.today(),
                major_themes=json.loads(row["major_themes"]),
                bias_analysis=row["bias_analysis"],
                source_map=json.loads(row["source_map"]),
            )
            path = save_report(report)
            console.print(f"[green]Report saved to:[/green] {path}")

            # Update the DB with the rendered markdown
            from news_pipeline.report import render_report

            rendered = render_report(report)
            conn.execute(
                "UPDATE daily_reports SET report_markdown = ? WHERE report_date = ?",
                (rendered, date.today().isoformat()),
            )
            conn.commit()
        conn.close()

    console.print(f"\n[green]Synthesis complete:[/green] {stats}")


@app.command()
def run() -> None:
    """Run all 3 phases sequentially."""
    console.print("[bold cyan]═══ News Pipeline — Full Run ═══[/bold cyan]\n")
    crawl()
    console.print()
    extract()
    console.print()
    synthesize()
    console.print("\n[bold green]═══ All phases complete ═══[/bold green]")


@app.command()
def status() -> None:
    """Show today's pipeline status."""
    from news_pipeline.db import get_connection, init_db, get_pipeline_status
    from news_pipeline.report import render_status_table

    settings = get_settings()
    conn = get_connection(settings)
    init_db(conn)
    stats = get_pipeline_status(conn, date.today())
    conn.close()

    console.print(render_status_table(stats))


@app.command()
def retry() -> None:
    """Reset all failed articles to pending so they can be re-extracted."""
    from news_pipeline.db import get_connection, init_db

    settings = get_settings()
    conn = get_connection(settings)
    init_db(conn)
    cursor = conn.execute(
        "UPDATE raw_articles SET status = 'pending' WHERE status = 'failed' AND crawl_date = ?",
        (date.today().isoformat(),),
    )
    conn.commit()
    count = cursor.rowcount
    conn.close()

    if count:
        console.print(f"[green]Reset {count} failed article(s) to pending.[/green]")
    else:
        console.print("[yellow]No failed articles to reset.[/yellow]")


if __name__ == "__main__":
    app()
