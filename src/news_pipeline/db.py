"""SQLite database layer for the news pipeline."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Any

from news_pipeline.config import Settings


def get_connection(settings: Settings) -> sqlite3.Connection:
    """Get a SQLite connection, creating the DB directory if needed."""
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(settings.db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create all tables if they don't exist."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS raw_articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL,
            crawl_date DATE NOT NULL,
            raw_markdown TEXT NOT NULL,
            metadata_json TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            fail_reason TEXT,
            created_at DATETIME NOT NULL DEFAULT (datetime('now')),
            UNIQUE(url, crawl_date)
        );

        CREATE TABLE IF NOT EXISTS processed_articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            raw_article_id INTEGER NOT NULL REFERENCES raw_articles(id),
            original_language TEXT NOT NULL,
            translated_title TEXT NOT NULL,
            core_facts TEXT NOT NULL,
            bias_label TEXT NOT NULL,
            bias_justification TEXT NOT NULL,
            processed_at DATETIME NOT NULL DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS daily_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_date DATE NOT NULL UNIQUE,
            major_themes TEXT NOT NULL,
            bias_analysis TEXT NOT NULL,
            source_map TEXT NOT NULL,
            report_markdown TEXT NOT NULL,
            created_at DATETIME NOT NULL DEFAULT (datetime('now'))
        );

        CREATE INDEX IF NOT EXISTS idx_raw_articles_status
            ON raw_articles(status, crawl_date);

        CREATE INDEX IF NOT EXISTS idx_processed_articles_date
            ON processed_articles(processed_at);
    """)


# --- raw_articles CRUD ---

def insert_raw_article(
    conn: sqlite3.Connection,
    url: str,
    crawl_date: date,
    raw_markdown: str,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Insert a crawled article. Returns the row ID."""
    cursor = conn.execute(
        """INSERT OR IGNORE INTO raw_articles (url, crawl_date, raw_markdown, metadata_json)
           VALUES (?, ?, ?, ?)""",
        (url, crawl_date.isoformat(), raw_markdown, json.dumps(metadata) if metadata else None),
    )
    conn.commit()
    return cursor.lastrowid or 0


def get_pending_articles(conn: sqlite3.Connection, crawl_date: date) -> list[sqlite3.Row]:
    """Get all pending raw articles for a given date."""
    return conn.execute(
        "SELECT * FROM raw_articles WHERE status = 'pending' AND crawl_date = ?",
        (crawl_date.isoformat(),),
    ).fetchall()


def update_article_status(conn: sqlite3.Connection, article_id: int, status: str, fail_reason: str | None = None) -> None:
    """Update the processing status of a raw article."""
    conn.execute(
        "UPDATE raw_articles SET status = ?, fail_reason = ? WHERE id = ?",
        (status, fail_reason, article_id),
    )
    conn.commit()


# --- processed_articles CRUD ---

def insert_processed_article(
    conn: sqlite3.Connection,
    raw_article_id: int,
    original_language: str,
    translated_title: str,
    core_facts: list[str],
    bias_label: str,
    bias_justification: str,
) -> int:
    """Insert a processed article. Returns the row ID."""
    cursor = conn.execute(
        """INSERT INTO processed_articles
           (raw_article_id, original_language, translated_title, core_facts, bias_label, bias_justification)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            raw_article_id,
            original_language,
            translated_title,
            json.dumps(core_facts),
            bias_label,
            bias_justification,
        ),
    )
    conn.commit()
    return cursor.lastrowid or 0


def get_processed_articles_for_date(conn: sqlite3.Connection, target_date: date) -> list[sqlite3.Row]:
    """Get all processed articles whose raw article was crawled on the given date."""
    return conn.execute(
        """SELECT p.*, r.url as source_url
           FROM processed_articles p
           JOIN raw_articles r ON p.raw_article_id = r.id
           WHERE r.crawl_date = ?""",
        (target_date.isoformat(),),
    ).fetchall()


def get_processed_articles_by_ids(conn: sqlite3.Connection, ids: list[int]) -> list[sqlite3.Row]:
    """Get processed articles by their IDs, with source URLs."""
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    return conn.execute(
        f"""SELECT p.*, r.url as source_url
            FROM processed_articles p
            JOIN raw_articles r ON p.raw_article_id = r.id
            WHERE p.id IN ({placeholders})""",
        ids,
    ).fetchall()


# --- daily_reports CRUD ---

def insert_daily_report(
    conn: sqlite3.Connection,
    report_date: date,
    major_themes: str,
    bias_analysis: str,
    source_map: str,
    report_markdown: str,
) -> int:
    """Insert or replace a daily report. Returns the row ID."""
    cursor = conn.execute(
        """INSERT OR REPLACE INTO daily_reports
           (report_date, major_themes, bias_analysis, source_map, report_markdown)
           VALUES (?, ?, ?, ?, ?)""",
        (report_date.isoformat(), major_themes, bias_analysis, source_map, report_markdown),
    )
    conn.commit()
    return cursor.lastrowid or 0


def get_daily_report(conn: sqlite3.Connection, report_date: date) -> sqlite3.Row | None:
    """Get the daily report for a given date."""
    return conn.execute(
        "SELECT * FROM daily_reports WHERE report_date = ?",
        (report_date.isoformat(),),
    ).fetchone()


# --- Stats ---

def get_pipeline_status(conn: sqlite3.Connection, target_date: date) -> dict[str, Any]:
    """Get pipeline status counts for a given date."""
    raw_counts = conn.execute(
        """SELECT status, COUNT(*) as cnt
           FROM raw_articles WHERE crawl_date = ?
           GROUP BY status""",
        (target_date.isoformat(),),
    ).fetchall()

    processed_count = conn.execute(
        """SELECT COUNT(*) FROM processed_articles p
           JOIN raw_articles r ON p.raw_article_id = r.id
           WHERE r.crawl_date = ?""",
        (target_date.isoformat(),),
    ).fetchone()[0]

    report = get_daily_report(conn, target_date)

    return {
        "date": target_date.isoformat(),
        "raw_articles": {row["status"]: row["cnt"] for row in raw_counts},
        "processed_count": processed_count,
        "report_generated": report is not None,
    }
