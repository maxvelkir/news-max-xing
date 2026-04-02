"""Tests for the database layer."""

from __future__ import annotations

import sqlite3
from datetime import date

import pytest

from news_pipeline.db import (
    get_pending_articles,
    get_processed_articles_by_ids,
    init_db,
    insert_daily_report,
    insert_processed_article,
    insert_raw_article,
    get_daily_report,
    get_pipeline_status,
    get_processed_articles_for_date,
    update_article_status,
)

TEST_DATE = date(2026, 3, 31)


@pytest.fixture()
def conn():
    """Provide an in-memory SQLite connection with schema initialised."""
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    init_db(connection)
    yield connection
    connection.close()


# ------------------------------------------------------------------
# init_db
# ------------------------------------------------------------------

def test_init_db_creates_tables(conn: sqlite3.Connection):
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    table_names = {row["name"] for row in tables}
    assert "raw_articles" in table_names
    assert "processed_articles" in table_names
    assert "daily_reports" in table_names


# ------------------------------------------------------------------
# raw_articles
# ------------------------------------------------------------------

def test_insert_and_get_pending_articles(conn: sqlite3.Connection):
    row_id = insert_raw_article(conn, "https://example.com/1", TEST_DATE, "# Hello", {"title": "Hello"})
    assert row_id > 0

    pending = get_pending_articles(conn, TEST_DATE)
    assert len(pending) == 1
    assert pending[0]["url"] == "https://example.com/1"
    assert pending[0]["status"] == "pending"


def test_update_article_status(conn: sqlite3.Connection):
    row_id = insert_raw_article(conn, "https://example.com/status", TEST_DATE, "body")
    update_article_status(conn, row_id, "done")

    pending = get_pending_articles(conn, TEST_DATE)
    assert len(pending) == 0

    row = conn.execute("SELECT status FROM raw_articles WHERE id = ?", (row_id,)).fetchone()
    assert row["status"] == "done"


def test_update_article_status_with_fail_reason(conn: sqlite3.Connection):
    row_id = insert_raw_article(conn, "https://example.com/fail", TEST_DATE, "body")
    update_article_status(conn, row_id, "failed", fail_reason="Model returned invalid JSON")

    row = conn.execute(
        "SELECT status, fail_reason FROM raw_articles WHERE id = ?", (row_id,)
    ).fetchone()
    assert row["status"] == "failed"
    assert row["fail_reason"] == "Model returned invalid JSON"


def test_update_article_status_clears_fail_reason(conn: sqlite3.Connection):
    """When resetting to pending, fail_reason should be cleared."""
    row_id = insert_raw_article(conn, "https://example.com/reset", TEST_DATE, "body")
    update_article_status(conn, row_id, "failed", fail_reason="some error")
    update_article_status(conn, row_id, "pending")

    row = conn.execute(
        "SELECT status, fail_reason FROM raw_articles WHERE id = ?", (row_id,)
    ).fetchone()
    assert row["status"] == "pending"
    assert row["fail_reason"] is None


def test_unique_constraint_url_crawl_date(conn: sqlite3.Connection):
    insert_raw_article(conn, "https://example.com/dup", TEST_DATE, "first")
    # INSERT OR IGNORE should silently skip the duplicate — only 1 row kept
    insert_raw_article(conn, "https://example.com/dup", TEST_DATE, "second")

    rows = conn.execute("SELECT * FROM raw_articles WHERE url = ?", ("https://example.com/dup",)).fetchall()
    assert len(rows) == 1
    assert rows[0]["raw_markdown"] == "first"


# ------------------------------------------------------------------
# processed_articles
# ------------------------------------------------------------------

def test_insert_and_get_processed_articles(conn: sqlite3.Connection):
    raw_id = insert_raw_article(conn, "https://example.com/proc", TEST_DATE, "md")
    proc_id = insert_processed_article(
        conn,
        raw_article_id=raw_id,
        original_language="fr",
        translated_title="Test Title",
        core_facts=["fact1", "fact2"],
        bias_label="Center",
        bias_justification="Balanced coverage.",
    )
    assert proc_id > 0

    articles = get_processed_articles_for_date(conn, TEST_DATE)
    assert len(articles) == 1
    assert articles[0]["translated_title"] == "Test Title"
    assert articles[0]["source_url"] == "https://example.com/proc"


def test_get_processed_articles_by_ids(conn: sqlite3.Connection):
    raw_id = insert_raw_article(conn, "https://example.com/byid", TEST_DATE, "md")
    proc_id = insert_processed_article(
        conn, raw_article_id=raw_id, original_language="en",
        translated_title="By ID", core_facts=["f"], bias_label="Center",
        bias_justification="ok",
    )

    results = get_processed_articles_by_ids(conn, [proc_id])
    assert len(results) == 1
    assert results[0]["translated_title"] == "By ID"
    assert results[0]["source_url"] == "https://example.com/byid"

    # Empty list returns empty
    assert get_processed_articles_by_ids(conn, []) == []

    # Non-existent ID returns empty
    assert get_processed_articles_by_ids(conn, [9999]) == []


# ------------------------------------------------------------------
# daily_reports
# ------------------------------------------------------------------

def test_insert_and_get_daily_report(conn: sqlite3.Connection):
    insert_daily_report(
        conn,
        report_date=TEST_DATE,
        major_themes='["theme1"]',
        bias_analysis="all balanced",
        source_map='{}',
        report_markdown="# Report",
    )

    report = get_daily_report(conn, TEST_DATE)
    assert report is not None
    assert report["report_markdown"] == "# Report"
    assert report["bias_analysis"] == "all balanced"


def test_get_daily_report_returns_none_when_missing(conn: sqlite3.Connection):
    report = get_daily_report(conn, date(2099, 1, 1))
    assert report is None


# ------------------------------------------------------------------
# pipeline status
# ------------------------------------------------------------------

def test_get_pipeline_status(conn: sqlite3.Connection):
    # Insert 3 raw articles: 2 pending, 1 done
    id1 = insert_raw_article(conn, "https://a.com/1", TEST_DATE, "a")
    id2 = insert_raw_article(conn, "https://a.com/2", TEST_DATE, "b")
    id3 = insert_raw_article(conn, "https://a.com/3", TEST_DATE, "c")

    update_article_status(conn, id3, "done")

    # Insert 1 processed article
    insert_processed_article(conn, id3, "en", "Title", ["f"], "Center", "ok")

    status = get_pipeline_status(conn, TEST_DATE)
    assert status["date"] == TEST_DATE.isoformat()
    assert status["raw_articles"]["pending"] == 2
    assert status["raw_articles"]["done"] == 1
    assert status["processed_count"] == 1
    assert status["report_generated"] is False
