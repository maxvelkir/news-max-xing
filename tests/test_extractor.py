"""Tests for the extractor module — mocked LLM calls."""

from __future__ import annotations

import sqlite3
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from news_pipeline.db import init_db, insert_raw_article, get_connection
from news_pipeline.config import Settings
from news_pipeline.models import BiasLabel, StoryDetail


@pytest.fixture
def db_conn(tmp_path):
    """In-memory DB with schema initialised."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    init_db(conn)
    return conn


@pytest.fixture
def sample_story():
    return StoryDetail(
        original_language="en",
        translated_title="Test Headline",
        core_facts=["Fact 1", "Fact 2", "Fact 3"],
        bias_label=BiasLabel.CENTER,
        bias_justification="Dry factual reporting with balanced sources.",
    )


def _insert_pending(conn, url="https://example.com/article"):
    """Insert a pending raw article and return its id."""
    return insert_raw_article(
        conn,
        url=url,
        crawl_date=date.today(),
        raw_markdown="Some article content here with enough words.",
    )


class TestExtractSingle:
    @pytest.mark.asyncio
    async def test_returns_story_detail(self, sample_story):
        from news_pipeline.extractor import extract_single

        mock_agent = AsyncMock()
        mock_result = MagicMock()
        mock_result.output = sample_story
        mock_agent.run.return_value = mock_result

        detail = await extract_single(mock_agent, "some markdown", "https://example.com")
        assert isinstance(detail, StoryDetail)
        assert detail.bias_label == BiasLabel.CENTER
        mock_agent.run.assert_called_once()

    @pytest.mark.asyncio
    async def test_truncates_long_markdown(self, sample_story):
        from news_pipeline.extractor import extract_single

        mock_agent = AsyncMock()
        mock_result = MagicMock()
        mock_result.output = sample_story
        mock_agent.run.return_value = mock_result

        long_md = "word " * 10000  # 50k chars
        await extract_single(mock_agent, long_md, "https://example.com")
        call_args = mock_agent.run.call_args[0][0]
        # Prompt should be truncated (article content capped at 8000 chars)
        assert len(call_args) < len(long_md)


class TestRunExtractor:
    @pytest.mark.asyncio
    async def test_processes_pending_article(self, db_conn, sample_story):
        from news_pipeline.extractor import run_extractor

        _insert_pending(db_conn)

        settings = MagicMock(spec=Settings)
        settings.ollama_model = "test-model"
        settings.ollama_base_url = "http://localhost:11434/v1"
        settings.llm_concurrency = 1

        mock_result = MagicMock()
        mock_result.output = sample_story

        with (
            patch("news_pipeline.extractor.get_connection", return_value=db_conn),
            patch("news_pipeline.extractor.init_db"),
            patch("news_pipeline.extractor.init_logfire"),
            patch("news_pipeline.extractor.log_extraction_result"),
            patch("news_pipeline.extractor.create_extractor_agent") as mock_create,
        ):
            mock_agent = AsyncMock()
            mock_agent.run.return_value = mock_result
            mock_create.return_value = mock_agent

            stats = await run_extractor(settings)

        assert stats["processed"] == 1
        assert stats["failed"] == 0

    @pytest.mark.asyncio
    async def test_handles_generic_exception(self, db_conn):
        from news_pipeline.extractor import run_extractor

        _insert_pending(db_conn)

        settings = MagicMock(spec=Settings)
        settings.ollama_model = "test-model"
        settings.ollama_base_url = "http://localhost:11434/v1"
        settings.llm_concurrency = 1

        # Wrap connection so run_extractor's close() is a no-op
        wrapper = MagicMock(wraps=db_conn)
        wrapper.close = MagicMock()

        with (
            patch("news_pipeline.extractor.get_connection", return_value=wrapper),
            patch("news_pipeline.extractor.init_db"),
            patch("news_pipeline.extractor.init_logfire"),
            patch("news_pipeline.extractor.log_extraction_result"),
            patch("news_pipeline.extractor.create_extractor_agent") as mock_create,
        ):
            mock_agent = AsyncMock()
            mock_agent.run.side_effect = RuntimeError("Connection refused")
            mock_create.return_value = mock_agent

            stats = await run_extractor(settings)

        assert stats["failed"] == 1
        assert stats["processed"] == 0

        # Check fail_reason was stored
        row = db_conn.execute(
            "SELECT fail_reason FROM raw_articles WHERE status = 'failed'"
        ).fetchone()
        assert row is not None
        assert "Connection refused" in row["fail_reason"]

    @pytest.mark.asyncio
    async def test_no_pending_returns_zeros(self, db_conn):
        from news_pipeline.extractor import run_extractor

        settings = MagicMock(spec=Settings)
        settings.llm_concurrency = 1
        settings.ollama_model = "test-model"

        with (
            patch("news_pipeline.extractor.get_connection", return_value=db_conn),
            patch("news_pipeline.extractor.init_db"),
            patch("news_pipeline.extractor.init_logfire"),
            patch("news_pipeline.extractor.create_extractor_agent"),
        ):
            stats = await run_extractor(settings)

        assert stats == {"total": 0, "processed": 0, "failed": 0}
