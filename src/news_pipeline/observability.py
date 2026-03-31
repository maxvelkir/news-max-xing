"""Optional Logfire observability layer."""

from __future__ import annotations

import contextlib
from typing import Any

from news_pipeline.config import Settings


_initialized = False


def init_logfire(settings: Settings) -> None:
    """Initialize Logfire if a token is configured."""
    global _initialized
    if not settings.logfire_enabled:
        return
    try:
        import logfire
        logfire.configure(token=settings.logfire_token)
        _initialized = True
    except Exception:
        pass


def log_info(message: str, **kwargs: Any) -> None:
    """Log an info-level message."""
    if not _initialized:
        return
    import logfire
    logfire.info(message, **kwargs)


def log_error(message: str, **kwargs: Any) -> None:
    """Log an error-level message."""
    if not _initialized:
        return
    import logfire
    logfire.error(message, **kwargs)


def log_crawl_result(url: str, success: bool, status_code: int | None = None, error: str | None = None) -> None:
    """Log a crawl attempt."""
    if not _initialized:
        return
    import logfire
    if success:
        logfire.info("crawl_success", url=url)
    else:
        logfire.error("crawl_failure", url=url, status_code=status_code, error=error)


def log_extraction_result(article_id: int, success: bool, bias_label: str | None = None, error: str | None = None) -> None:
    """Log an extraction result."""
    if not _initialized:
        return
    import logfire
    if success:
        logfire.info("extraction_success", article_id=article_id, bias_label=bias_label)
    else:
        logfire.error("extraction_failure", article_id=article_id, error=error)
