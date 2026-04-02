# News Pipeline

Local-first news aggregation and bias analysis pipeline.

Crawls international news sources, extracts structured data with bias analysis via local LLM (Ollama), and generates daily synthesis reports.

## Prerequisites

1. **Ollama** must be installed and running:
   ```bash
   ollama serve
   ```
   For parallel LLM inference (recommended when `LLM_CONCURRENCY` > 1):
   ```bash
   OLLAMA_NUM_PARALLEL=2 ollama serve
   ```
2. Pull the model you want to use (must support tool calling; default is `qwen3:8b`):
   ```bash
   ollama pull qwen3:8b
   ```

## Quick Start

```bash
uv sync                    # Install dependencies & project
cp .env.example .env       # Create local config
# Edit .env with your Ollama model preference

uv run news-pipeline crawl        # Phase 1: Crawl sources
uv run news-pipeline extract      # Phase 2: Extract & analyze
uv run news-pipeline synthesize   # Phase 3: Daily report
uv run news-pipeline run          # All phases
uv run news-pipeline status       # Pipeline status
uv run news-pipeline retry        # Reset failed articles for re-extraction
```

## Running Tests

```bash
uv run pytest              # Run all tests
uv run pytest -v           # Verbose output
uv run pytest tests/test_crawler.py  # Run a specific test file
```

## Configuration

All settings are configured via environment variables (or `.env` file):

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:8b` | Ollama model to use (must support tool calling) |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama API endpoint |
| `CRAWL_MAX_ARTICLES` | `5` | Max article links to follow per source |
| `CRAWL_MAX_SOURCES` | `0` | Max sources to crawl (0 = all). Also overridable via `--limit` / `-n` |
| `LLM_CONCURRENCY` | `1` | Number of parallel LLM workers (extract + synthesize) |
| `SOURCES_FILE` | `sources.txt` | Path to newline-separated source URLs |
| `DB_PATH` | `data/news.db` | SQLite database path |
| `LOGFIRE_TOKEN` | *(empty)* | Optional Logfire token for observability |

> **M1 Pro tip:** Crawl and extract run in parallel via `news-pipeline run`. To benefit from `LLM_CONCURRENCY` > 1, you must also start Ollama with `OLLAMA_NUM_PARALLEL=2` (or higher). By default Ollama serializes requests regardless of how many your app sends. Each parallel slot uses extra memory for the KV cache (~2-4 GB depending on model/context), so monitor RAM usage when increasing.
