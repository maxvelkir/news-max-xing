# News Pipeline

Local-first news aggregation and bias analysis pipeline.

Crawls international news sources, extracts structured data with bias analysis via local LLM (Ollama), and generates daily synthesis reports.

## Prerequisites

1. **Ollama** must be installed and running:
   ```bash
   ollama serve
   ```
2. Pull the model you want to use (must match `OLLAMA_MODEL` in `.env`):
   ```bash
   ollama pull llama3.1:8b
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
```
