# News Pipeline

Local-first news aggregation and bias analysis pipeline.

Crawls international news sources, extracts structured data with bias analysis via local LLM (Ollama), and generates daily synthesis reports.

## Quick Start

```bash
cp .env.example .env
# Edit .env with your Ollama model preference
news-pipeline crawl        # Phase 1: Crawl sources
news-pipeline extract      # Phase 2: Extract & analyze
news-pipeline synthesize   # Phase 3: Daily report
news-pipeline run          # All phases
news-pipeline status       # Pipeline status
```
