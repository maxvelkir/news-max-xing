"""Application configuration via pydantic-settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Ollama
    ollama_model: str = "qwen3:8b"
    ollama_base_url: str = "http://localhost:11434/v1"

    # Crawler
    crawl_concurrency: int = 2
    crawl_delay_min: float = 2.0
    crawl_delay_max: float = 5.0
    crawl_max_articles: int = 5  # Max article links to follow per source
    crawl_max_sources: int = 0   # Max sources to crawl (0 = all)

    # Extractor
    llm_concurrency: int = 1  # Number of parallel LLM workers (extract + synthesize batches)

    # Database
    db_path: Path = Path("./data/news.db")

    # Synthesizer batching
    batch_threshold: int = 15
    batch_size: int = 10

    # Logfire (optional)
    logfire_token: str = ""

    # Sources file
    sources_file: Path = Path("sources.txt")

    @property
    def logfire_enabled(self) -> bool:
        return bool(self.logfire_token)


def get_settings() -> Settings:
    return Settings()
