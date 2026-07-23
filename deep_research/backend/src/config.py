"""Configuration loading for the deep-research backend."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator


BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env", override=False)


class SearchAPI(str, Enum):
    """Search backends supported by HelloAgents' SearchTool."""

    HYBRID = "hybrid"
    TAVILY = "tavily"
    SERPAPI = "serpapi"


class Configuration(BaseModel):
    """Runtime options for the deep-research assistant."""

    model_config = ConfigDict(extra="ignore")

    app_name: str = "HelloAgents Deep Researcher"
    app_version: str = "1.0.0"
    debug: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_web_research_loops: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of planned research tasks to execute",
    )
    local_llm: str = Field(default="llama3.2", min_length=1)
    llm_provider: str = Field(default="ollama", min_length=1)
    search_api: SearchAPI = SearchAPI.HYBRID
    enable_notes: bool = True
    notes_workspace: str = "./notes"
    fetch_full_page: bool = False
    search_cache_dir: str = "./cache/search"
    search_cache_ttl_seconds: int = Field(default=3600, ge=0, le=604800)
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173"
    )
    ollama_base_url: str = "http://localhost:11434"
    lmstudio_base_url: str = "http://localhost:1234/v1"
    strip_thinking_tokens: bool = True
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_model_id: str | None = None

    @field_validator("llm_provider")
    @classmethod
    def normalize_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("LLM_PROVIDER 不能为空")
        return value

    @classmethod
    def from_env(cls, overrides: dict[str, Any] | None = None) -> "Configuration":
        """Build a configuration from the backend .env, process env, and overrides."""

        raw_values: dict[str, Any] = {}
        for field_name in cls.model_fields:
            value = os.getenv(field_name.upper())
            if value is not None:
                raw_values[field_name] = value

        if overrides:
            raw_values.update(
                {key: value for key, value in overrides.items() if value is not None}
            )

        return cls(**raw_values)

    def sanitized_ollama_url(self) -> str:
        """Return an Ollama OpenAI-compatible endpoint."""

        base = self.ollama_base_url.rstrip("/")
        return base if base.endswith("/v1") else f"{base}/v1"

    def resolved_model(self) -> str | None:
        """Resolve a model without applying a local default to cloud providers."""

        if self.llm_model_id:
            return self.llm_model_id
        if self.llm_provider in {"ollama", "lmstudio", "local", "vllm"}:
            return self.local_llm
        return None

    def resolved_notes_workspace(self) -> Path:
        return self._resolve_backend_path(self.notes_workspace)

    def resolved_search_cache_dir(self) -> Path:
        return self._resolve_backend_path(self.search_cache_dir)

    def get_cors_origins(self) -> list[str]:
        origins = [item.strip() for item in self.cors_origins.split(",")]
        return [item for item in origins if item]

    @staticmethod
    def _resolve_backend_path(value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return path.resolve()
