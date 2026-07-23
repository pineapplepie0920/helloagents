"""Structured web search with bounded, atomic caching."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from loguru import logger

from hello_agents.tools.builtin.search import SearchTool

from ..config import Configuration


class SearchError(RuntimeError):
    """Raised when a research task cannot obtain trustworthy sources."""


class SearchService:
    def __init__(self, config: Configuration):
        self.config = config
        self.search_tool = SearchTool(backend=config.search_api.value)
        available = getattr(self.search_tool, "available_backends", None)
        if isinstance(available, list):
            if config.search_api.value == "hybrid" and not available:
                raise SearchError(
                    "没有可用的搜索源，请配置 TAVILY_API_KEY 或 SERPAPI_API_KEY"
                )
            if (
                config.search_api.value != "hybrid"
                and config.search_api.value not in available
            ):
                raise SearchError(f"搜索后端 {config.search_api.value} 未配置")
        self.cache_dir = config.resolved_search_cache_dir()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def search(
        self,
        query: str,
        max_results: int = 5,
        use_cache: bool = True,
    ) -> list[dict[str, str]]:
        query = query.strip()
        if not query:
            raise ValueError("搜索查询不能为空")
        if not 1 <= max_results <= 10:
            raise ValueError("max_results 必须在 1 到 10 之间")

        cache_file = self.cache_dir / f"{self._generate_cache_key(query, max_results)}.json"
        cache_enabled = use_cache and self.config.search_cache_ttl_seconds > 0
        if cache_enabled:
            cached = self._read_cache(cache_file)
            if cached is not None:
                logger.info("从缓存读取搜索结果：{}", query)
                return cached

        results = self._execute_search(query, max_results)
        if cache_enabled:
            self._write_cache(cache_file, results)
        return results

    def _generate_cache_key(self, query: str, max_results: int) -> str:
        content = "|".join(
            [
                query,
                str(max_results),
                self.config.search_api.value,
                str(self.config.fetch_full_page),
            ]
        )
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def _execute_search(
        self,
        query: str,
        max_results: int = 5,
    ) -> list[dict[str, str]]:
        response = self.search_tool.run(
            {
                "input": query,
                "backend": self.config.search_api.value,
                "mode": "structured",
                "max_results": max_results,
                "fetch_full_page": self.config.fetch_full_page,
            }
        )
        if not isinstance(response, dict):
            raise SearchError("搜索工具返回了非结构化结果")
        if response.get("error"):
            raise SearchError(str(response["error"]))

        raw_results = response.get("results")
        if not isinstance(raw_results, list):
            raise SearchError("搜索工具返回的数据格式无效")
        results = self._normalize_sources(raw_results)
        if not results:
            raise SearchError(f"查询「{query}」没有找到包含 URL 的有效来源")

        logger.info("搜索成功：{}，返回{}个结果", query, len(results))
        return results

    def _normalize_sources(self, sources: list[Any]) -> list[dict[str, str]]:
        seen_urls = set()
        normalized = []
        for source in sources:
            if not isinstance(source, dict):
                continue
            url = str(source.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            snippet = str(source.get("snippet") or "")
            max_chars = 8000
            if len(snippet) > max_chars:
                snippet = f"{snippet[:max_chars]}..."
            normalized.append(
                {
                    "title": str(source.get("title") or url),
                    "url": url,
                    "snippet": snippet,
                }
            )
        return normalized

    def _read_cache(self, path: Path) -> list[dict[str, str]] | None:
        try:
            age = time.time() - path.stat().st_mtime
            if age > self.config.search_cache_ttl_seconds:
                return None
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, list):
                return None
            normalized = self._normalize_sources(payload)
            return normalized or None
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("忽略损坏的搜索缓存 {}：{}", path.name, type(exc).__name__)
            return None

    def _write_cache(self, path: Path, results: list[dict[str, str]]) -> None:
        temporary_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=f".{path.name}.",
                delete=False,
            ) as handle:
                temporary_path = handle.name
                json.dump(results, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        finally:
            if temporary_path:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass
