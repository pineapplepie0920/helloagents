"""Search tool with text and structured result modes."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from hello_agents.tools.base import Tool, ToolParameter


class SearchTool(Tool):
    """Search Tavily or SerpAPI, with hybrid fallback support."""

    SUPPORTED_BACKENDS = {"hybrid", "tavily", "serpapi"}

    def __init__(
        self,
        backend: str = "hybrid",
        tavily_key: Optional[str] = None,
        serpapi_key: Optional[str] = None,
    ):
        super().__init__(
            tool_name="search",
            description="一个智能网页搜索引擎，支持 Tavily、SerpAPI 和混合模式。",
        )
        self.backend = backend if backend in self.SUPPORTED_BACKENDS else "hybrid"
        self.tavily_key = tavily_key or os.getenv("TAVILY_API_KEY")
        self.serpapi_key = serpapi_key or os.getenv("SERPAPI_API_KEY")
        self.available_backends: list[str] = []
        self._setup_backends()

    def _setup_backends(self) -> None:
        if self.tavily_key:
            try:
                from tavily import TavilyClient

                self.tavily_client = TavilyClient(api_key=self.tavily_key)
                self.available_backends.append("tavily")
                print("✅ Tavily搜索源已启用")
            except ImportError:
                print("⚠️ 已配置 TAVILY_API_KEY，但未安装 tavily-python")

        if self.serpapi_key:
            try:
                import serpapi  # noqa: F401

                self.available_backends.append("serpapi")
                print("✅ SerpApi搜索源已启用")
            except ImportError:
                print("⚠️ 已配置 SERPAPI_API_KEY，但未安装 google-search-results")

        if self.backend == "hybrid" and not self.available_backends:
            print("⚠️ 没有可用的搜索后端，请配置API密钥")
        elif self.backend != "hybrid" and self.backend not in self.available_backends:
            print(f"⚠️ {self.backend} 不可用，请检查API密钥与依赖")

    def run(self, parameters: Dict[str, Any]) -> str | dict[str, Any]:
        if not isinstance(parameters, dict):
            return "错误：搜索参数必须是字典"

        mode = parameters.get("mode", "text")
        structured = mode == "structured"
        query = parameters.get("input", "")
        if not isinstance(query, str):
            return self._error_result("搜索查询必须是字符串", structured)
        query = query.strip()
        if not query:
            return self._error_result("搜索查询不能为空", structured)
        if len(query) > 2000:
            return self._error_result("搜索查询过长（最多 2000 个字符）", structured)

        backend = parameters.get("backend", self.backend)
        if backend not in self.SUPPORTED_BACKENDS:
            return self._error_result(f"不支持的搜索后端: {backend}", structured)

        try:
            max_results = int(parameters.get("max_results", 3))
        except (TypeError, ValueError):
            return self._error_result("max_results 必须是整数", structured)
        if not 1 <= max_results <= 10:
            return self._error_result("max_results 必须在 1 到 10 之间", structured)

        fetch_full_page = bool(parameters.get("fetch_full_page", False))
        print(f"🔍 正在执行搜索: {query}")
        try:
            selected_backend, answer, results = self._execute_search(
                backend,
                query,
                max_results,
                fetch_full_page,
            )
        except Exception as exc:
            message = self._backend_error(backend, exc)
            return self._error_result(message, structured, backend=backend)

        payload = {
            "backend": selected_backend,
            "answer": answer,
            "results": results,
        }
        return payload if structured else self._format_text_results(payload, query)

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="input",
                type="string",
                description="搜索查询关键词",
                required=True,
            )
        ]

    def _execute_search(
        self,
        backend: str,
        query: str,
        max_results: int,
        fetch_full_page: bool,
    ) -> tuple[str, str, list[dict[str, str]]]:
        if backend == "tavily":
            self._require_backend("tavily")
            return self._search_tavily_structured(
                query, max_results, fetch_full_page
            )
        if backend == "serpapi":
            self._require_backend("serpapi")
            return self._search_serpapi_structured(query, max_results)

        errors = []
        for candidate in ("tavily", "serpapi"):
            if candidate not in self.available_backends:
                continue
            try:
                if candidate == "tavily":
                    result = self._search_tavily_structured(
                        query, max_results, fetch_full_page
                    )
                else:
                    result = self._search_serpapi_structured(query, max_results)
                if result[2]:
                    return result
                errors.append(f"{candidate}:empty")
            except Exception as exc:
                errors.append(f"{candidate}:{type(exc).__name__}")

        if errors:
            raise RuntimeError("; ".join(errors))
        raise RuntimeError("没有可用的搜索源，请配置 TAVILY_API_KEY 或 SERPAPI_API_KEY")

    def _search_tavily_structured(
        self,
        query: str,
        max_results: int,
        fetch_full_page: bool,
    ) -> tuple[str, str, list[dict[str, str]]]:
        response = self.tavily_client.search(
            query=query,
            search_depth="advanced" if fetch_full_page else "basic",
            include_answer=True,
            include_raw_content="markdown" if fetch_full_page else False,
            max_results=max_results,
        )
        results = []
        for item in response.get("results", [])[:max_results]:
            results.append(
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("url", "")),
                    "snippet": str(
                        item.get("raw_content")
                        or item.get("content")
                        or ""
                    ),
                }
            )
        return "tavily", str(response.get("answer", "")), results

    def _search_serpapi_structured(
        self,
        query: str,
        max_results: int,
    ) -> tuple[str, str, list[dict[str, str]]]:
        from serpapi import SerpApiClient

        client = SerpApiClient(
            {
                "engine": "google",
                "q": query,
                "key": self.serpapi_key,
                "gl": "cn",
                "hl": "zh-CN",
                "num": max_results,
            }
        )
        response = client.get_dict()
        results = []
        for item in response.get("organic_results", [])[:max_results]:
            results.append(
                {
                    "title": str(item.get("title", "")),
                    "url": str(item.get("link", "")),
                    "snippet": str(item.get("snippet", "")),
                }
            )
        return "serpapi", "", results

    def _require_backend(self, backend: str) -> None:
        if backend not in self.available_backends:
            raise RuntimeError(f"{backend} 未配置或依赖未安装")

    @staticmethod
    def _format_text_results(payload: dict[str, Any], query: str) -> str:
        results = payload["results"]
        if not results:
            return f"对不起，没有找到关于 '{query}' 的信息。"

        parts = []
        answer = payload.get("answer")
        if answer:
            parts.append(f"搜索摘要：{answer}")
        for index, item in enumerate(results, start=1):
            parts.append(
                f"[{index}] {item['title']}\n"
                f"    {item['snippet']}\n"
                f"    来源：{item['url']}"
            )
        return "\n\n".join(parts)

    @staticmethod
    def _error_result(
        message: str,
        structured: bool,
        *,
        backend: str | None = None,
    ) -> str | dict[str, Any]:
        if structured:
            return {"backend": backend, "results": [], "error": message}
        return f"错误：{message}"

    @staticmethod
    def _backend_error(backend: str, error: Exception) -> str:
        """Do not echo SDK errors because request URLs can contain API keys."""

        return f"搜索时发生错误：{backend} 不可用（{type(error).__name__}）"
