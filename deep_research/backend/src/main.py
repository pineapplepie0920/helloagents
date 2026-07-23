"""FastAPI entrypoint for the deep-research service."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, Iterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from loguru import logger
from pydantic import BaseModel, Field, field_validator

from .agent import DeepResearchAgent
from .config import Configuration, SearchAPI
from .models import TodoItem
from .services.search import SearchError


class ResearchRequest(BaseModel):
    """Payload for triggering a research run."""

    topic: str = Field(..., min_length=1, max_length=2000)
    search_api: SearchAPI | None = None

    @field_validator("topic")
    @classmethod
    def normalize_topic(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("研究主题不能为空")
        return value


class ResearchResponse(BaseModel):
    """HTTP response containing the report and completed task details."""

    report_markdown: str
    todo_items: list[TodoItem] = Field(default_factory=list)


def _build_config(
    payload: ResearchRequest,
    base_config: Configuration | None = None,
) -> Configuration:
    config = base_config or Configuration.from_env()
    overrides: dict[str, Any] = {}
    if payload.search_api is not None:
        overrides["search_api"] = payload.search_api
    return config.model_copy(update=overrides)


def create_app(base_config: Configuration | None = None) -> FastAPI:
    startup_config = base_config or Configuration.from_env()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(
            "DeepResearch configuration loaded: provider={} model={} "
            "search_api={} max_tasks={} notes={}",
            startup_config.llm_provider,
            startup_config.resolved_model() or "provider-default",
            startup_config.search_api.value,
            startup_config.max_web_research_loops,
            startup_config.enable_notes,
        )
        yield

    app = FastAPI(
        title=startup_config.app_name,
        version=startup_config.app_version,
        debug=startup_config.debug,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=startup_config.get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.get("/healthz")
    def health_check() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/research", response_model=ResearchResponse)
    def run_research(payload: ResearchRequest) -> ResearchResponse:
        try:
            agent = DeepResearchAgent(
                config=_build_config(payload, startup_config)
            )
        except Exception as exc:
            logger.error("初始化研究服务失败：{}", type(exc).__name__)
            raise HTTPException(
                status_code=503,
                detail="Research service is not configured",
            ) from exc

        try:
            result = agent.run(payload.topic)
        except SearchError as exc:
            logger.warning("研究搜索失败：{}", exc)
            raise HTTPException(
                status_code=502,
                detail="Search backend failed",
            ) from exc
        except Exception as exc:
            logger.exception("Research failed")
            raise HTTPException(status_code=500, detail="Research failed") from exc

        return ResearchResponse(
            report_markdown=result.report_markdown,
            todo_items=result.todo_items,
        )

    @app.post("/research/stream")
    def stream_research(payload: ResearchRequest) -> StreamingResponse:
        try:
            agent = DeepResearchAgent(
                config=_build_config(payload, startup_config)
            )
        except Exception as exc:
            logger.error("初始化研究服务失败：{}", type(exc).__name__)
            raise HTTPException(
                status_code=503,
                detail="Research service is not configured",
            ) from exc

        def event_iterator() -> Iterator[str]:
            try:
                for event in agent.run_stream(payload.topic):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            except Exception:
                logger.exception("Streaming research failed")
                error_payload = {"type": "error", "detail": "Research failed"}
                yield f"data: {json.dumps(error_payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_iterator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    runtime_config = Configuration.from_env()
    uvicorn.run(
        "deep_research.backend.src.main:app",
        host=runtime_config.host,
        port=runtime_config.port,
        reload=runtime_config.debug,
        log_level="debug" if runtime_config.debug else "info",
    )
