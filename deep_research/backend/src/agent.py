"""Orchestration for planning, researching, summarizing, and reporting."""

from __future__ import annotations

import re
from collections.abc import Generator, Iterator
from typing import Any

from loguru import logger

from hello_agents.core.llm import HelloAgentsLLM

from .config import Configuration
from .models import ResearchResult, SummaryState
from .services.notice import NoticeService
from .services.planner import PlanningService
from .services.reporter import ReportingService
from .services.search import SearchService
from .services.summarizer import SummarizationService


ResearchEvent = dict[str, Any]


class DeepResearchAgent:
    def __init__(
        self,
        config: Configuration | None = None,
        *,
        llm: HelloAgentsLLM | None = None,
    ):
        self.config = config or Configuration.from_env()
        research_llm = llm or self._build_llm(self.config)
        self.planner = PlanningService(llm=research_llm)
        self.summarizer = SummarizationService(llm=research_llm)
        self.reporter = ReportingService(llm=research_llm)
        self.search_service = SearchService(config=self.config)
        self.notice_service = (
            NoticeService(str(self.config.resolved_notes_workspace()))
            if self.config.enable_notes
            else None
        )

    def run(self, research_topic: str) -> ResearchResult:
        """Run research synchronously and return a structured result."""

        workflow = self._run_workflow(research_topic)
        while True:
            try:
                next(workflow)
            except StopIteration as completed:
                return completed.value

    def run_stream(self, research_topic: str) -> Iterator[ResearchEvent]:
        """Yield progress events and finish with a serializable result event."""

        workflow = self._run_workflow(research_topic)
        while True:
            try:
                yield next(workflow)
            except StopIteration as completed:
                result: ResearchResult = completed.value
                yield {
                    "type": "complete",
                    "result": result.model_dump(mode="json"),
                }
                return

    def _run_workflow(
        self,
        research_topic: str,
    ) -> Generator[ResearchEvent, None, ResearchResult]:
        topic = research_topic.strip()
        if not topic:
            raise ValueError("研究主题不能为空")

        yield {"type": "status", "message": "正在规划研究任务..."}
        todo_list = self.planner.plan_todo_list(
            SummaryState(research_topic=topic)
        )[: self.config.max_web_research_loops]
        yield {
            "type": "tasks",
            "tasks": [item.model_dump(mode="json") for item in todo_list],
        }

        task_summaries = []
        for task in todo_list:
            task.status = "in_progress"
            yield {
                "type": "task_started",
                "task": task.model_dump(mode="json"),
                "message": f"开始执行子任务：{task.title}",
            }

            try:
                yield {
                    "type": "operation",
                    "phase": "search",
                    "task_id": task.id,
                    "message": f"正在搜索：{task.query}",
                }
                search_results = self.search_service.search(task.query)
                yield {
                    "type": "operation",
                    "phase": "search",
                    "task_id": task.id,
                    "message": f"搜索完成，获得 {len(search_results)} 个有效来源",
                }

                yield {
                    "type": "operation",
                    "phase": "summarize",
                    "task_id": task.id,
                    "message": f"正在总结来源：{task.title}",
                }
                summary = self._clean_model_output(
                    self.summarizer.summarize_task(task, search_results)
                )

                task.summary = summary
                task.sources_summary = [
                    {
                        "title": str(source.get("title", "")),
                        "url": str(source.get("url", "")),
                    }
                    for source in search_results
                ]
                task.status = "completed"
                task_summaries.append((task, summary))
            except Exception:
                task.status = "failed"
                yield {
                    "type": "task_failed",
                    "task": task.model_dump(mode="json"),
                    "message": f"子任务失败：{task.title}",
                }
                raise

            if self.notice_service is not None:
                try:
                    yield {
                        "type": "operation",
                        "phase": "note",
                        "task_id": task.id,
                        "message": f"正在保存研究笔记：{task.title}",
                    }
                    task.note_id, task.note_path = self.notice_service.save_task_summary(
                        task,
                        search_results,
                        summary,
                    )
                    yield {
                        "type": "operation",
                        "phase": "note",
                        "task_id": task.id,
                        "message": f"研究笔记已保存：{task.title}",
                    }
                except Exception as exc:  # Notes must not discard completed research.
                    logger.warning("保存研究笔记失败：{}", type(exc).__name__)
                    yield {
                        "type": "operation",
                        "phase": "note",
                        "level": "warning",
                        "task_id": task.id,
                        "message": f"研究笔记保存失败，但不影响报告：{task.title}",
                    }

            yield {
                "type": "task_completed",
                "task": task.model_dump(mode="json"),
            }

        yield {
            "type": "operation",
            "phase": "report",
            "message": "正在整合所有子任务并生成最终报告",
        }
        report = self._clean_model_output(
            self.reporter.generate_report(topic, task_summaries)
        )
        yield {"type": "report", "content": report}

        return ResearchResult(report_markdown=report, todo_items=todo_list)

    def _clean_model_output(self, value: str) -> str:
        if not self.config.strip_thinking_tokens:
            return value
        return re.sub(r"<think>.*?</think>", "", value, flags=re.DOTALL).strip()

    @staticmethod
    def _build_llm(config: Configuration) -> HelloAgentsLLM:
        provider = config.llm_provider
        base_url = config.llm_base_url

        if provider == "ollama":
            base_url = config.sanitized_ollama_url()
        elif provider == "lmstudio":
            provider = "local"
            base_url = config.lmstudio_base_url
        elif provider == "custom":
            provider = "auto"

        return HelloAgentsLLM(
            model=config.resolved_model(),
            api_key=config.llm_api_key,
            base_url=base_url,
            provider=provider,
        )
