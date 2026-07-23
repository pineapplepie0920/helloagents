"""Final report generation."""

from __future__ import annotations

from collections.abc import Callable

from hello_agents.agents.tool_aware_simple_agent import ToolAwareSimpleAgent
from hello_agents.core.llm import HelloAgentsLLM

from ..models import TodoItem
from ..prompts import report_writer_instructions


class ReportingService:
    def __init__(
        self,
        llm: HelloAgentsLLM,
        tool_call_listener: Callable | None = None,
    ):
        self._agent = ToolAwareSimpleAgent(
            name="Report Writer",
            llm=llm,
            system_prompt="你是一个报告撰写专家，只能使用提供的子任务总结。",
            tool_call_listener=tool_call_listener,
        )

    def generate_report(
        self,
        research_topic: str,
        task_summaries: list[tuple[TodoItem, str]],
    ) -> str:
        if not task_summaries:
            raise ValueError("没有可用于生成报告的任务总结")
        prompt = report_writer_instructions.format(
            research_topic=research_topic,
            task_summaries=self._format_summaries(task_summaries),
        )
        return self._agent.run(prompt)

    @staticmethod
    def _format_summaries(task_summaries: list[tuple[TodoItem, str]]) -> str:
        formatted = []
        for index, (task, summary) in enumerate(task_summaries, start=1):
            formatted.append(
                f"## 任务{index}：{task.title}\n"
                f"意图：{task.intent}\n\n"
                f"{summary}\n"
            )
        return "\n".join(formatted)
