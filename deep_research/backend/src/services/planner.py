"""Research task planning service."""

from __future__ import annotations

import json
from collections.abc import Callable

from pydantic import BaseModel, Field, ValidationError

from hello_agents.agents.tool_aware_simple_agent import ToolAwareSimpleAgent
from hello_agents.core.llm import HelloAgentsLLM

from ..models import SummaryState, TodoItem
from ..prompts import get_current_date, todo_planner_instructions


class _PlannedTask(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    intent: str = Field(..., min_length=1, max_length=1000)
    query: str = Field(..., min_length=1, max_length=2000)


class PlanningService:
    def __init__(
        self,
        llm: HelloAgentsLLM,
        tool_call_listener: Callable | None = None,
    ):
        self._agent = ToolAwareSimpleAgent(
            name="TODO Planner",
            system_prompt="你是一个研究规划专家。只输出请求的 JSON 数据。",
            llm=llm,
            tool_call_listener=tool_call_listener,
        )

    def plan_todo_list(self, state: SummaryState) -> list[TodoItem]:
        prompt = todo_planner_instructions.format(
            current_date=get_current_date(),
            research_topic=state.research_topic,
        )
        tasks_payload = self._extract_tasks(self._agent.run(prompt))
        if not 3 <= len(tasks_payload) <= 5:
            raise ValueError("规划结果必须包含 3 到 5 个子任务")

        todo_items = []
        for index, payload in enumerate(tasks_payload, start=1):
            try:
                planned = _PlannedTask.model_validate(payload)
            except ValidationError as exc:
                raise ValueError(f"第 {index} 个规划任务格式无效") from exc
            todo_items.append(TodoItem(id=index, **planned.model_dump()))
        return todo_items

    @staticmethod
    def _extract_tasks(response: str) -> list[dict]:
        """Extract the first valid JSON array without greedy regex matching."""

        if not isinstance(response, str) or not response.strip():
            raise ValueError("规划模型返回为空")

        decoder = json.JSONDecoder()
        for start, character in enumerate(response):
            if character != "[":
                continue
            try:
                payload, _ = decoder.raw_decode(response[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(payload, list) and all(
                isinstance(item, dict) for item in payload
            ):
                return payload
        raise ValueError("无法从规划模型响应中提取任务 JSON 数组")

    @staticmethod
    def evaluate_plan(todo_items: list[TodoItem]) -> dict:
        score = 100
        suggestions = []
        if len(todo_items) < 3:
            score -= 20
            suggestions.append("子任务数量过少，可能遗漏重要信息")
        elif len(todo_items) > 5:
            score -= 10
            suggestions.append("子任务数量过多，可能存在冗余")

        for task in todo_items:
            if len(task.query.split()) < 2:
                score -= 10
                suggestions.append(f"任务「{task.title}」的查询过于简单")
        return {"score": score, "suggestions": suggestions}
