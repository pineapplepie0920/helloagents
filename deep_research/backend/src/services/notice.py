"""Persistence of completed task summaries as notes."""

from __future__ import annotations

import re
import threading

from hello_agents.tools.builtin.note_tool import NoteTool

from ..models import TodoItem


class NoticeService:
    _write_lock = threading.Lock()

    def __init__(self, workspace: str):
        self.note_tool = NoteTool(workspace=workspace)

    def save_task_summary(
        self,
        task: TodoItem,
        search_results: list[dict],
        summary: str,
    ) -> tuple[str, str]:
        with self._write_lock:
            # Each request owns a NoteTool instance, so refresh the shared index
            # while holding the process-wide lock before appending to it.
            self.note_tool._load_index()
            response = self.note_tool.run(
                {
                    "action": "create",
                    "title": f"任务{task.id}: {task.title}",
                    "content": self._format_note_content(task, search_results, summary),
                    "note_type": "conclusion",
                    "tags": ["research", "summary"],
                }
            )
        match = re.search(r"^ID:\s*(note_[A-Za-z0-9_-]+)$", response, re.MULTILINE)
        if not match:
            raise RuntimeError(f"创建笔记失败：{response}")
        note_id = match.group(1)
        note_path = self.note_tool.workspace / f"{note_id}.md"
        return note_id, str(note_path)

    @staticmethod
    def _format_note_content(
        task: TodoItem,
        search_results: list[dict],
        summary: str,
    ) -> str:
        lines = [
            f"# 任务{task.id}：{task.title}",
            "",
            "## 任务信息",
            "",
            f"- **意图**：{task.intent}",
            f"- **查询**：{task.query}",
            "",
            "## 搜索结果",
            "",
        ]
        for index, result in enumerate(search_results, start=1):
            lines.extend(
                [
                    f"[{index}] {result.get('title', '')}",
                    f"URL: {result.get('url', '')}",
                    f"摘要: {result.get('snippet', '')}",
                    "",
                ]
            )
        lines.extend(["## 总结", "", summary, ""])
        return "\n".join(lines)
