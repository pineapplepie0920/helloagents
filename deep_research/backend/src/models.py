"""Shared data models for the deep-research workflow."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


TaskStatus = Literal["pending", "in_progress", "completed", "failed"]


class TodoItem(BaseModel):
    """A single planned research task and its execution state."""

    id: int = Field(..., ge=1)
    title: str = Field(..., min_length=1, max_length=200)
    intent: str = Field(..., min_length=1, max_length=1000)
    query: str = Field(..., min_length=1, max_length=2000)
    status: TaskStatus = "pending"
    summary: str = ""
    sources_summary: list[dict[str, str]] = Field(default_factory=list)
    note_id: str | None = None
    note_path: str | None = None


class SummaryState(BaseModel):
    """Input state passed to the planning service."""

    research_topic: str = Field(..., min_length=1, max_length=2000)


class ResearchResult(BaseModel):
    """Complete result returned by a synchronous research run."""

    report_markdown: str
    todo_items: list[TodoItem] = Field(default_factory=list)
