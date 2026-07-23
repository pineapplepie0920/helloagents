import json

import pytest
from fastapi.testclient import TestClient

from deep_research.backend.src import main as main_module
from deep_research.backend.src.agent import DeepResearchAgent
from deep_research.backend.src.config import Configuration, SearchAPI
from deep_research.backend.src.models import ResearchResult, SummaryState, TodoItem
from deep_research.backend.src.services.notice import NoticeService
from deep_research.backend.src.services.planner import PlanningService
from deep_research.backend.src.services.search import SearchError, SearchService
from hello_agents.tools.builtin.search import SearchTool


def make_config(tmp_path=None, **overrides):
    values = {
        "enable_notes": False,
        "search_api": SearchAPI.HYBRID,
        "search_cache_ttl_seconds": 3600,
    }
    if tmp_path is not None:
        values["search_cache_dir"] = str(tmp_path / "cache")
    values.update(overrides)
    return Configuration(**values)


def make_tasks():
    return [
        TodoItem(id=index, title=f"任务{index}", intent="研究原因", query=f"query {index}")
        for index in range(1, 4)
    ]


def test_pydantic_models_can_be_instantiated():
    item = TodoItem(id=1, title="主题", intent="原因", query="test query")
    state = SummaryState(research_topic="研究主题")
    assert item.status == "pending"
    assert state.research_topic == "研究主题"


def test_planner_extracts_first_valid_json_array_without_greedy_matching():
    response = (
        "说明中的 [无效内容]\n```json\n"
        '[{"title":"A","intent":"B","query":"C D"}]\n```\n'
        "尾部还有 [说明]"
    )
    assert PlanningService._extract_tasks(response) == [
        {"title": "A", "intent": "B", "query": "C D"}
    ]


def test_search_tool_structured_mode_honors_backend_and_limit(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    tool = SearchTool()

    class FakeTavily:
        def __init__(self):
            self.arguments = None

        def search(self, **kwargs):
            self.arguments = kwargs
            return {
                "answer": "answer",
                "results": [
                    {"title": "A", "url": "https://a.example", "content": "alpha"},
                    {"title": "B", "url": "https://b.example", "content": "beta"},
                ],
            }

    fake = FakeTavily()
    tool.tavily_client = fake
    tool.available_backends = ["tavily"]
    result = tool.run(
        {
            "input": "topic",
            "backend": "tavily",
            "mode": "structured",
            "max_results": 2,
        }
    )
    assert result["backend"] == "tavily"
    assert [item["url"] for item in result["results"]] == [
        "https://a.example",
        "https://b.example",
    ]
    assert fake.arguments["max_results"] == 2


def test_search_service_uses_structured_results_and_cache(tmp_path, monkeypatch):
    calls = []

    class FakeSearchTool:
        def __init__(self, backend):
            assert backend == "hybrid"

        def run(self, parameters):
            calls.append(parameters)
            return {
                "backend": "tavily",
                "results": [
                    {"title": "A", "url": "https://a.example", "snippet": "alpha"},
                    {"title": "duplicate", "url": "https://a.example", "snippet": "again"},
                ],
            }

    monkeypatch.setattr(
        "deep_research.backend.src.services.search.SearchTool",
        FakeSearchTool,
    )
    service = SearchService(make_config(tmp_path))
    first = service.search("topic")
    second = service.search("topic")
    assert first == second == [
        {"title": "A", "url": "https://a.example", "snippet": "alpha"}
    ]
    assert len(calls) == 1
    assert calls[0]["mode"] == "structured"


def test_search_service_does_not_turn_failures_into_empty_sources(tmp_path, monkeypatch):
    class FailingSearchTool:
        def __init__(self, backend):
            pass

        def run(self, parameters):
            return {"results": [], "error": "backend unavailable"}

    monkeypatch.setattr(
        "deep_research.backend.src.services.search.SearchTool",
        FailingSearchTool,
    )
    service = SearchService(make_config(tmp_path))
    with pytest.raises(SearchError, match="backend unavailable"):
        service.search("topic", use_cache=False)


def test_notice_service_returns_created_note_reference(tmp_path):
    task = TodoItem(id=1, title="任务", intent="原因", query="test query")
    service = NoticeService(str(tmp_path / "notes"))
    note_id, note_path = service.save_task_summary(
        task,
        [{"title": "A", "url": "https://a.example", "snippet": "source"}],
        "summary",
    )
    assert note_id.startswith("note_")
    assert (tmp_path / "notes" / f"{note_id}.md").exists()
    assert note_path.endswith(f"{note_id}.md")


def test_agent_sync_and_stream_share_one_result_contract(tmp_path):
    agent = object.__new__(DeepResearchAgent)
    agent.config = make_config(
        tmp_path,
        max_web_research_loops=3,
        strip_thinking_tokens=True,
    )

    class Planner:
        @staticmethod
        def plan_todo_list(state):
            assert state.research_topic == "主题"
            return make_tasks()

    class Searcher:
        @staticmethod
        def search(query):
            return [
                {
                    "title": query,
                    "url": f"https://example.com/{query[-1]}",
                    "snippet": "source",
                }
            ]

    class Summarizer:
        @staticmethod
        def summarize_task(task, results):
            return f"<think>hidden</think>{task.title}总结"

    class Reporter:
        @staticmethod
        def generate_report(topic, task_summaries):
            assert all(isinstance(item, tuple) and len(item) == 2 for item in task_summaries)
            return "<think>hidden</think># 最终报告"

    agent.planner = Planner()
    agent.search_service = Searcher()
    agent.summarizer = Summarizer()
    agent.reporter = Reporter()
    agent.notice_service = None

    result = agent.run(" 主题 ")
    assert result.report_markdown == "# 最终报告"
    assert [item.status for item in result.todo_items] == ["completed"] * 3
    assert result.todo_items[0].sources_summary[0]["url"] == "https://example.com/1"

    events = list(agent.run_stream("主题"))
    assert {event["phase"] for event in events if event["type"] == "operation"} == {
        "search",
        "summarize",
        "report",
    }
    assert len([event for event in events if event["type"] == "task_started"]) == 3
    assert events[-1]["type"] == "complete"
    assert events[-1]["result"]["report_markdown"] == "# 最终报告"
    json.dumps(events, ensure_ascii=False)


def test_http_sync_and_stream_endpoints_use_structured_agent(monkeypatch):
    result = ResearchResult(report_markdown="# Report", todo_items=make_tasks())

    class FakeAgent:
        def __init__(self, config):
            self.config = config

        def run(self, topic):
            return result

        def run_stream(self, topic):
            yield {"type": "report", "content": "# Report"}
            yield {"type": "complete", "result": result.model_dump(mode="json")}

    monkeypatch.setattr(main_module, "DeepResearchAgent", FakeAgent)
    app = main_module.create_app(make_config())
    with TestClient(app) as client:
        sync_response = client.post("/research", json={"topic": "test"})
        stream_response = client.post("/research/stream", json={"topic": "test"})

    assert sync_response.status_code == 200
    assert sync_response.json()["report_markdown"] == "# Report"
    assert stream_response.status_code == 200
    assert '"type": "complete"' in stream_response.text


def test_http_rejects_blank_topic_and_untrusted_cors_origin(monkeypatch):
    app = main_module.create_app(make_config())
    with TestClient(app) as client:
        blank = client.post("/research", json={"topic": "   "})
        preflight = client.options(
            "/research",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert blank.status_code == 422
    assert preflight.headers.get("access-control-allow-origin") is None
