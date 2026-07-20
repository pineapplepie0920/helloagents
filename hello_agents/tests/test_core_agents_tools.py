import asyncio
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError
from pydantic import ValidationError

from hello_agents.agents.plan_and_solve_agent import Executor, Planner
from hello_agents.agents.react_agent import ReActAgent
from hello_agents.agents.reflection_agent import Memory, ReflectionAgent
from hello_agents.agents.simple_agent import SimpleAgent
from hello_agents.core.agent import Agent
from hello_agents.core.config import Config
from hello_agents.core.llm import HelloAgentsLLM, LLMTimeoutError
from hello_agents.core.message import Message
from hello_agents.tools.async_tool_executor import AsyncToolExecutor
from hello_agents.tools.base import Tool, ToolParameter
from hello_agents.tools.builtin.calculater import CalculatorTool
from hello_agents.tools.builtin.note_tool import NoteTool
from hello_agents.tools.builtin.search import SearchTool
from hello_agents.tools.builtin.terminal_tool import TerminalTool
from hello_agents.tools.registry import ToolRegistry
from hello_agents.tools.tool_chain_manager import ToolChain


class FakeLLM:
    provider = "fake"

    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return self.responses.pop(0) if self.responses else "done"

    def stream_invoke(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        yield from ["a", "b"]


class EchoTool(Tool):
    def __init__(self):
        super().__init__("echo", "echo input")

    def run(self, parameters):
        if not self.validate_parameters(parameters):
            return "invalid"
        return str(parameters["input"])

    def get_parameters(self):
        return [ToolParameter(name="input", type="string", description="text")]


class CommandTool(Tool):
    def __init__(self):
        super().__init__("command", "run command")

    def run(self, parameters):
        return parameters

    def get_parameters(self):
        return [ToolParameter(name="command", type="string", description="command")]


class MultiTool(Tool):
    def __init__(self):
        super().__init__("multi", "structured tool")
        self.calls = []

    def run(self, parameters):
        self.calls.append(parameters)
        return f"{parameters.get('action')}:{parameters.get('query')}:{parameters.get('confirm')}"

    def get_parameters(self):
        return [
            ToolParameter(name="action", type="string", description="action"),
            ToolParameter(name="query", type="string", description="query", required=False),
            ToolParameter(name="confirm", type="boolean", description="confirm", required=False),
        ]


class MinimalAgent(Agent):
    def run(self, input_text, **kwargs):
        return input_text


def test_message_and_config_contracts():
    assert Message("hello", "user").to_dict() == {"role": "user", "content": "hello"}
    assert Config(max_history_length=0).to_dict()["max_history_length"] == 0
    with pytest.raises(ValidationError):
        Config(temperature=3)
    with pytest.raises(ValidationError):
        Config(max_tokens=0)


def test_agent_history_is_bounded():
    agent = MinimalAgent("bounded", FakeLLM(), config=Config(max_history_length=2))
    for value in ("one", "two", "three"):
        agent.add_message(Message(value, "user"))
    assert [item.content for item in agent.get_history()] == ["two", "three"]


def test_llm_build_request_merges_constructor_and_call_overrides():
    llm = HelloAgentsLLM.__new__(HelloAgentsLLM)
    llm.model = "model"
    llm.temperature = 0.4
    llm.max_tokens = 100
    llm.enable_thinking = False
    llm.kwargs = {"stop": ["END"], "model": "ignored"}
    request = llm._build_request(
        [{"role": "user", "content": "hi"}],
        stream=True,
        temperature=0.2,
        max_tokens=20,
    )
    assert request == {
        "stop": ["END"],
        "temperature": 0.2,
        "max_tokens": 20,
        "extra_body": {"enable_thinking": False},
        "model": "model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 2.1, "invalid", True])
def test_llm_rejects_invalid_temperature_before_network(value):
    with pytest.raises(ValueError, match="temperature"):
        HelloAgentsLLM(
            model="m",
            api_key="k",
            base_url="http://localhost:1/v1",
            provider="auto",
            temperature=value,
        )


def test_llm_rejects_unknown_provider_and_invalid_timeout_or_retries():
    common = {"model": "m", "api_key": "k", "base_url": "http://localhost:1/v1"}
    with pytest.raises(ValueError, match="provider"):
        HelloAgentsLLM(**common, provider="typo")
    with pytest.raises(ValueError, match="timeout"):
        HelloAgentsLLM(**common, provider="auto", timeout=True)
    with pytest.raises(ValueError, match="max_retries"):
        HelloAgentsLLM(**common, provider="auto", max_retries=True)
    with pytest.raises(ValueError, match="max_retries"):
        HelloAgentsLLM(**common, provider="auto", max_retries=-1)


def test_llm_maps_openai_timeout_to_specific_error():
    class TimeoutCompletions:
        @staticmethod
        def create(**kwargs):
            raise APITimeoutError(httpx.Request("POST", "https://example.invalid/v1/chat/completions"))

    llm = HelloAgentsLLM.__new__(HelloAgentsLLM)
    llm.model = "model"
    llm.temperature = 0.4
    llm.max_tokens = None
    llm.timeout = 120
    llm.streaming = True
    llm.enable_thinking = None
    llm.kwargs = {}
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=TimeoutCompletions()))

    with pytest.raises(LLMTimeoutError, match="120"):
        llm.invoke([{"role": "user", "content": "hi"}])


def test_llm_invoke_aggregates_streamed_content():
    chunks = [
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="旅"))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="行"))]),
    ]

    class StreamingCompletions:
        @staticmethod
        def create(**kwargs):
            assert kwargs["stream"] is True
            assert kwargs["extra_body"] == {"enable_thinking": False}
            return iter(chunks)

    llm = HelloAgentsLLM.__new__(HelloAgentsLLM)
    llm.model = "qwen3.7-plus"
    llm.temperature = 0.4
    llm.max_tokens = None
    llm.timeout = 120
    llm.streaming = True
    llm.enable_thinking = False
    llm.kwargs = {}
    llm._client = SimpleNamespace(chat=SimpleNamespace(completions=StreamingCompletions()))

    assert llm.invoke([{"role": "user", "content": "hi"}]) == "旅行"


def test_llm_does_not_send_ambient_provider_key_to_explicit_unknown_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "ambient-secret")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    with pytest.raises(ValueError, match="API密钥"):
        HelloAgentsLLM(model="m", base_url="https://example.invalid/v1")


def test_llm_rejects_empty_messages():
    llm = HelloAgentsLLM.__new__(HelloAgentsLLM)
    llm.model = "model"
    llm.temperature = 0.4
    llm.max_tokens = None
    llm.enable_thinking = None
    llm.kwargs = {}
    with pytest.raises(ValueError, match="messages"):
        llm._build_request([], stream=False)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('["one", "two"]', ["one", "two"]),
        ('text before ["one", "", 3, "two"] text after', ["one", "two"]),
        ('```python\n["one", "two"]\n```', ["one", "two"]),
    ],
)
def test_planner_parses_supported_list_formats(raw, expected):
    assert Planner(FakeLLM([raw]), system_prompt="policy").plan("question") == expected


def test_executor_handles_empty_plan_without_calling_llm():
    llm = FakeLLM(["should not be used"])
    assert Executor(llm).execute("question", []) == "无法执行空计划。"
    assert llm.calls == []


def test_reflection_memory_and_agent_use_latest_attempt_and_reset_each_run():
    memory = Memory()
    memory.add_record("execution", "first")
    memory.add_record("reflection", "improve")
    memory.add_record("execution", "latest")
    assert memory.get_last_execution() == "latest"

    llm = FakeLLM(["draft", "needs work", "refined", "new draft", "无需改进"])
    agent = ReflectionAgent("reflect", llm, system_prompt="policy", max_iterations=1)
    assert agent.run("task one") == "refined"
    assert agent.run("task two") == "new draft"
    assert all(call[0][0] == {"role": "system", "content": "policy"} for call in llm.calls)
    assert all("task one" not in record["content"] for record in agent.memory.records)


def test_react_parser_requires_a_complete_action():
    registry = ToolRegistry()
    agent = ReActAgent("react", FakeLLM(), registry)
    assert agent._parse_action("echo[value]") == ("echo", "value")
    assert agent._parse_action("prefix echo[value]") == (None, None)
    assert agent._parse_action_input("Finish[ final ]") == "final"
    with pytest.raises(ValueError):
        agent._parse_action_input("not-finish")


def test_react_executes_structured_multi_parameter_tool():
    registry = ToolRegistry()
    tool = MultiTool()
    registry.register_tool(tool)
    llm = FakeLLM([
        'Thought: search\nAction: multi[{"action":"search","query":"x","confirm":false}]',
        "Thought: done\nAction: Finish[answer]",
    ])
    agent = ReActAgent("react", llm, registry, max_steps=2)
    assert agent.run("question") == "answer"
    assert tool.calls == [{"action": "search", "query": "x", "confirm": False}]


def test_simple_agent_parses_nested_json_and_schema_driven_scalars():
    registry = ToolRegistry()
    registry.register_tool(CommandTool())
    agent = SimpleAgent("simple", FakeLLM(), tool_registry=registry)
    calls = agent._parse_tool_calls(
        'before [TOOL_CALL:command:{"command":"echo ]", "tags":["a", "b"]}] after'
    )
    assert len(calls) == 1
    assert calls[0]["tool_name"] == "command"
    assert agent._parse_tool_parameters("command", "pwd") == {"command": "pwd"}
    assert agent._parse_tool_parameters("command", calls[0]["parameters"]) == {
        "command": "echo ]",
        "tags": ["a", "b"],
    }


def test_registry_chain_and_async_executor_share_parameter_contract():
    registry = ToolRegistry()
    registry.register_tool(EchoTool())
    assert registry.execute_tool("echo", "hello") == "hello"
    assert registry.execute_tool("echo", {"input": "world"}) == "world"
    assert registry.unregister("missing") is False

    empty = ToolChain("empty", "empty")
    assert "没有可执行步骤" in empty.execute(registry, "x")
    chain = ToolChain("twice", "two steps")
    chain.add_step("echo", "{input}", "first")
    chain.add_step("echo", "{first}!", "second")
    assert chain.execute(registry, "hi") == "hi!"

    async def run_parallel():
        async with AsyncToolExecutor(registry, max_workers=2) as executor:
            return await executor.execute_tools_parallel([
                {"tool_name": "echo", "input_data": "a"},
                {"tool_name": "echo", "input_data": {"input": "b"}},
            ])

    assert asyncio.run(run_parallel()) == ["a", "b"]


def test_registry_and_tool_chain_support_structured_templates():
    registry = ToolRegistry()
    tool = MultiTool()
    registry.register_tool(tool)
    assert registry.execute_tool(
        "multi", '{"action":"search","query":"json","confirm":false}'
    ) == "search:json:False"
    assert registry.execute_tool(
        "multi", "action=search,query=pairs,confirm=true"
    ) == "search:pairs:True"
    description = registry.get_tools_description()
    assert "action:string*" in description
    assert "confirm:boolean" in description

    chain = ToolChain("structured", "structured input")
    chain.add_step(
        "multi",
        {"action": "search", "query": "{input}", "confirm": False},
        "result",
    )
    assert chain.execute(registry, "from-chain") == "search:from-chain:False"


def test_simple_agent_prompt_uses_valid_memory_tool_example():
    registry = ToolRegistry()
    registry.register_tool(MultiTool())
    agent = SimpleAgent("simple", FakeLLM(), tool_registry=registry)
    prompt = agent.get_enhanced_system_prompt()
    assert "action=search,query=用户信息" in prompt
    assert "action:string*" in prompt


def test_calculator_blocks_non_numeric_and_resource_exhaustion_inputs():
    calculator = CalculatorTool()
    assert calculator.run({"input": "sum([1, 2, 3])"}) == "6"
    assert "只允许数值常量" in calculator.run({"input": "'x' * 1000000"})
    assert "指数过大" in calculator.run({"input": "2 ** 1001"})
    assert "过长" in calculator.run({"input": "1+" * 600})


@pytest.mark.parametrize("parameters", [None, [], "query", 1])
def test_search_and_calculator_reject_non_mapping_parameters(parameters):
    search = SearchTool.__new__(SearchTool)
    assert "必须是字典" in search.run(parameters)
    assert "必须是字典" in CalculatorTool().run(parameters)


def test_search_backend_errors_do_not_echo_sensitive_request_details():
    message = SearchTool._backend_error(
        "SerpApi",
        RuntimeError("https://example.test/?key=super-secret"),
    )
    assert "RuntimeError" in message
    assert "super-secret" not in message


@pytest.mark.parametrize("parameters", [None, {}, {"command": None}, {"command": 1}])
def test_terminal_rejects_invalid_parameter_types(tmp_path, parameters):
    terminal = TerminalTool(workspace=str(tmp_path))
    assert "参数验证失败" in terminal.run(parameters)


def test_terminal_is_read_only_and_confined_to_workspace(tmp_path):
    terminal = TerminalTool(workspace=str(tmp_path))
    assert str(tmp_path) in terminal.run({"command": "pwd"})
    assert "不允许访问工作目录外" in terminal.run({"command": "cat /etc/passwd"})
    target = tmp_path / "created"
    result = terminal.run({"command": "echo safe; touch created"})
    assert "safe; touch created" in result
    assert not target.exists()


def test_terminal_rejects_attached_read_write_and_helper_options(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("needle\nsecond\n", encoding="utf-8")
    output = tmp_path / "output.txt"
    terminal = TerminalTool(workspace=str(tmp_path))

    attacks = [
        "file -f/etc/hosts",
        f"grep -Rn needle {source.name}",
        f"grep -f/etc/hosts {source.name}",
        f"sort -o{output} {source.name}",
        f"sort {source.name} -o{output}",
        f"sort -T/tmp {source.name}",
        f"sort --compress-program=sh {source.name}",
    ]
    for command in attacks:
        assert "不允许" in terminal.run({"command": command}), command

    assert "禁止输出文件参数" in terminal.run({
        "command": f"uniq {source.name} {output.name}"
    })
    assert not output.exists()


def test_terminal_safe_read_commands_and_output_cap(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("needle\nsecond\n", encoding="utf-8")
    terminal = TerminalTool(workspace=str(tmp_path), max_output_size=32)

    assert "needle" in terminal.run({"command": f"grep -n needle {source.name}"})
    assert "second" in terminal.run({"command": f"sort -r {source.name}"})
    assert "needle" in terminal.run({"command": f"uniq -c {source.name}"})
    assert "text" in terminal.run({"command": f"file {source.name}"}).lower()

    large = tmp_path / "large.txt"
    large.write_text("x" * 4096, encoding="utf-8")
    capped = terminal.run({"command": f"cat {large.name}"})
    assert "输出被截断" in capped
    assert len(capped.encode("utf-8")) < 512


def test_note_tool_crud_and_path_validation(tmp_path):
    notes = NoteTool(str(tmp_path))
    created = notes.run({
        "action": "create",
        "title": "Review",
        "content": "security boundary",
        "tags": ["audit"],
    })
    assert "创建成功" in created
    note_id = next(item["id"] for item in notes.notes_index["notes"])
    assert note_id.startswith("note_")
    assert "security boundary" in notes.run({"action": "read", "note_id": note_id})
    assert "Review" in notes.run({"action": "search", "query": "security"})
    assert "tags" in notes.run({
        "action": "create", "title": "bad", "content": "bad", "tags": [1]
    })
    assert "title" in notes.run({
        "action": "create", "title": "bad\nheading", "content": "bad"
    })
    assert "不存在" in notes.run({"action": "read", "note_id": "../../outside"})
    assert "更新成功" in notes.run({
        "action": "update", "note_id": note_id, "content": "updated"
    })
    assert "更新成功" in notes.run({
        "action": "update", "note_id": note_id, "content": ""
    })
    assert "内容:\n\n" in notes.run({"action": "read", "note_id": note_id})
    assert "已删除" in notes.run({"action": "delete", "note_id": note_id})
    assert not list(tmp_path.glob("note_*.md"))


def test_importing_demo_module_has_no_side_effects():
    completed = subprocess.run(
        [sys.executable, "-c", "import hello_agents.agents.run_agent"],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""
    assert completed.stderr == ""
