import asyncio
import copy
import re

import pytest

from hello_agents.tools.builtin import protocol_tools as protocol_tools_module
from hello_agents.protocols.mcp.client import MCPClient
from hello_agents.tools.builtin.mcp_wrapper_tool import MCPWrappedTool
from hello_agents.tools.builtin.protocol_tools import A2ATool, ANPTool, MCPTool


class RecordingMCPTool:
    def __init__(self, result="ok"):
        self.calls = []
        self.result = result

    def run(self, request):
        self.calls.append(copy.deepcopy(request))
        return self.result


def test_protocol_tool_constructors_use_the_base_contract():
    mcp = MCPTool(auto_expand=False)
    a2a = A2ATool("http://localhost:5000")
    anp = ANPTool()

    assert (mcp.tool_name, a2a.tool_name, anp.tool_name) == ("mcp", "a2a", "anp")
    assert next(item for item in mcp.get_parameters() if item.name == "action").required is False
    with pytest.raises(ValueError, match="同时"):
        MCPTool(server=object(), server_command=["python", "server.py"])
    with pytest.raises(ValueError, match="HTTP"):
        A2ATool("not-a-url")


def test_mcp_rejects_bad_requests_before_connecting_and_does_not_mutate_input(monkeypatch):
    tool = MCPTool(server=object(), auto_expand=False)

    def forbidden_client():
        pytest.fail("invalid requests must not connect")

    monkeypatch.setattr(tool, "_new_client", forbidden_client)
    assert "参数必须是字典" in tool.run(None)
    assert "字符串 action" in tool.run({"action": 1})
    assert "不支持" in tool.run({"action": "unknown"})
    assert "tool_name" in tool.run({"action": "call_tool"})
    assert "arguments 必须是字典" in tool.run({"tool_name": "demo", "arguments": []})
    assert "prompt_arguments 必须是字典" in tool.run({
        "action": "get_prompt", "prompt_name": "demo", "prompt_arguments": []
    })

    request = {"tool_name": "demo", "arguments": []}
    snapshot = copy.deepcopy(request)
    tool.run(request)
    assert request == snapshot


def test_mcp_environment_forwarding_is_explicit(monkeypatch):
    monkeypatch.setenv("GITHUB_PERSONAL_ACCESS_TOKEN", "ambient-secret")
    command = ["/tmp/server-github"]
    assert MCPTool(server_command=command, auto_expand=False).env == {}
    assert MCPTool(
        server_command=command,
        auto_expand=False,
        env_keys=["GITHUB_PERSONAL_ACCESS_TOKEN"],
    ).env == {"GITHUB_PERSONAL_ACCESS_TOKEN": "ambient-secret"}
    assert MCPTool(
        server_command=command,
        auto_expand=False,
        env_keys=["GITHUB_PERSONAL_ACCESS_TOKEN"],
        env={"GITHUB_PERSONAL_ACCESS_TOKEN": "explicit-secret"},
    ).env == {"GITHUB_PERSONAL_ACCESS_TOKEN": "explicit-secret"}
    with pytest.raises(ValueError, match="缺少"):
        MCPTool(server_command=command, env_keys=["DEFINITELY_MISSING_ENV"])


def test_mcp_client_metadata_does_not_expose_transport_sources(capsys):
    client = MCPClient(["tool-command", "--token=TOPSECRET"])
    assert "TOPSECRET" not in capsys.readouterr().out

    class SecretTransport:
        def __str__(self):
            return "transport?api_key=TOPSECRET"

    client.client = type("ConnectedClient", (), {"transport": SecretTransport()})()
    info = client.get_transport_info()
    assert info == {"status": "connected", "transport_type": "SecretTransport"}
    assert "TOPSECRET" not in str(info)


def test_mcp_builtin_discovery_expansion_and_call_end_to_end(capsys):
    tool = MCPTool(operation_timeout=10)
    assert tool._tools_discovered is False

    expanded = tool.get_expanded_tools()
    assert {item.mcp_tool_name for item in expanded} >= {"add", "multiply", "greet"}
    add = next(item for item in expanded if item.mcp_tool_name == "add")
    assert add.tool_name == "mcp_add"
    assert "5" in add.run({"a": 2, "b": 3})
    assert tool._tools_discovered is True
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_mcp_sync_adapter_works_inside_an_active_event_loop():
    async def exercise():
        tool = MCPTool(auto_expand=False, operation_timeout=10)
        request = {"tool_name": "multiply", "arguments": {"a": 4, "b": 5}}
        snapshot = copy.deepcopy(request)
        result = tool.run(request)
        return result, request, snapshot

    result, request, snapshot = asyncio.run(exercise())
    assert "20" in result
    assert request == snapshot


def test_mcp_errors_are_sanitized_and_timeout_closes_context(monkeypatch):
    class FailingClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def list_tools(self):
            raise RuntimeError("https://example.test/?api_key=TOPSECRET")

    tool = MCPTool(server=object(), auto_expand=False)
    monkeypatch.setattr(tool, "_new_client", lambda: FailingClient())
    result = tool.run({"action": "list_tools"})
    assert "RuntimeError" in result
    assert "TOPSECRET" not in result

    class SlowClient:
        closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            self.closed = True

        async def list_tools(self):
            await asyncio.Event().wait()

    slow = SlowClient()
    timeout_tool = MCPTool(server=object(), auto_expand=False, operation_timeout=0.05)
    monkeypatch.setattr(timeout_tool, "_new_client", lambda: slow)
    assert "超时" in timeout_tool.run({"action": "list_tools"})
    assert slow.closed is True


def test_mcp_discovery_failure_is_observable_and_retryable(monkeypatch):
    class Client:
        calls = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def list_tools(self):
            self.calls += 1
            if self.calls == 1:
                raise OSError("private-server-path")
            return [{"name": "echo", "description": "Echo", "input_schema": {"type": "object"}}]

    client = Client()
    tool = MCPTool(server=object(), auto_expand=False)
    monkeypatch.setattr(tool, "_new_client", lambda: client)
    with pytest.raises(RuntimeError, match="OSError") as error:
        tool.refresh_tools()
    assert "private-server-path" not in str(error.value)
    assert tool._discovery_error == "OSError"
    assert tool.refresh_tools()[0]["name"] == "echo"
    assert tool._discovery_error is None


def test_mcp_wrapper_preserves_complex_schema_and_internal_copies():
    schema = {
        "type": "object",
        "properties": {
            "values": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
            "mode": {"type": "string", "enum": ["fast", "safe"], "default": "safe"},
            "choice": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
            "score": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["values"],
        "additionalProperties": False,
    }
    parent = RecordingMCPTool()
    wrapper = MCPWrappedTool(parent, {
        "name": "complex/tool",
        "description": "Complex tool",
        "input_schema": schema,
    })

    published = wrapper.to_openai_schema()["function"]["parameters"]
    assert published == schema
    assert published is not schema
    assert wrapper.tool_name == "complex_tool"
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", wrapper.tool_name)

    parameters = wrapper.get_parameters()
    parameters[0].description = "tampered"
    assert wrapper.get_parameters()[0].description != "tampered"
    schema["properties"]["values"]["items"]["type"] = "string"
    assert wrapper.to_openai_schema()["function"]["parameters"]["properties"]["values"]["items"] == {
        "type": "integer"
    }


def test_mcp_wrapper_validates_schema_and_calls_original_remote_name():
    parent = RecordingMCPTool("remote-result")
    wrapper = MCPWrappedTool(parent, {
        "name": "remote/tool",
        "input_schema": {
            "type": "object",
            "properties": {
                "values": {"type": "array", "items": {"type": "integer"}, "minItems": 1},
                "mode": {"type": "string", "enum": ["fast", "safe"]},
            },
            "required": ["values"],
            "additionalProperties": False,
        },
    })

    assert "必填" in wrapper.run({})
    assert "类型不匹配" in wrapper.run({"values": ["bad"]})
    assert "枚举" in wrapper.run({"values": [1], "mode": "unknown"})
    assert "未声明" in wrapper.run({"values": [1], "extra": True})
    assert wrapper.run({"values": [1], "mode": "safe"}) == "remote-result"
    assert parent.calls == [{
        "action": "call_tool",
        "tool_name": "remote/tool",
        "arguments": {"values": [1], "mode": "safe"},
    }]


@pytest.mark.parametrize(
    "schema, error_type",
    [
        ({"type": "array"}, ValueError),
        ({"type": "object", "properties": []}, TypeError),
        ({"type": "object", "properties": {}, "required": "value"}, TypeError),
        ({"type": "object", "properties": {}, "required": ["missing"]}, ValueError),
    ],
)
def test_mcp_wrapper_rejects_malformed_input_schemas(schema, error_type):
    with pytest.raises(error_type):
        MCPWrappedTool(RecordingMCPTool(), {"name": "bad", "input_schema": schema})


def test_mcp_wrapper_sanitizes_parent_exceptions_and_normalizes_long_names():
    class FailingParent:
        def run(self, _request):
            raise RuntimeError("token=TOPSECRET")

    wrapper = MCPWrappedTool(
        FailingParent(),
        {"name": "路径/" + "x" * 100, "input_schema": {"type": "object"}},
        prefix="服务/",
    )
    assert len(wrapper.tool_name) <= 64
    assert re.fullmatch(r"[A-Za-z0-9_-]+", wrapper.tool_name)
    result = wrapper.run({})
    assert "RuntimeError" in result
    assert "TOPSECRET" not in result


def test_mcp_expansion_rejects_normalized_name_collisions():
    tool = MCPTool(server=object())
    tool._available_tools = [
        {"name": "a/b", "description": "one", "input_schema": {"type": "object"}},
        {"name": "a_b", "description": "two", "input_schema": {"type": "object"}},
    ]
    tool._tools_discovered = True
    with pytest.raises(ValueError, match="冲突"):
        tool.get_expanded_tools()


def test_a2a_auth_and_failure_states_are_not_reported_as_success(monkeypatch):
    class SuccessfulClient:
        def __init__(self, url, auth_token=None):
            assert url == "https://agent.example.test"
            assert auth_token == "token"

        def ask(self, question):
            return f"answer:{question}"

        def get_info(self):
            return {"protocol": "custom-http-json", "a2a_wire_compatible": False}

    monkeypatch.setattr(protocol_tools_module, "A2AClient", SuccessfulClient)
    tool = A2ATool("https://agent.example.test/", auth_token="token")
    assert "answer:hello" in tool.run({"action": "ask", "question": "hello"})
    assert "custom-http-json" in tool.run({"action": "get_info"})

    class FailingClient(SuccessfulClient):
        def ask(self, question):
            return "Error communicating with agent: url?token=TOPSECRET"

        def get_info(self):
            return {"error": "url?token=TOPSECRET"}

    monkeypatch.setattr(protocol_tools_module, "A2AClient", FailingClient)
    assert "TOPSECRET" not in tool.run({"action": "ask", "question": "hello"})
    assert "失败" in tool.run({"action": "get_info"})


def test_anp_metadata_filters_connections_and_state_validation():
    tool = ANPTool()
    request = {
        "action": "register_service",
        "service_id": "planner-1",
        "service_type": "planner",
        "endpoint": "memory://planner-1",
        "service_name": "Planner",
        "capabilities": ["plan"],
        "metadata": {"region": "cn"},
    }
    snapshot = copy.deepcopy(request)
    assert "已注册" in tool.run(request)
    assert request == snapshot
    service = tool._discovery.get_service("planner-1")
    assert service.service_name == "Planner"
    assert service.metadata == {"region": "cn"}
    assert "planner-1" in tool.run({
        "action": "discover_services", "service_type": "planner", "filters": {"region": "cn"}
    })
    assert "已存在" in tool.run(request)

    for node in ("a", "b"):
        assert "已添加" in tool.run({"action": "add_node", "node_id": node, "endpoint": f"memory://{node}"})
    assert "无法找到" in tool.run({
        "action": "route_message", "from_node": "a", "to_node": "b", "message": {}
    })
    assert "已连接" in tool.run({"action": "connect_nodes", "from_node": "a", "to_node": "b"})
    assert "a -> b" in tool.run({
        "action": "route_message", "from_node": "a", "to_node": "b", "message": {"value": 1}
    })
    assert "registered_services: 1" in tool.run({"action": "get_stats"})
    assert "已移除" in tool.run({"action": "remove_node", "node_id": "b"})
    assert "不存在" in tool.run({"action": "get_node_info", "node_id": "b"})


@pytest.mark.parametrize("tool", [A2ATool("http://localhost:5000"), ANPTool()])
def test_non_mcp_protocol_tools_reject_malformed_parameters(tool):
    assert "参数必须是字典" in tool.run(None)
    assert "字符串 action" in tool.run({"action": 1})
