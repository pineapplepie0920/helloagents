import asyncio

import pytest

import hello_agents.protocols.mcp.client as mcp_client_module
from hello_agents.protocols.a2a.implementation import A2AServer, AgentNetwork, AgentRegistry
from hello_agents.protocols.anp.implementation import ANPDiscovery, ANPNetwork, ServiceInfo
from hello_agents.protocols.base import Protocol, ProtocolType
from hello_agents.protocols.mcp.client import MCPClient
from hello_agents.protocols.mcp.server import MCPServer
from hello_agents.protocols.mcp.utils import create_context, parse_context


def test_protocol_base_and_custom_a2a_metadata_are_honest():
    assert str(Protocol(ProtocolType.MCP, "2.0")) == "Protocol(protocol=mcp, version=2.0)"
    server = A2AServer("agent", "description")
    server.add_skill("echo", lambda text: text)
    info = server.get_info()
    assert info["protocol"] == "custom-http-json"
    assert info["a2a_wire_compatible"] is False
    assert info["skills"] == ["echo"]
    with pytest.raises(ValueError, match="auth_token"):
        server.run(host="0.0.0.0")
    with pytest.raises(ValueError):
        server.add_skill("", lambda text: text)
    with pytest.raises(TypeError):
        server.add_skill("bad", object())


def test_a2a_registry_and_network_are_process_local_directories():
    registry = AgentRegistry()
    registry.register_agent("one", "http://localhost:1", {"role": "worker"})
    assert registry.find_agent("one")["metadata"] == {"role": "worker"}
    assert registry.get_info()["a2a_wire_compatible"] is False
    registry.unregister_agent("one")
    assert registry.list_agents() == []

    network = AgentNetwork()
    network.add_agent("one", "http://localhost:1")
    assert network.list_agents() == [{"name": "one", "url": "http://localhost:1"}]
    with pytest.raises(ValueError):
        network.get_agent("missing")


def test_anp_discovery_and_routing_are_deterministic():
    discovery = ANPDiscovery()
    service = ServiceInfo(
        "service-1",
        "planner",
        "memory://planner",
        metadata={"region": "cn"},
    )
    assert discovery.register_service(service)
    assert ServiceInfo.from_dict(service.to_dict()).service_id == "service-1"
    assert discovery.discover_services("planner", {"region": "cn"}) == [service]
    assert discovery.discover_services(filters={"region": "us"}) == []

    network = ANPNetwork("test")
    for node in ("a", "b", "c"):
        network.add_node(node, f"memory://{node}")
    network.connect_nodes("a", "b")
    network.connect_nodes("b", "c")
    assert network.route_message("a", "c", {"content": "hello"}) == ["a", "b", "c"]
    assert network.broadcast_message("a", {}) == ["b"]
    assert network.get_network_stats()["total_connections"] == 2
    assert network.remove_node("b")
    assert network.route_message("a", "c", {}) is None


def test_mcp_memory_transport_tool_resource_and_prompt_end_to_end():
    server = MCPServer("test-mcp", "test server")

    def double(value: int) -> int:
        """Double a number."""
        return value * 2

    def configuration() -> str:
        """Read configuration."""
        return "enabled=true"

    def greeting(name: str) -> str:
        """Build a greeting prompt."""
        return f"Hello {name}"

    server.add_tool(double, name="double", description="Double a number")
    server.add_resource(
        configuration,
        uri="config://current",
        name="configuration",
        description="Current configuration",
    )
    server.add_prompt(greeting, name="greeting", description="Greeting prompt")

    async def exercise_client():
        client = MCPClient(server.mcp)
        async with client:
            tools = await client.list_tools()
            resources = await client.list_resources()
            prompts = await client.list_prompts()
            result = await client.call_tool("double", {"value": 4})
            resource = await client.read_resource("config://current")
            prompt = await client.get_prompt("greeting", {"name": "Codex"})
            ping = await client.ping()
        return tools, resources, prompts, result, resource, prompt, ping

    tools, resources, prompts, result, resource, prompt, ping = asyncio.run(exercise_client())
    assert [item["name"] for item in tools] == ["double"]
    assert [str(item["uri"]) for item in resources] == ["config://current"]
    assert [item["name"] for item in prompts] == ["greeting"]
    assert result == "8"
    assert resource == "enabled=true"
    assert any("Hello Codex" in str(message["content"]) for message in prompt)
    assert ping is True


def test_mcp_resource_requires_uri():
    server = MCPServer("test")
    with pytest.raises(ValueError, match="uri"):
        server.add_resource(lambda: "value", uri="")


def test_mcp_context_helpers_validate_and_do_not_mutate_inputs():
    source = {"messages": []}
    parsed = parse_context(source)
    assert source == {"messages": []}
    assert parsed == {"messages": [], "tools": [], "resources": [], "metadata": {}}
    with pytest.raises(ValueError, match="tools"):
        parse_context({"tools": {}})
    with pytest.raises(TypeError, match="messages"):
        create_context(messages="not-a-list")


def test_mcp_transport_validation_and_python_config_command(tmp_path):
    script = tmp_path / "server.py"
    script.write_text("print('server')\n", encoding="utf-8")
    client = MCPClient({
        "transport": "stdio",
        "command": "/custom/python",
        "args": [str(script), "--flag"],
    })
    transport = client.server_source
    assert transport.command == "/custom/python"
    assert transport.args[0] == str(script.resolve())
    assert transport.args[1:] == ["--flag"]

    with pytest.raises(ValueError, match="transport_type"):
        MCPClient("https://example.com/mcp", transport_type="bogus")
    with pytest.raises(ValueError, match="does not support"):
        MCPClient("https://example.com/mcp", transport_type="stdio")
    with pytest.raises(ValueError, match="server_args"):
        MCPClient(str(script), server_args=("--bad",))
    with pytest.raises(ValueError, match="env"):
        MCPClient(str(script), env={"PORT": 8000})
    with pytest.raises(ValueError, match="only supports"):
        MCPClient(str(script), transport_type="http")
    with pytest.raises(ValueError, match="only supports"):
        MCPClient(["python", str(script)], transport_type="sse")
    with pytest.raises(ValueError, match="conflicts"):
        MCPClient({"transport": "stdio", "args": [str(script)]}, transport_type="http")
    with pytest.raises(ValueError, match="command list"):
        MCPClient([])
    with pytest.raises(ValueError, match="list of strings"):
        MCPClient({"transport": "stdio", "args": "server.py"})


def test_mcp_context_state_is_cleaned_when_enter_or_exit_fails(monkeypatch):
    class FailingEnterClient:
        def __init__(self, _source):
            pass

        async def __aenter__(self):
            raise RuntimeError("enter failed")

    monkeypatch.setattr(mcp_client_module, "Client", FailingEnterClient)
    client = MCPClient("https://example.com/mcp")
    with pytest.raises(RuntimeError, match="enter failed"):
        asyncio.run(client.__aenter__())
    assert client.client is None
    assert client._context_manager is None

    class FailingExitClient:
        def __init__(self, _source):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            raise RuntimeError("exit failed")

    monkeypatch.setattr(mcp_client_module, "Client", FailingExitClient)

    async def exercise_exit_failure():
        await client.__aenter__()
        await client.__aexit__(None, None, None)

    with pytest.raises(RuntimeError, match="exit failed"):
        asyncio.run(exercise_exit_failure())
    assert client.client is None
    assert client._context_manager is None
