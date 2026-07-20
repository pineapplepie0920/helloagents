"""Agent 协议工具适配层。

本模块提供三种面向 HelloAgents ``Tool`` 接口的适配器：

* ``MCPTool``：通过 FastMCP 客户端调用 MCP 工具、资源和提示词；
* ``A2ATool``：调用本项目自定义的 HTTP/JSON Agent 示例协议；
* ``ANPTool``：管理本项目教学用途的进程内 Agent 网络。

``A2ATool`` 和 ``ANPTool`` 都不是官方 wire protocol 的透明实现。MCPTool
也会把 MCP typed content 转为有长度上限的 Agent 友好文本。
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import os
import threading
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, TypeVar
from urllib.parse import urlsplit

from hello_agents.protocols.a2a.implementation import A2AClient
from hello_agents.protocols.anp.implementation import ANPDiscovery, ANPNetwork, ServiceInfo
from hello_agents.protocols.mcp.client import MCPClient
from hello_agents.tools.base import Tool, ToolParameter


_T = TypeVar("_T")


class MCPTool(Tool):
    """将一个 MCP 服务器适配为同步 HelloAgents 工具。

    服务器可以是 FastMCP 实例，也可以是显式的 stdio 命令列表。每次
    ``run`` 使用一个有界、一次性的客户端会话；因此不要依赖 stdio 服务器
    的进程内状态跨调用保存。构造器默认不启动服务器或访问网络，工具发现
    会在 ``refresh_tools``、``get_expanded_tools`` 或 ``list_tools`` 时发生。

    环境变量只会通过 ``env`` 或 ``env_keys`` 显式传递。不会因为命令名称
    看起来像 GitHub/Slack 服务器，就自动把当前进程中的凭据交给子进程。
    """

    _ACTIONS = {
        "list_tools",
        "call_tool",
        "list_resources",
        "read_resource",
        "list_prompts",
        "get_prompt",
    }

    def __init__(
        self,
        name: str = "mcp",
        description: Optional[str] = None,
        server_command: Optional[List[str]] = None,
        server_args: Optional[List[str]] = None,
        server: Optional[Any] = None,
        auto_expand: bool = True,
        env: Optional[Dict[str, str]] = None,
        env_keys: Optional[List[str]] = None,
        discover_on_init: bool = False,
        operation_timeout: float = 30.0,
        max_result_chars: int = 100_000,
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name 必须是非空字符串")
        if description is not None and not isinstance(description, str):
            raise TypeError("description 必须是字符串")
        if server_command is not None and (
            not isinstance(server_command, list)
            or not server_command
            or not all(isinstance(part, str) and part for part in server_command)
        ):
            raise ValueError("server_command 必须是非空字符串列表")
        if server_args is not None and (
            not isinstance(server_args, list)
            or not all(isinstance(argument, str) for argument in server_args)
        ):
            raise ValueError("server_args 必须是字符串列表")
        if server is not None and server_command is not None:
            raise ValueError("server 与 server_command 不能同时指定")
        if server is not None and server_args:
            raise ValueError("内存服务器不接受 server_args")
        if not isinstance(auto_expand, bool):
            raise TypeError("auto_expand 必须是布尔值")
        if not isinstance(discover_on_init, bool):
            raise TypeError("discover_on_init 必须是布尔值")
        if (
            isinstance(operation_timeout, bool)
            or not isinstance(operation_timeout, (int, float))
            or not math.isfinite(float(operation_timeout))
            or operation_timeout <= 0
        ):
            raise ValueError("operation_timeout 必须是大于 0 的有限数值")
        if isinstance(max_result_chars, bool) or not isinstance(max_result_chars, int) or max_result_chars <= 0:
            raise ValueError("max_result_chars 必须是大于 0 的整数")

        self.server_command = list(server_command) if server_command is not None else None
        self.server_args = list(server_args or [])
        self.server = server
        self.auto_expand = auto_expand
        self.prefix = f"{name}_" if auto_expand else ""
        self.operation_timeout = float(operation_timeout)
        self.max_result_chars = max_result_chars
        self.env = self._prepare_env(env, env_keys)

        self._available_tools: List[Dict[str, Any]] = []
        self._tools_discovered = False
        self._discovery_error: Optional[str] = None
        self._discovery_lock = threading.RLock()

        if self.server is None and self.server_command is None:
            if self.server_args or self.env:
                raise ValueError("内置 MCP 服务器不接受 server_args 或子进程环境变量")
            self.server = self._create_builtin_server()

        if discover_on_init:
            self.refresh_tools()

        super().__init__(
            tool_name=name,
            description=description or self._generate_description(),
        )

    @staticmethod
    def _prepare_env(
        env: Optional[Dict[str, str]],
        env_keys: Optional[List[str]],
    ) -> Dict[str, str]:
        """复制显式环境配置；不扫描或自动转发 ambient 凭据。"""
        if env is not None and (
            not isinstance(env, dict)
            or not all(isinstance(key, str) and isinstance(value, str) for key, value in env.items())
        ):
            raise ValueError("env 必须是字符串到字符串的字典")
        if env_keys is not None and (
            not isinstance(env_keys, list)
            or not all(isinstance(key, str) and key for key in env_keys)
        ):
            raise ValueError("env_keys 必须是非空字符串列表")

        result = {
            key: os.environ[key]
            for key in dict.fromkeys(env_keys or [])
            if key in os.environ
        }
        result.update(dict(env or {}))

        missing = [key for key in dict.fromkeys(env_keys or []) if key not in result]
        if missing:
            raise ValueError(f"缺少显式请求的环境变量: {', '.join(missing)}")
        return result

    @staticmethod
    def _create_builtin_server() -> Any:
        try:
            from fastmcp import FastMCP
        except ImportError as exc:
            raise ImportError("创建内置 MCP 服务器需要 fastmcp>=3.0") from exc

        server = FastMCP("HelloAgents-BuiltinServer")

        @server.tool()
        def add(a: float, b: float) -> float:
            """加法计算器。"""
            return a + b

        @server.tool()
        def subtract(a: float, b: float) -> float:
            """减法计算器。"""
            return a - b

        @server.tool()
        def multiply(a: float, b: float) -> float:
            """乘法计算器。"""
            return a * b

        @server.tool()
        def divide(a: float, b: float) -> float:
            """除法计算器。"""
            if b == 0:
                raise ValueError("除数不能为零")
            return a / b

        @server.tool()
        def greet(name: str = "World") -> str:
            """友好问候。"""
            return f"Hello, {name}! 欢迎使用 HelloAgents MCP 工具！"

        @server.tool()
        def get_system_info() -> dict:
            """返回不含环境变量和主机路径的运行时摘要。"""
            import platform

            return {
                "platform": platform.system(),
                "server_name": "HelloAgents-BuiltinServer",
                "tools_count": 6,
            }

        return server

    def _client_source(self) -> Any:
        source = self.server if self.server is not None else self.server_command
        if source is None:  # pragma: no cover - constructor establishes this invariant
            raise RuntimeError("MCP server source is not configured")
        return source

    def _new_client(self) -> MCPClient:
        # FastMCP stdio transports default to keep_alive=True. This adapter uses
        # one-shot sessions, so explicitly disable it to avoid child processes
        # surviving a closed event loop.
        return MCPClient(
            self._client_source(),
            self.server_args,
            env=self.env,
            keep_alive=False,
            # A stdio server is an external trust boundary. Do not forward its
            # arbitrary stderr (which may include credentials) to the Agent
            # host process. Operators can run the command directly for verbose
            # server diagnostics.
            log_file=Path(os.devnull),
        )

    def _run_async(self, operation: Callable[[], Awaitable[_T]]) -> _T:
        """Run one async operation in an isolated daemon thread with a hard bound."""
        completed = threading.Event()
        result: Dict[str, Any] = {}

        def worker() -> None:
            async def invoke() -> _T:
                return await asyncio.wait_for(operation(), timeout=self.operation_timeout)

            try:
                result["value"] = asyncio.run(invoke())
            except BaseException as exc:  # transfer the failure to the caller thread
                result["error"] = exc
            finally:
                completed.set()

        thread = threading.Thread(target=worker, name="mcp-tool-operation", daemon=True)
        thread.start()
        if not completed.wait(self.operation_timeout + 2.0):
            raise TimeoutError("MCP operation did not stop after cancellation")

        error = result.get("error")
        if error is not None:
            if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
                raise TimeoutError("MCP operation timed out") from error
            if isinstance(error, Exception):
                raise error
            raise RuntimeError("MCP operation was cancelled") from error
        return result["value"]

    @staticmethod
    def _normalize_tool_info(tool: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(tool, dict):
            raise TypeError("MCP tool metadata must be a dictionary")
        name = tool.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("MCP tool metadata contains an invalid name")
        description = tool.get("description", "")
        if description is None:
            description = ""
        if not isinstance(description, str):
            description = str(description)
        schema = tool.get("input_schema", {})
        if schema is None:
            schema = {}
        if not isinstance(schema, dict):
            raise TypeError(f"MCP tool {name!r} has a non-object input schema")
        return {
            "name": name,
            "description": description,
            "input_schema": copy.deepcopy(schema),
        }

    def refresh_tools(self) -> List[Dict[str, Any]]:
        """显式连接服务器并刷新工具元数据；失败时保留可诊断状态。"""
        with self._discovery_lock:
            async def discover() -> List[Dict[str, Any]]:
                async with self._new_client() as client:
                    return await client.list_tools()

            try:
                tools = self._run_async(discover)
                normalized = [self._normalize_tool_info(tool) for tool in tools]
            except Exception as exc:
                self._available_tools = []
                self._tools_discovered = False
                self._discovery_error = type(exc).__name__
                raise RuntimeError(f"MCP 工具发现失败 ({type(exc).__name__})") from exc

            self._available_tools = normalized
            self._tools_discovered = True
            self._discovery_error = None
            return copy.deepcopy(self._available_tools)

    def _discover_tools(self) -> List[Dict[str, Any]]:
        """兼容旧调用点；新代码应使用 ``refresh_tools``。"""
        return self.refresh_tools()

    def _generate_description(self) -> str:
        if not self._available_tools:
            return "MCP 文本适配器：调用工具、读取资源和获取提示词；每次操作使用独立会话。"
        names = ", ".join(tool["name"] for tool in self._available_tools[:10])
        suffix = "…" if len(self._available_tools) > 10 else ""
        return f"MCP 文本适配器，已发现 {len(self._available_tools)} 个工具：{names}{suffix}"

    def get_expanded_tools(self) -> List[Tool]:
        """把已发现的 MCP 工具包装成独立 HelloAgents 工具。"""
        if not self.auto_expand:
            return []
        if not self._tools_discovered:
            self.refresh_tools()

        from hello_agents.tools.builtin.mcp_wrapper_tool import MCPWrappedTool

        expanded = [
            MCPWrappedTool(mcp_tool=self, tool_info=tool_info, prefix=self.prefix)
            for tool_info in copy.deepcopy(self._available_tools)
        ]
        names = [tool.tool_name for tool in expanded]
        if len(names) != len(set(names)):
            raise ValueError("MCP 工具名称规范化后发生冲突，请使用不同前缀或调整服务器工具名")
        return expanded

    def _format_value(self, value: Any) -> str:
        if isinstance(value, str):
            rendered = value
        elif isinstance(value, bytes):
            rendered = value.decode("utf-8", errors="replace")
        else:
            try:
                rendered = json.dumps(value, ensure_ascii=False, default=str, sort_keys=True)
            except (TypeError, ValueError):
                rendered = str(value)
        if len(rendered) <= self.max_result_chars:
            return rendered
        return rendered[: self.max_result_chars] + "\n…[结果已截断]"

    @staticmethod
    def _required_text(parameters: Dict[str, Any], name: str) -> tuple[Optional[str], Optional[str]]:
        value = parameters.get(name)
        if not isinstance(value, str) or not value.strip():
            return None, f"错误：{name} 必须是非空字符串"
        return value.strip(), None

    def run(self, parameters: Dict[str, Any]) -> str:
        """执行一次有超时限制的 MCP 操作，不修改调用者的参数对象。"""
        if not isinstance(parameters, dict):
            return "错误：参数必须是字典"
        request = copy.deepcopy(parameters)

        raw_action = request.get("action")
        if raw_action is None and "tool_name" in request:
            action = "call_tool"
        elif not isinstance(raw_action, str) or not raw_action.strip():
            return "错误：必须指定字符串 action，或提供 tool_name 以调用工具"
        else:
            action = raw_action.strip().lower()

        if action not in self._ACTIONS:
            return f"错误：不支持的操作 '{action}'"

        tool_name = uri = prompt_name = None
        arguments: Dict[str, Any] = {}
        prompt_arguments: Dict[str, Any] = {}
        if action == "call_tool":
            tool_name, error = self._required_text(request, "tool_name")
            if error:
                return error
            arguments = request.get("arguments", {})
            if not isinstance(arguments, dict):
                return "错误：arguments 必须是字典"
        elif action == "read_resource":
            uri, error = self._required_text(request, "uri")
            if error:
                return error
        elif action == "get_prompt":
            prompt_name, error = self._required_text(request, "prompt_name")
            if error:
                return error
            prompt_arguments = request.get("prompt_arguments", {})
            if not isinstance(prompt_arguments, dict):
                return "错误：prompt_arguments 必须是字典"

        async def operate() -> str:
            async with self._new_client() as client:
                if action == "list_tools":
                    tools = [self._normalize_tool_info(tool) for tool in await client.list_tools()]
                    with self._discovery_lock:
                        self._available_tools = copy.deepcopy(tools)
                        self._tools_discovered = True
                        self._discovery_error = None
                    if not tools:
                        return "没有找到可用的工具"
                    lines = [f"找到 {len(tools)} 个工具:"]
                    lines.extend(f"- {tool['name']}: {tool['description']}" for tool in tools)
                    return "\n".join(lines)

                if action == "call_tool":
                    value = await client.call_tool(tool_name, arguments)
                    return f"工具 '{tool_name}' 执行结果:\n{self._format_value(value)}"

                if action == "list_resources":
                    resources = await client.list_resources()
                    if not resources:
                        return "没有找到可用的资源"
                    lines = [f"找到 {len(resources)} 个资源:"]
                    lines.extend(
                        f"- {resource.get('uri', '')}: {resource.get('name', '')}"
                        for resource in resources
                    )
                    return "\n".join(lines)

                if action == "read_resource":
                    value = await client.read_resource(uri)
                    return f"资源 '{uri}' 内容:\n{self._format_value(value)}"

                if action == "list_prompts":
                    prompts = await client.list_prompts()
                    if not prompts:
                        return "没有找到可用的提示词"
                    lines = [f"找到 {len(prompts)} 个提示词:"]
                    lines.extend(
                        f"- {prompt.get('name', '')}: {prompt.get('description', '')}"
                        for prompt in prompts
                    )
                    return "\n".join(lines)

                messages = await client.get_prompt(prompt_name, prompt_arguments)
                lines = [f"提示词 '{prompt_name}':"]
                lines.extend(
                    f"[{message.get('role', '')}] {self._format_value(message.get('content', ''))}"
                    for message in messages
                )
                return "\n".join(lines)

        try:
            return self._format_value(self._run_async(operate))
        except TimeoutError:
            return f"MCP 操作超时（超过 {self.operation_timeout:g} 秒）"
        except Exception as exc:
            # Remote errors may contain bearer tokens, URLs or command lines.
            # Keep the public result stable and avoid echoing raw exception text.
            return f"MCP 操作失败 ({type(exc).__name__})"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="action",
                type="string",
                description="操作: list_tools, call_tool, list_resources, read_resource, list_prompts, get_prompt",
                required=False,
            ),
            ToolParameter(name="tool_name", type="string", description="call_tool 的工具名称", required=False),
            ToolParameter(name="arguments", type="object", description="call_tool 的参数", required=False),
            ToolParameter(name="uri", type="string", description="read_resource 的资源 URI", required=False),
            ToolParameter(name="prompt_name", type="string", description="get_prompt 的提示词名称", required=False),
            ToolParameter(
                name="prompt_arguments",
                type="object",
                description="get_prompt 的参数",
                required=False,
            ),
        ]


class A2ATool(Tool):
    """本项目自定义 HTTP/JSON Agent 示例协议的同步客户端工具。

    该类不实现官方 A2A wire protocol。``auth_token`` 会作为 Bearer token
    交给本项目的 ``A2AClient``，不会作为工具参数暴露给模型。
    """

    def __init__(
        self,
        agent_url: str,
        name: str = "a2a",
        description: Optional[str] = None,
        auth_token: Optional[str] = None,
    ):
        if not isinstance(agent_url, str) or not agent_url.strip():
            raise ValueError("agent_url 必须是非空字符串")
        parsed = urlsplit(agent_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("agent_url 必须是有效的 HTTP(S) URL")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("URL 中不能嵌入凭据，请使用 auth_token")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name 必须是非空字符串")
        if description is not None and not isinstance(description, str):
            raise TypeError("description 必须是字符串")
        if auth_token is not None and (not isinstance(auth_token, str) or not auth_token):
            raise ValueError("auth_token 必须是非空字符串")

        super().__init__(
            tool_name=name,
            description=description or "调用本项目自定义 HTTP/JSON Agent，支持提问和获取元数据。",
        )
        self.agent_url = agent_url.rstrip("/")
        self.auth_token = auth_token

    def run(self, parameters: Dict[str, Any]) -> str:
        if not isinstance(parameters, dict):
            return "错误：参数必须是字典"
        raw_action = parameters.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return "错误：必须指定字符串 action 参数"
        action = raw_action.strip().lower()
        if action not in {"ask", "get_info"}:
            return f"错误：不支持的操作 '{action}'"

        client = A2AClient(self.agent_url, auth_token=self.auth_token)
        try:
            if action == "ask":
                question = parameters.get("question")
                if not isinstance(question, str) or not question.strip():
                    return "错误：question 必须是非空字符串"
                response = client.ask(question.strip())
                if not isinstance(response, str) or response.startswith("Error communicating with agent:"):
                    return "A2A 操作失败 (remote_request_failed)"
                return f"Agent 回答:\n{response}"

            info = client.get_info()
            if not isinstance(info, dict) or "error" in info:
                return "A2A 操作失败 (remote_request_failed)"
            lines = ["Agent 信息:"]
            lines.extend(f"- {key}: {value}" for key, value in info.items())
            return "\n".join(lines)
        except Exception as exc:
            return f"A2A 操作失败 ({type(exc).__name__})"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(name="action", type="string", description="操作: ask, get_info", required=True),
            ToolParameter(name="question", type="string", description="ask 的问题文本", required=False),
        ]


class ANPTool(Tool):
    """教学用途的进程内 Agent 网络管理工具，不实现真实 ANP wire protocol。"""

    _ACTIONS = {
        "register_service",
        "unregister_service",
        "discover_services",
        "add_node",
        "remove_node",
        "connect_nodes",
        "route_message",
        "get_node_info",
        "get_stats",
    }

    def __init__(
        self,
        name: str = "anp",
        description: Optional[str] = None,
        discovery: Optional[ANPDiscovery] = None,
        network: Optional[ANPNetwork] = None,
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name 必须是非空字符串")
        if description is not None and not isinstance(description, str):
            raise TypeError("description 必须是字符串")
        if discovery is not None and not isinstance(discovery, ANPDiscovery):
            raise TypeError("discovery 必须是 ANPDiscovery")
        if network is not None and not isinstance(network, ANPNetwork):
            raise TypeError("network 必须是 ANPNetwork")

        super().__init__(
            tool_name=name,
            description=description or "进程内 Agent 网络示例：服务发现、节点连接和路由计算。",
        )
        self._discovery = discovery or ANPDiscovery()
        self._network = network or ANPNetwork()
        self._state_lock = threading.RLock()

    @staticmethod
    def _text(parameters: Dict[str, Any], name: str, *, required: bool = True) -> tuple[Optional[str], Optional[str]]:
        value = parameters.get(name)
        if value is None and not required:
            return None, None
        if not isinstance(value, str) or not value.strip():
            return None, f"错误：{name} 必须是非空字符串"
        return value.strip(), None

    @staticmethod
    def _object(parameters: Dict[str, Any], name: str) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        value = parameters.get(name, {})
        if not isinstance(value, dict):
            return None, f"错误：{name} 必须是字典"
        return copy.deepcopy(value), None

    def run(self, parameters: Dict[str, Any]) -> str:
        if not isinstance(parameters, dict):
            return "错误：参数必须是字典"
        request = copy.deepcopy(parameters)
        raw_action = request.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return "错误：必须指定字符串 action 参数"
        action = raw_action.strip().lower()
        if action not in self._ACTIONS:
            return f"错误：不支持的操作 '{action}'"

        with self._state_lock:
            try:
                if action == "register_service":
                    service_id, error = self._text(request, "service_id")
                    if error:
                        return error
                    service_type, error = self._text(request, "service_type")
                    if error:
                        return error
                    endpoint, error = self._text(request, "endpoint")
                    if error:
                        return error
                    service_name, error = self._text(request, "service_name", required=False)
                    if error:
                        return error
                    metadata, error = self._object(request, "metadata")
                    if error:
                        return error
                    capabilities = request.get("capabilities", [])
                    if not isinstance(capabilities, list) or not all(
                        isinstance(capability, str) and capability for capability in capabilities
                    ):
                        return "错误：capabilities 必须是非空字符串列表"
                    if self._discovery.get_service(service_id) is not None:
                        return f"错误：服务 '{service_id}' 已存在"
                    service = ServiceInfo(
                        service_id=service_id,
                        service_type=service_type,
                        endpoint=endpoint,
                        service_name=service_name,
                        capabilities=list(capabilities),
                        metadata=metadata,
                    )
                    self._discovery.register_service(service)
                    return f"✅ 已注册服务 '{service_id}'"

                if action == "unregister_service":
                    service_id, error = self._text(request, "service_id")
                    if error:
                        return error
                    if self._discovery.unregister_service(service_id):
                        return f"✅ 已注销服务 '{service_id}'"
                    return f"错误：服务 '{service_id}' 不存在"

                if action == "discover_services":
                    service_type, error = self._text(request, "service_type", required=False)
                    if error:
                        return error
                    filters, error = self._object(request, "filters")
                    if error:
                        return error
                    services = self._discovery.discover_services(service_type, filters or None)
                    if not services:
                        return "没有找到服务"
                    lines = [f"找到 {len(services)} 个服务:"]
                    for service in services:
                        lines.extend(
                            [
                                f"服务ID: {service.service_id}",
                                f"  名称: {service.service_name}",
                                f"  类型: {service.service_type}",
                                f"  端点: {service.endpoint}",
                                f"  能力: {', '.join(service.capabilities)}",
                                f"  元数据: {json.dumps(service.metadata, ensure_ascii=False, default=str)}",
                            ]
                        )
                    return "\n".join(lines)

                if action == "add_node":
                    node_id, error = self._text(request, "node_id")
                    if error:
                        return error
                    endpoint, error = self._text(request, "endpoint")
                    if error:
                        return error
                    metadata, error = self._object(request, "metadata")
                    if error:
                        return error
                    if self._network.get_node_info(node_id) is not None:
                        return f"错误：节点 '{node_id}' 已存在"
                    self._network.add_node(node_id, endpoint, metadata)
                    return f"✅ 已添加节点 '{node_id}'"

                if action == "remove_node":
                    node_id, error = self._text(request, "node_id")
                    if error:
                        return error
                    if self._network.remove_node(node_id):
                        return f"✅ 已移除节点 '{node_id}'"
                    return f"错误：节点 '{node_id}' 不存在"

                if action == "connect_nodes":
                    from_node, error = self._text(request, "from_node")
                    if error:
                        return error
                    to_node, error = self._text(request, "to_node")
                    if error:
                        return error
                    if self._network.get_node_info(from_node) is None:
                        return f"错误：节点 '{from_node}' 不存在"
                    if self._network.get_node_info(to_node) is None:
                        return f"错误：节点 '{to_node}' 不存在"
                    self._network.connect_nodes(from_node, to_node)
                    return f"✅ 已连接节点 '{from_node}' -> '{to_node}'"

                if action == "route_message":
                    from_node, error = self._text(request, "from_node")
                    if error:
                        return error
                    to_node, error = self._text(request, "to_node")
                    if error:
                        return error
                    message, error = self._object(request, "message")
                    if error:
                        return error
                    path = self._network.route_message(from_node, to_node, message)
                    return f"消息路由路径: {' -> '.join(path)}" if path else "无法找到路由路径"

                if action == "get_node_info":
                    node_id, error = self._text(request, "node_id")
                    if error:
                        return error
                    info = self._network.get_node_info(node_id)
                    if info is None:
                        return f"错误：节点 '{node_id}' 不存在"
                    return json.dumps(info, ensure_ascii=False, default=str, sort_keys=True)

                stats = self._network.get_network_stats()
                stats["registered_services"] = len(self._discovery.list_all_services())
                return "网络统计:\n" + "\n".join(f"- {key}: {value}" for key, value in stats.items())
            except Exception as exc:
                return f"ANP 操作失败 ({type(exc).__name__})"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="action",
                type="string",
                description=(
                    "操作: register_service, unregister_service, discover_services, add_node, "
                    "remove_node, connect_nodes, route_message, get_node_info, get_stats"
                ),
                required=True,
            ),
            ToolParameter(name="service_id", type="string", description="服务 ID", required=False),
            ToolParameter(name="service_type", type="string", description="服务类型", required=False),
            ToolParameter(name="service_name", type="string", description="服务显示名称", required=False),
            ToolParameter(name="endpoint", type="string", description="服务或节点端点", required=False),
            ToolParameter(name="capabilities", type="array", description="服务能力列表", required=False),
            ToolParameter(name="filters", type="object", description="服务元数据过滤条件", required=False),
            ToolParameter(name="node_id", type="string", description="节点 ID", required=False),
            ToolParameter(name="from_node", type="string", description="源节点 ID", required=False),
            ToolParameter(name="to_node", type="string", description="目标节点 ID", required=False),
            ToolParameter(name="message", type="object", description="路由消息（当前仅参与路由计算）", required=False),
            ToolParameter(name="metadata", type="object", description="服务或节点元数据", required=False),
        ]
