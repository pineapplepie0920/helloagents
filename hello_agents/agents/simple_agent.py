import re
import json
from typing import Optional

from hello_agents.core.agent import Agent
from hello_agents.core.config import Config
from hello_agents.core.llm import HelloAgentsLLM
from hello_agents.core.message import Message
from hello_agents.tools.registry import ToolRegistry


class SimpleAgent(Agent):

    def __init__(
            self,
            name: str,
            llm: HelloAgentsLLM,
            system_prompt:Optional[str] = None,
            config: Optional[Config] = None,
            tool_registry: Optional[ToolRegistry]= None,
            enable_tool_calling: bool = True
    ):
        super().__init__(name, llm, system_prompt, config)
        self.tool_registry = tool_registry
        self.enable_tool_calling = enable_tool_calling and tool_registry is not None

        print(f"✅ {name} 初始化完成，工具调用：{'启用' if self.enable_tool_calling else '禁用'}")

    def run(self, input_text: str, max_tool_iterations: int = 3, **kwargs) -> str:
        print(f"🤖{self.name} 正在处理： {input_text}")

        # 构建消息列表
        messages = []

        # 添加系统消息（可能包含工具信息）
        enhanced_system_prompt = self.get_enhanced_system_prompt()
        messages.append({"role": "system", "content": enhanced_system_prompt})

        # 添加历史消息
        for msg in self._history:
            messages.append({"role": msg.role, "content": msg.content})

        # 添加当前用户消息
        messages.append({"role": "user", "content": input_text})

        # 如果没有开启工具调用，则使用简单对话逻辑
        if not self.enable_tool_calling:
            response = self.llm.invoke(messages, **kwargs)
            self.add_message(Message(input_text, "user"))
            self.add_message(Message(response, "assistant"))
            print(f"✅{self.name} 响应完成")
            return response

        # 支持多轮工具调用的逻辑
        return self._run_with_tools(messages, input_text, max_tool_iterations, **kwargs)

    def stream_run(self, input_text: str, max_tool_iterations: int = 3, **kwargs) -> str:
        """自定义的流式运行方法"""
        print(f"🌊 {self.name} 开始流式处理: {input_text}")

        messages = []

        messages.append({"role": "system", "content": self.get_enhanced_system_prompt()})

        for msg in self._history:
            messages.append({"role": msg.role, "content": msg.content})

        messages.append({"role": "user", "content": input_text})

        # 流式调用LLM
        full_response = ""
        print("📝 实时响应: ", end="")
        for chunk in self.llm.stream_invoke(messages, **kwargs):
            full_response += chunk
            print(chunk, end="", flush=True)
            yield chunk

        print()  # 换行

        # 保存完整对话到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(full_response, "assistant"))
        print(f"✅ {self.name} 流式响应完成")

    def get_enhanced_system_prompt(self) -> str:
        """构建增强的系统提示词，包含工具信息"""
        base_prompt = self.system_prompt or "你是一个有用的AI助手。"

        if not self.enable_tool_calling or not self.tool_registry:
            return base_prompt

        # 获取工具描述
        tools_description = self.tool_registry.get_tools_description()
        if not tools_description or tools_description == "暂无可用工具":
            return base_prompt

        tools_section = "\n\n## 可用工具\n"
        tools_section += "你可以使用以下工具来帮助回答问题:\n"
        tools_section += tools_description + "\n"

        tools_section += "\n## 工具调用格式\n"
        tools_section += "当需要使用工具时，请使用以下格式:\n"
        tools_section += "`[TOOL_CALL:{tool_name}:{parameters}]`\n"
        tools_section += (
            "例如:`[TOOL_CALL:search:Python编程]` 或 "
            "`[TOOL_CALL:memory:action=search,query=用户信息]`\n\n"
        )
        tools_section += "工具调用结果会自动插入到对话中，然后你可以基于结果继续回答。\n"

        return base_prompt + tools_section

    def _run_with_tools(self, messages: list, input_text: str, max_tool_iterations: int, **kwargs) -> str:
        """支持工具调用的运行逻辑"""
        current_iteration = 0
        final_response = ""

        while current_iteration < max_tool_iterations:
            # 调用LLM
            response = self.llm.invoke(messages, **kwargs)

            # 检查是否有工具调用
            tool_calls = self._parse_tool_calls(response)

            if tool_calls:
                print(f"🔧 检测到 {len(tool_calls)} 个工具调用")
                # 执行所有工具调用并收集结果
                tool_results = []
                clean_response = response

                for call in tool_calls:
                    result = self._execute_tool_call(call['tool_name'], call['parameters'])
                    tool_results.append(result)
                    # 从响应中移除工具调用标记
                    clean_response = clean_response.replace(call['original'], "")

                # 构建包含工具结果的消息
                messages.append({"role": "assistant", "content": clean_response})

                # 添加工具结果
                tool_results_text = "\n\n".join(tool_results)
                messages.append(
                    {"role": "user", "content": f"工具执行结果:\n{tool_results_text}\n\n请基于这些结果给出完整的回答。"})

                current_iteration += 1
                continue

            # 没有工具调用，这是最终回答
            final_response = response
            break

        # 如果超过最大迭代次数，获取最后一次回答
        if current_iteration >= max_tool_iterations and not final_response:
            final_response = self.llm.invoke(messages, **kwargs)

        # 保存到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_response, "assistant"))
        print(f"✅ {self.name} 响应完成")

        return final_response

    def _parse_tool_calls(self, text: str) -> list:
        """Parse markers while respecting nested JSON arrays and quoted `]`."""
        tool_calls = []
        prefix = "[TOOL_CALL:"
        cursor = 0
        while True:
            start = text.find(prefix, cursor)
            if start < 0:
                break
            name_start = start + len(prefix)
            separator = text.find(":", name_start)
            if separator < 0:
                break
            tool_name = text[name_start:separator].strip()
            parameter_start = separator + 1
            square_depth = 0
            curly_depth = 0
            paren_depth = 0
            quote = None
            escaped = False
            end = None
            for index in range(parameter_start, len(text)):
                char = text[index]
                if quote is not None:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == quote:
                        quote = None
                    continue
                if char in {'"', "'"}:
                    quote = char
                elif char == "[":
                    square_depth += 1
                elif char == "]":
                    if square_depth == 0 and curly_depth == 0 and paren_depth == 0:
                        end = index
                        break
                    square_depth = max(0, square_depth - 1)
                elif char == "{":
                    curly_depth += 1
                elif char == "}":
                    curly_depth = max(0, curly_depth - 1)
                elif char == "(":
                    paren_depth += 1
                elif char == ")":
                    paren_depth = max(0, paren_depth - 1)
            if end is None:
                break
            parameters = text[parameter_start:end].strip()
            original = text[start:end + 1]
            if tool_name:
                tool_calls.append({
                    'tool_name': tool_name,
                    'parameters': parameters,
                    'original': original,
                })
            cursor = end + 1

        return tool_calls

    def _execute_tool_call(self, tool_name: str, parameters: str) -> str:
        """执行工具调用"""
        if not self.tool_registry:
            return f"❌ 错误:未配置工具注册表"

        try:
            param_dict = self._parse_tool_parameters(tool_name, parameters)
            result = self.tool_registry.execute_tool(tool_name, param_dict)

            return f"🔧 工具 {tool_name} 执行结果:\n{result}"

        except Exception as e:
            return f"❌ 工具调用失败:{str(e)}"

    def _parse_tool_parameters(self, tool_name: str, parameters: str) -> dict:
        """智能解析工具参数"""
        param_dict = {}
        tool = self.tool_registry.get_tool(tool_name) if self.tool_registry else None

        stripped = parameters.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSON 参数格式错误: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("JSON 工具参数必须是对象")
            param_dict = parsed
        elif '=' in parameters:
            # 格式: key=value 或 action=search,query=Python
            pairs = re.split(r",\s*(?=[A-Za-z_][A-Za-z0-9_]*\s*=)", parameters)
            for pair in pairs:
                if '=' not in pair:
                    raise ValueError(f"无法解析工具参数: {pair}")
                key, value = pair.split('=', 1)
                param_dict[key.strip()] = value.strip()
        else:
            # Let the declared schema determine the scalar input field instead
            # of maintaining a second, divergent tool-name mapping here.
            schema = tool.get_parameters() if tool else []
            input_parameter = next((item for item in schema if item.name == "input"), None)
            required = [item for item in schema if item.required]
            if tool_name == 'memory':
                param_dict = {'action': 'search', 'query': parameters}
            elif input_parameter is not None:
                param_dict = {"input": parameters}
            elif len(required) == 1:
                param_dict = {required[0].name: parameters}
            elif len(schema) == 1:
                param_dict = {schema[0].name: parameters}
            else:
                raise ValueError(f"工具 {tool_name} 需要结构化参数")

        if not tool:
            return param_dict
        parameter_types = {item.name: item.type for item in tool.get_parameters()}
        for key, value in list(param_dict.items()):
            parameter_type = parameter_types.get(key)
            try:
                if parameter_type == "integer":
                    param_dict[key] = int(value)
                elif parameter_type == "number":
                    param_dict[key] = float(value)
                elif parameter_type == "boolean":
                    normalized = str(value).strip().lower()
                    if normalized in {"true", "1", "yes", "on"}:
                        param_dict[key] = True
                    elif normalized in {"false", "0", "no", "off"}:
                        param_dict[key] = False
                    else:
                        raise ValueError(f"无效布尔值: {value}")
                elif parameter_type == "array" and isinstance(value, str):
                    param_dict[key] = [item.strip() for item in value.split("|") if item.strip()]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"参数 {key} 类型错误: {exc}") from exc
        return param_dict

    def add_tool(self, tool) -> None:
        """添加工具到Agent（便利方法）"""
        if not self.tool_registry:
            self.tool_registry = ToolRegistry()
            self.enable_tool_calling = True

        self.tool_registry.register_tool(tool)
        print(f"🔧 工具 '{tool.tool_name}' 已添加")

    def has_tools(self) -> bool:
        """检查是否有可用工具"""
        return self.enable_tool_calling and self.tool_registry is not None

    def remove_tool(self, tool_name: str) -> bool:
        """移除工具（便利方法）"""
        if self.tool_registry:
            return self.tool_registry.unregister(tool_name)
        return False

    def list_tools(self) -> list:
        """列出所有可用工具"""
        if self.tool_registry:
            return self.tool_registry.list_tools()
        return []
