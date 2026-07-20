import json
import re
from typing import Any, Callable, Dict

from hello_agents.tools.base import Tool


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}
        self._functions: dict[str, dict[str, Any]] = {}


    def register_tool(self, tool: Tool):
        if tool.tool_name in self._tools:
            print(f"工具{tool.tool_name}已注册,将被覆盖")

        self._tools[tool.tool_name] = tool
        print(f"✅ 工具【{tool.tool_name}】已注册完成。")

    def register_function(self, name: str, description: str, func: Callable[[str], str]):

        if name in self._functions:
            print(f"函数{name}已存在，将被覆盖")

        self._functions[name] = {
            "description": description,
            "func": func
        }
        print(f"✅ 函数【{name}】已注册完成。")

    def get_tools_description(self) -> str:
        descriptions = []

        for tool in self._tools.values():
            schema = ", ".join(
                f"{parameter.name}:{parameter.type}{'*' if parameter.required else ''}"
                for parameter in tool.get_parameters()
            )
            descriptions.append(
                f"- {tool.tool_name}: {tool.description}"
                + (f"；参数 {{{schema}}}（* 为必填）" if schema else "")
            )

        for name, info in self._functions.items():
            descriptions.append(f"- {name}: {info['description']}")

        return "\n".join(descriptions) if descriptions else "暂无可用工具"

    def execute_tool(self, tool_name, parameters):
        if tool_name in self._tools:
            tool = self._tools[tool_name]
            if isinstance(parameters, dict):
                normalized = dict(parameters)
            elif isinstance(parameters, str) and parameters.strip().startswith("{"):
                try:
                    normalized = json.loads(parameters)
                except json.JSONDecodeError as exc:
                    return f"❌ 工具【{tool_name}】JSON参数格式错误: {exc}"
                if not isinstance(normalized, dict):
                    return f"❌ 工具【{tool_name}】JSON参数必须是对象"
            elif isinstance(parameters, str) and "=" in parameters:
                normalized = {}
                pairs = re.split(
                    r",\s*(?=[A-Za-z_][A-Za-z0-9_]*\s*=)",
                    parameters,
                )
                for pair in pairs:
                    if "=" not in pair:
                        return f"❌ 工具【{tool_name}】无法解析参数: {pair}"
                    key, value = pair.split("=", 1)
                    normalized[key.strip()] = value.strip()
            else:
                schema = tool.get_parameters()
                input_parameter = next((item for item in schema if item.name == "input"), None)
                required = [item for item in schema if item.required]
                if input_parameter is not None:
                    normalized = {"input": parameters}
                elif len(required) == 1:
                    normalized = {required[0].name: parameters}
                elif len(schema) == 1:
                    normalized = {schema[0].name: parameters}
                else:
                    return f"❌ 工具【{tool_name}】需要结构化参数"
            try:
                normalized = self._coerce_parameters(tool, normalized)
            except ValueError as exc:
                return f"❌ 工具【{tool_name}】参数错误: {exc}"
            return tool.run(normalized)
        elif tool_name in self._functions:
            func = self._functions[tool_name]["func"]
            return func(parameters)
        else:
            return f"❌ 工具【{tool_name}】未注册"

    def get_tool(self, tool_name):
        if tool_name in self._tools:
            return self._tools[tool_name]
        else:
            print(f"❌ 工具【{tool_name}】未注册")
            return None

    def list_tools(self) -> list:
        return list(self._tools.keys())

    def unregister(self, tool_name):
        return self._tools.pop(tool_name, None) is not None

    @staticmethod
    def _coerce_parameters(tool: Tool, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Coerce textual agent output according to the tool's declared schema."""
        parameter_types = {item.name: item.type for item in tool.get_parameters()}
        normalized = dict(parameters)
        for key, value in list(normalized.items()):
            expected = parameter_types.get(key)
            if not isinstance(value, str) or expected in {None, "string"}:
                continue
            try:
                if expected == "integer":
                    normalized[key] = int(value)
                elif expected == "number":
                    normalized[key] = float(value)
                elif expected == "boolean":
                    boolean = value.strip().lower()
                    if boolean in {"true", "1", "yes", "on"}:
                        normalized[key] = True
                    elif boolean in {"false", "0", "no", "off"}:
                        normalized[key] = False
                    else:
                        raise ValueError(f"{key} 不是有效布尔值")
                elif expected == "array":
                    normalized[key] = [item.strip() for item in value.split("|") if item.strip()]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{key} 类型转换失败: {exc}") from exc
        return normalized
