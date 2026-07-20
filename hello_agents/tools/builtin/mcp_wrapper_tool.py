"""把单个远程 MCP 工具安全地适配为 HelloAgents ``Tool``。"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from hello_agents.tools.base import Tool, ToolParameter

if TYPE_CHECKING:
    from hello_agents.tools.builtin.protocol_tools import MCPTool


class MCPWrappedTool(Tool):
    """保留 MCP JSON Schema、但以 HelloAgents 同步接口调用远程工具。"""

    _SUPPORTED_TYPES = {"string", "integer", "number", "boolean", "array", "object"}
    _MAX_DESCRIPTION_CHARS = 2_000

    def __init__(
        self,
        mcp_tool: "MCPTool",
        tool_info: Dict[str, Any],
        prefix: str = "",
    ):
        if not callable(getattr(mcp_tool, "run", None)):
            raise TypeError("mcp_tool 必须提供可调用的 run 方法")
        if not isinstance(tool_info, dict):
            raise TypeError("tool_info 必须是字典")
        if not isinstance(prefix, str):
            raise TypeError("prefix 必须是字符串")

        source_name = tool_info.get("name")
        if not isinstance(source_name, str) or not source_name.strip():
            raise ValueError("MCP 工具必须提供非空 name")

        raw_schema = tool_info.get("input_schema", {})
        if raw_schema is None:
            raw_schema = {}
        if not isinstance(raw_schema, dict):
            raise TypeError("MCP input_schema 必须是字典")

        self.mcp_tool = mcp_tool
        self.tool_info = copy.deepcopy(tool_info)
        self.mcp_tool_name = source_name
        self._input_schema = self._normalize_input_schema(raw_schema)
        self._parameters = self._parse_input_schema(self._input_schema)

        public_name = self._normalize_public_name(f"{prefix}{source_name}")
        raw_description = tool_info.get("description") or f"MCP 工具: {source_name}"
        if not isinstance(raw_description, str):
            raw_description = str(raw_description)
        cleaned_description = " ".join(raw_description.split())[: self._MAX_DESCRIPTION_CHARS]
        description = f"远程 MCP 工具（描述来自已配置服务器）: {cleaned_description}"

        super().__init__(tool_name=public_name, description=description)

    @staticmethod
    def _normalize_public_name(name: str) -> str:
        """生成兼容 function calling 的稳定名称，并用摘要避免截断碰撞。"""
        normalized = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_-")
        if not normalized:
            normalized = "mcp_tool"
        if len(normalized) <= 64:
            return normalized
        digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:10]
        return f"{normalized[:53]}_{digest}"

    @classmethod
    def _normalize_input_schema(cls, schema: Dict[str, Any]) -> Dict[str, Any]:
        normalized = copy.deepcopy(schema)
        if not normalized:
            normalized = {"type": "object", "properties": {}}
        schema_type = normalized.get("type")
        if schema_type is None:
            normalized["type"] = "object"
        elif schema_type != "object":
            raise ValueError("MCP input_schema 顶层 type 必须是 object")

        properties = normalized.setdefault("properties", {})
        if not isinstance(properties, dict):
            raise TypeError("MCP input_schema.properties 必须是字典")
        required = normalized.setdefault("required", [])
        if not isinstance(required, list) or not all(isinstance(name, str) for name in required):
            raise TypeError("MCP input_schema.required 必须是字符串列表")
        unknown_required = set(required) - set(properties)
        if unknown_required:
            raise ValueError(f"required 引用了未声明参数: {sorted(unknown_required)}")
        return normalized

    @classmethod
    def _summary_type(cls, schema: Any) -> str:
        if not isinstance(schema, dict):
            return "string"
        schema_type = schema.get("type")
        if isinstance(schema_type, str) and schema_type in cls._SUPPORTED_TYPES:
            return schema_type
        if isinstance(schema_type, list):
            candidates = [item for item in schema_type if item in cls._SUPPORTED_TYPES]
            if candidates:
                return candidates[0]
        for keyword in ("anyOf", "oneOf", "allOf"):
            variants = schema.get(keyword)
            if isinstance(variants, list):
                candidates = {
                    cls._summary_type(variant)
                    for variant in variants
                    if isinstance(variant, (dict, bool))
                }
                if len(candidates) > 1:
                    # ToolParameter cannot express unions. A string summary is
                    # the least destructive choice for legacy text parsers;
                    # to_openai_schema still publishes the exact union schema.
                    return "string"
                for variant in variants:
                    candidate = cls._summary_type(variant)
                    if candidate in cls._SUPPORTED_TYPES:
                        return candidate
        if "properties" in schema:
            return "object"
        if "items" in schema:
            return "array"
        return "string"

    @classmethod
    def _parse_input_schema(cls, input_schema: Dict[str, Any]) -> List[ToolParameter]:
        properties = input_schema["properties"]
        required_fields = set(input_schema["required"])
        parameters: List[ToolParameter] = []
        for param_name, param_info in properties.items():
            if not isinstance(param_name, str) or not param_name:
                raise ValueError("MCP 参数名称必须是非空字符串")
            if not isinstance(param_info, (dict, bool)):
                raise TypeError(f"参数 {param_name!r} 的 schema 必须是字典或布尔值")
            details = param_info if isinstance(param_info, dict) else {}
            description = details.get("description", "")
            if not isinstance(description, str):
                description = str(description)
            parameters.append(
                ToolParameter(
                    name=param_name,
                    type=cls._summary_type(details),
                    description=description,
                    required=param_name in required_fields,
                    default=copy.deepcopy(details.get("default")),
                )
            )
        return parameters

    def get_parameters(self) -> List[ToolParameter]:
        """返回深拷贝，避免调用方篡改包装器内部 schema 摘要。"""
        return [parameter.model_copy(deep=True) for parameter in self._parameters]

    def to_openai_schema(self) -> Dict[str, Any]:
        """发布完整 MCP JSON Schema，而不是 ToolParameter 的有损摘要。"""
        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": self.description,
                "parameters": copy.deepcopy(self._input_schema),
            },
        }

    @staticmethod
    def _json_type_matches(value: Any, expected: str) -> bool:
        checks = {
            "null": lambda item: item is None,
            "boolean": lambda item: isinstance(item, bool),
            "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
            "number": lambda item: (
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
            ),
            "string": lambda item: isinstance(item, str),
            "array": lambda item: isinstance(item, list),
            "object": lambda item: isinstance(item, dict),
        }
        checker = checks.get(expected)
        return True if checker is None else checker(value)

    @classmethod
    def _validate_value(cls, value: Any, schema: Any, path: str, depth: int = 0) -> Optional[str]:
        if depth > 20:
            return f"{path} schema 嵌套过深"
        if schema is True or schema == {}:
            return None
        if schema is False:
            return f"{path} 不允许任何值"
        if not isinstance(schema, dict):
            return f"{path} schema 无效"

        for keyword in ("allOf", "anyOf", "oneOf"):
            variants = schema.get(keyword)
            if variants is None:
                continue
            if not isinstance(variants, list) or not variants:
                return f"{path}.{keyword} schema 无效"
            results = [cls._validate_value(value, variant, path, depth + 1) for variant in variants]
            matches = sum(result is None for result in results)
            if keyword == "allOf" and matches != len(variants):
                return next(result for result in results if result is not None)
            if keyword == "anyOf" and matches == 0:
                return f"{path} 不匹配 anyOf 中的任何类型"
            if keyword == "oneOf" and matches != 1:
                return f"{path} 必须只匹配 oneOf 中的一种类型"

        expected = schema.get("type")
        if isinstance(expected, str):
            expected_types = [expected]
        elif isinstance(expected, list) and all(isinstance(item, str) for item in expected):
            expected_types = expected
        elif expected is None:
            expected_types = []
        else:
            return f"{path}.type schema 无效"
        if expected_types and not any(cls._json_type_matches(value, item) for item in expected_types):
            return f"{path} 类型不匹配，期望 {'/'.join(expected_types)}"

        if "enum" in schema:
            enum = schema["enum"]
            if not isinstance(enum, list) or value not in enum:
                return f"{path} 不在允许的枚举值中"

        if isinstance(value, str):
            if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
                return f"{path} 长度小于 minLength"
            if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
                return f"{path} 长度超过 maxLength"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
                return f"{path} 小于 minimum"
            if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
                return f"{path} 大于 maximum"
        if isinstance(value, list):
            if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
                return f"{path} 元素数量小于 minItems"
            if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
                return f"{path} 元素数量超过 maxItems"
            if "items" in schema:
                for index, item in enumerate(value):
                    error = cls._validate_value(item, schema["items"], f"{path}[{index}]", depth + 1)
                    if error:
                        return error
        if isinstance(value, dict):
            properties = schema.get("properties", {})
            if properties is not None and not isinstance(properties, dict):
                return f"{path}.properties schema 无效"
            required = schema.get("required", [])
            if not isinstance(required, list):
                return f"{path}.required schema 无效"
            for required_name in required:
                if required_name not in value:
                    return f"{path}.{required_name} 是必填参数"
            if schema.get("additionalProperties") is False:
                unknown = set(value) - set(properties or {})
                if unknown:
                    return f"{path} 包含未声明参数: {sorted(unknown)}"
            for name, item in value.items():
                if name in (properties or {}):
                    error = cls._validate_value(item, properties[name], f"{path}.{name}", depth + 1)
                    if error:
                        return error
        return None

    def run(self, params: Dict[str, Any]) -> str:
        if not isinstance(params, dict):
            return "错误：MCP 工具参数必须是字典"
        arguments = copy.deepcopy(params)
        error = self._validate_value(arguments, self._input_schema, "arguments")
        if error:
            return f"错误：参数验证失败: {error}"

        request = {
            "action": "call_tool",
            "tool_name": self.mcp_tool_name,
            "arguments": arguments,
        }
        try:
            result = self.mcp_tool.run(request)
            return result if isinstance(result, str) else str(result)
        except Exception as exc:
            return f"MCP 包装工具调用失败 ({type(exc).__name__})"
