from abc import ABC, abstractmethod
from typing import Dict, Any, List, Callable

from pydantic import BaseModel


def tool_action(name: str = None, description: str = None):
    """装饰器：标记一个方法为可展开的工具 action

    用法:
        @tool_action("memory_add", "添加新记忆")
        def _add_memory(self, content: str, importance: float = 0.5) -> str:
            '''添加记忆

            Args:
                content: 记忆内容
                importance: 重要性分数
            '''
            ...

    Args:
        name: 工具名称（如果不提供，从方法名自动生成）
        description: 工具描述（如果不提供，从 docstring 提取）
    """
    def decorator(func: Callable):
        func._is_tool_action = True
        func._tool_name = name
        func._tool_description = description
        return func
    return decorator


class ToolParameter(BaseModel):
    name: str
    description: str
    type: str
    required: bool = True
    default: Any = None


class Tool(ABC):

    def __init__(self, tool_name: str, description: str):
        self.tool_name = tool_name
        self.description = description

    @abstractmethod
    def run(self, parameters: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    def get_parameters(self) -> List[ToolParameter]:
        pass

    def validate_parameters(self, parameters: Dict[str, Any]) -> bool:
        """Validate the common ToolParameter contract without mutating input."""
        if not isinstance(parameters, dict):
            return False

        type_checks = {
            "string": lambda value: isinstance(value, str),
            "integer": lambda value: isinstance(value, int) and not isinstance(value, bool),
            "number": lambda value: isinstance(value, (int, float)) and not isinstance(value, bool),
            "boolean": lambda value: isinstance(value, bool),
            "array": lambda value: isinstance(value, list),
            "object": lambda value: isinstance(value, dict),
        }

        for parameter in self.get_parameters():
            value = parameters.get(parameter.name)
            if parameter.required and (value is None or value == ""):
                return False
            if value is not None:
                checker = type_checks.get(parameter.type)
                if checker and not checker(value):
                    return False
        return True

    def to_openai_schema(self) -> Dict[str, Any]:
        """转换为 OpenAI function calling schema 格式

        用于 FunctionCallAgent，使工具能够被 OpenAI 原生 function calling 使用

        Returns:
            符合 OpenAI function calling 标准的 schema
        """
        parameters = self.get_parameters()

        # 构建properties
        properties = {}
        required = []

        for parameter in parameters:
            # 基础属性定义
            prop = {
                "type": parameter.type,
                "description": parameter.description,
            }

            if parameter.default is not None:
                prop["description"] = f"{parameter.description} (default: {parameter.default})"

            # 如果是数组类型，添加items 定义
            if parameter.type == "array":
                prop["items"] = {"type": "string"}

            properties[parameter.name] = prop

            if parameter.required:
                required.append(parameter.name)

        return {
            "type": "function",
            "function": {
                "name": self.tool_name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                }
            }
        }
