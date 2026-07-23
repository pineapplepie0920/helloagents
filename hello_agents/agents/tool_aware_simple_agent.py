from collections.abc import Callable
from typing import Optional

from hello_agents.agents.simple_agent import SimpleAgent
from hello_agents.core.llm import HelloAgentsLLM
from hello_agents.tools.registry import ToolRegistry


class ToolAwareSimpleAgent(SimpleAgent):
    def __init__(
            self,
            name: str,
            system_prompt: str,
            llm: HelloAgentsLLM,
            tool_registry: Optional[ToolRegistry] = None,
            tool_call_listener: Optional[Callable] = None
    ):
        super().__init__(
            name= name,
            system_prompt= system_prompt,
            llm= llm,
            tool_registry= tool_registry,
        )
        self._tool_call_listener = tool_call_listener

    def _execute_tool_call(self, tool_name: str, parameters: str ) -> str:
        # 解析参数
        parsed_parameters = self._parse_tool_parameters(tool_name, parameters)

        # 调用工具
        result = super()._execute_tool_call(tool_name, parameters)

        # 通知监听器
        if self._tool_call_listener:
            self._tool_call_listener({
                "agent_name": self.name,
                "tool_name": tool_name,
                "parsed_parameters": parsed_parameters,
                "result": result
            })
        return result