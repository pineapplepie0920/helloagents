from abc import ABC, abstractmethod
from typing import Optional

from hello_agents.core.config import Config
from hello_agents.core.llm import HelloAgentsLLM
from hello_agents.core.message import Message


class Agent(ABC):
    """AGENT 基类"""
    def __init__(
            self,
            name: str,
            llm: HelloAgentsLLM,
            system_prompt: Optional[str] = None,
            config: Optional[Config] = None,
    ):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.config = config or Config()
        self._history : list[Message] = []

    @abstractmethod
    def run(self, input_text:str, **kwargs) -> str:
        """运行agent"""
        pass

    def add_message(self, message: Message) -> None:
        """添加消息到历史记录"""
        self._history.append(message)
        max_length = self.config.max_history_length
        if max_length <= 0:
            self._history.clear()
        elif len(self._history) > max_length:
            del self._history[:-max_length]

    def clear_history(self) -> None:
        """清空历史记录"""
        self._history.clear()

    def get_history(self) -> list[Message]:
        """获取历史记录"""
        return self._history.copy()

    def __str__(self) -> str:
        return f"Agent(name={self.name}, provider={self.llm.provider})"
