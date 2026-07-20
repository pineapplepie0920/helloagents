from typing import Dict, Callable, Any

from dotenv import load_dotenv
from loguru import logger
from Tools import search

load_dotenv()

class ToolExecutor:
    """
    一个工具执行器，负责管理和执行工具
    """

    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}

    def register_tool(self, name: str, description: str, func: Callable):
        """
        向工具箱中注册一个新工具
        :param name: 工具名称
        :param description: 工具描述
        :param func: 工具
        :return: None
        """
        if name in self.tools:
            logger.warning(f"工具 '{name}' 已存在，将被覆盖")
        self.tools[name] = {
            "description": description,
            "func": func,
        }
        logger.info(f"工具 '{name}' 已注册")

    def get_tool(self, name: str) -> Callable:
        """
        根据名称获取工具的执行函数
        :param name: 名称
        :return: 函数
        """
        if name in self.tools:
            return self.tools[name].get("func")
        else:
            raise ValueError(f"工具 '{name}' 未注册 ")

    def get_available_tools(self) -> str:
        """
        获取所有可用工具的格式化描述字符串
        :return: 描述字符串
        """
        return "\n".join([
            f"- {name}: {info['description']}" for name, info in self.tools.items()
        ])

if __name__ == '__main__':
    tool_executor = ToolExecutor()
    search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的工具时，应使用此工具。"
    tool_executor.register_tool("search", search_description, search)

    logger.info("---可用的工具---")
    logger.info(tool_executor.get_available_tools())

    logger.info("---执行 Action：Search['英伟达最新的GPU型号是什么'] ---")
    tool_name = "search"
    tool_input = "英伟达最新的GPU型号是什么"
    tool_function = tool_executor.get_tool(tool_name)
    if tool_function:
        Observation = tool_function(tool_input)
        logger.info("---观察(Observation)---")
        logger.info(Observation)
    else:
        logger.error(f"错误：未找到名为 '{tool_name}' 的工具。")