import threading

from loguru import logger

from app.config import get_settings
from hello_agents.tools.builtin.protocol_tools import MCPTool

_amap_mcp_tool = None
_amap_mcp_lock = threading.Lock()

def get_amap_mcp_tool() -> MCPTool:
    global _amap_mcp_tool
    if _amap_mcp_tool is not None:
        return _amap_mcp_tool

    with _amap_mcp_lock:
        if _amap_mcp_tool is not None:
            return _amap_mcp_tool
        settings = get_settings()
        if not settings.amap_api_key:
            raise RuntimeError("AMAP_API_KEY 未配置")

        _amap_mcp_tool = MCPTool(
            name="amap",
            server_command=["uvx"],
            server_args=["amap-mcp-server"],
            env={"AMAP_MAPS_API_KEY": settings.amap_api_key},
            auto_expand=True,
            discover_on_init=True,
            operation_timeout=settings.amap_operation_timeout,
        )
        logger.info("高德地图 MCP 初始化成功，共发现 {} 个工具", len(_amap_mcp_tool._available_tools))
        return _amap_mcp_tool


class AmapService:
    def __init__(self):
        self.mcp_tool = get_amap_mcp_tool()



if __name__ == '__main__':
    get_amap_mcp_tool()
