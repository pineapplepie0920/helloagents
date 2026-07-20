# 加载环境变量
import sys
from pathlib import Path

if __package__ in {None, ""}:
    # Support `python hello_agents/agents/run_agent.py` from any cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hello_agents.agents.simple_agent import SimpleAgent
from hello_agents.core.llm import HelloAgentsLLM
from hello_agents.tools.builtin.calculater import CalculatorTool
from hello_agents.tools.builtin.search import SearchTool
from hello_agents.tools.registry import ToolRegistry

def main() -> None:
    """Run the interactive demo without executing it during module import."""
    from dotenv import load_dotenv
    load_dotenv()

    llm = HelloAgentsLLM()
    basic_agent = SimpleAgent(
        name="基础助手",
        llm=llm,
        system_prompt="你是一个友好的AI助手，请用简洁明了的方式回答问题。"
    )

# response1 = basic_agent.run("你好，请介绍一下自己")
# print(f"基础对话响应: {response1}\n")

# 测试2:带工具的Agent
    print("=== 测试2:工具增强对话 ===")
    tool_registry = ToolRegistry()
    search = SearchTool()
    tool_registry.register_tool(search)

    enhanced_agent = SimpleAgent(
        name="增强助手",
        llm=llm,
        system_prompt="你是一个智能助手，可以使用工具来帮助用户。",
        tool_registry=tool_registry,
        enable_tool_calling=True
    )

    response2 = enhanced_agent.run("2026年7月5日全球热点事件")
    print(f"工具增强响应: {response2}\n")

# # 测试3:流式响应
# print("=== 测试3:流式响应 ===")
# print("流式响应: ", end="")
# for chunk in basic_agent.stream_run("请解释什么是人工智能"):
#     pass  # 内容已在stream_run中实时打印
#
# # 测试4:动态添加工具
# print("\n=== 测试4:动态工具管理 ===")
# print(f"添加工具前: {basic_agent.has_tools()}")
# basic_agent.add_tool(calculator)
# print(f"添加工具后: {basic_agent.has_tools()}")
# print(f"可用工具: {basic_agent.list_tools()}")

# 查看对话历史
    print(f"\n对话历史: {len(basic_agent.get_history())} 条消息")


if __name__ == "__main__":
    main()
