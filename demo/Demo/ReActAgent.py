import re

from loguru import logger

from demo.Demo.HelloAgentsLLM import HelloAgentsLLM
from demo.Demo.ToolExecutor import ToolExecutor
from demo.Demo.Tools import search

# ReAct 提示词模板
REACT_PROMPT_TEMPLATE = """
请注意，你是一个有能力调用外部工具的智能助手。

可用工具如下:
{tools}

请严格按照以下格式进行回应:

Thought: 你的思考过程，用于分析问题、拆解任务和规划下一步行动。
Action: 你决定采取的行动，必须是以下格式之一:
- `{{tool_name}}[{{tool_input}}]`:调用一个可用工具。
- `Finish[最终答案]`:当你认为已经获得最终答案时。
- 当你收集到足够的信息，能够回答用户的最终问题时，你必须在Action:字段后使用 Finish[最终答案] 来输出最终答案。

现在，请开始解决以下问题:
Question: {question}
History: {history}
"""


class ReActAgent:
    def __init__(self, llm_agent: HelloAgentsLLM, tool_executor: ToolExecutor, max_steps: int=5) :
        self.tool_executor = tool_executor
        self.llm_agent = llm_agent
        self.max_steps = max_steps
        self.history = []

    def _parse_output(self, text: str):
        """
        解析 LLM 输出
        :param text:LLM 输出
        :return: 解析结果
        """
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)

        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        return thought, action

    def _parse_action(self, action_text: str):
        """
        解析Action字符串，提取工具名称和输入。
        :param action_text: Action字符串
        :return: 解析结果
        """
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return None, None

    def run(self, question: str):
        """
        运行ReAct智能体来回答问题
        :param question: 问题
        :return: 答案
        """
        self.history = []
        current_step = 0
        while current_step < self.max_steps:
            current_step += 1
            logger.info(f"---第 {current_step} 步---")
            tools_desc = self.tool_executor.get_available_tools()
            history_str = "\n".join(self.history)
            prompt_str = REACT_PROMPT_TEMPLATE.format(
                tools=tools_desc,
                question=question,
                history=history_str
            )

            messages = [
                {"role": "user", "content": prompt_str}
            ]
            response = self.llm_agent.think(messages=messages)

            if not response:
                logger.error("错误：LLM未能返回有效响应。")
                break

            thought, action = self._parse_output(response)
            if thought:
                print(f"🤔思考:{thought}")

            if not action:
                print("未能解析出有效的Action，流程终止。")
                break
            if action.startswith("Finish"):
                # 如果是Finish指令，提取最终答案并结束
                match = re.match(r"^Finish\[(.*)\]$", action, re.DOTALL)
                if not match:
                    print(f"解析 Finish 异常: {action!r}")
                    break

                final_answer = match.group(1).strip()
                print(f"🎉最终答案：{final_answer}")
                return final_answer

            tool_name, tool_input = self._parse_action(action)
            if not tool_name or not tool_input:
                print("解析Action异常")
                continue

            print(f"🎬行动：{tool_name}[{tool_input}]")

            tool_function = self.tool_executor.get_tool(tool_name)
            if not tool_function:
                observation = f"错误：未找到名为 '{tool_name}' 的工具。"
            else:
                observation = tool_function(tool_input)

            print(f"👀观察： {observation}")

            self.history.append(f"Action: {action}")
            self.history.append(f"Observation:{observation}")

        print("以达到最大步数，流程终止。")
        return None

if __name__ == '__main__':
    agent = ReActAgent(HelloAgentsLLM(), tool_executor=ToolExecutor(), max_steps=10)
    search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的工具时，应使用此工具。"
    agent.tool_executor.register_tool("search", search_description, search)
    agent.run("苹果公司预计什么时候会推出搭载M6芯片的电脑，mac mini是否会跳过M5，直接搭载M6")