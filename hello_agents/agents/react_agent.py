import re
from typing import Optional

from hello_agents.core.agent import Agent
from hello_agents.core.config import Config
from hello_agents.core.llm import HelloAgentsLLM
from hello_agents.core.message import Message
from hello_agents.tools.registry import ToolRegistry

MY_REACT_PROMPT = """你是一个具备推理和行动能力的AI助手。你可以通过思考分析问题，然后调用合适的工具来获取信息，最终给出准确的答案。

## 可用工具
{tools}

## 工作流程
请严格按照以下格式进行回应，每次只能执行一个步骤:

Thought: 分析当前问题，思考需要什么信息或采取什么行动。
Action: 选择一个行动，格式必须是以下之一:
- `{{tool_name}}[{{tool_input}}]` - 调用指定工具
- `Finish[最终答案]` - 当你有足够信息给出最终答案时

## 重要提醒
1. 每次回应必须包含Thought和Action两部分
2. 工具调用的格式必须严格遵循:工具名[参数]
   - 多参数工具请在方括号内使用 JSON 对象，并遵循工具参数说明
   - 例如: `memory[{{"action":"search","query":"用户信息"}}]`
3. 只有当你确信有足够信息回答问题时，才使用Finish
4. 如果工具返回的信息不够，继续使用其他工具或相同工具的不同参数

## 当前任务
**Question:** {question}

## 执行历史
{history}

现在开始你的推理和行动:
"""

class ReActAgent(Agent):
    def __init__(self, name: str, llm: HelloAgentsLLM, tool_registry: ToolRegistry, system_prompt: Optional[str] = None,
                 config: Optional[Config] = None, max_steps: int = 5, custom_prompt: Optional[str] = None):
        super().__init__(name, llm, system_prompt, config)
        self.tool_registry = tool_registry
        self.max_steps = max_steps
        self.current_history = []
        self.prompt_template = custom_prompt if custom_prompt else MY_REACT_PROMPT
        print(f"✅{name}初始化完成，最大步数：{self.max_steps}")

    def run(self, input_text: str, **kwargs):
        self.current_history = []
        current_step = 0

        print(f"\n🤖{self.name}开始处理问题:{input_text}")
        while current_step < self.max_steps:
            current_step += 1
            print(f"\n--- 第{current_step}步 ---")
            # 构建提示词
            tools_description = self.tool_registry.get_tools_description()
            history_str = "\n".join(self.current_history)
            prompt = self.prompt_template.format(
                tools = tools_description,
                question = input_text,
                history = history_str,
            )

            # 调用LLM
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            response_text = self.llm.invoke(messages, **kwargs)

            # 解析结果
            thought, action = self._parse_output(response_text)

            # 检查完成情况
            if action and re.fullmatch(r"Finish\[.*\]", action, re.DOTALL):
                final_answer = self._parse_action_input(action)
                self.add_message(Message(input_text, "user"))
                self.add_message(Message(final_answer, "assistant"))
                return final_answer

            if action:
                tool_name, tool_input = self._parse_action(action)
                if tool_name is None:
                    observation = f"❌ 无法解析 Action: {action}"
                else:
                    observation = self.tool_registry.execute_tool(tool_name, tool_input)
                self.current_history.append(f"Action:{action}")
                self.current_history.append(f"Observation:{observation}")

        # 达到最大步数
        final_answer = f"抱歉，我无法在限定步数（{self.max_steps}）内完成这个任务"
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_answer, "assistant"))
        return final_answer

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
        match = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\[(.*)\]", action_text, re.DOTALL)
        if match:
            return match.group(1), match.group(2)
        return None, None

    def _parse_action_input(self, action_text: str):
        match = re.match(r"^Finish\[(.*)\]$", action_text, re.DOTALL)
        if not match:
            print(f"解析 Finish 异常: {action_text!r}")
            raise ValueError("解析 Finish 异常")

        return match.group(1).strip()
