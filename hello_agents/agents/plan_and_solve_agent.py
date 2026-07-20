# 默认规划器提示词模板
import ast
import re
from typing import Optional, Dict

from hello_agents.core.agent import Agent
from hello_agents.core.config import Config
from hello_agents.core.llm import HelloAgentsLLM
from hello_agents.core.message import Message

DEFAULT_PLANNER_PROMPT = """
你是一个顶级的AI规划专家。你的任务是将用户提出的复杂问题分解成一个由多个简单步骤组成的行动计划。
请确保计划中的每个步骤都是一个独立的、可执行的子任务，并且严格按照逻辑顺序排列。
你的输出必须是一个Python列表，其中每个元素都是一个描述子任务的字符串。

问题: {question}

请严格按照以下格式输出你的计划:
```python
["步骤1", "步骤2", "步骤3", ...]
```
"""

# 默认执行器提示词模板
DEFAULT_EXECUTOR_PROMPT = """
你是一位顶级的AI执行专家。你的任务是严格按照给定的计划，一步步地解决问题。
你将收到原始问题、完整的计划、以及到目前为止已经完成的步骤和结果。
请你专注于解决"当前步骤"，并仅输出该步骤的最终答案，不要输出任何额外的解释或对话。

# 原始问题:
{question}

# 完整计划:
{plan}

# 历史步骤与结果:
{history}

# 当前步骤:
{current_step}

请仅输出针对"当前步骤"的回答:
"""

class Planner:
    def __init__(self, llm_client, prompt_template: Optional[str] = None, system_prompt: Optional[str] = None):
        self.llm_client = llm_client
        self.prompt_template = prompt_template if prompt_template else DEFAULT_PLANNER_PROMPT
        self.system_prompt = system_prompt

    def plan(self,question, **kwargs):
        """
        根据用户问题生成一个行动计划
        :param question: 问题
        :return: 计划
        """
        prompt = self.prompt_template.format(question=question)

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})

        print("---正在生成计划---")

        response_text = self.llm_client.invoke(messages, **kwargs)

        print(f"✅ 计划已生成：\n{response_text}")

        try:
            response_text = response_text.strip()
            if "```" in response_text:
                fenced = response_text.split("```", 2)[1].strip()
                # Accept common language-tagged fences as well as an untagged
                # Python literal list.
                first_line, separator, remainder = fenced.partition("\n")
                plan_str = (
                    remainder.strip()
                    if separator and re.fullmatch(r"[A-Za-z0-9_+-]+", first_line.strip())
                    else fenced
                )
            else:
                start = response_text.find("[")
                end = response_text.rfind("]")
                if start < 0 or end < start:
                    raise ValueError("响应中未找到列表")
                plan_str = response_text[start:end + 1]
            plan = ast.literal_eval(plan_str)
            if not isinstance(plan, list):
                return []
            return [step.strip() for step in plan if isinstance(step, str) and step.strip()]
        except (ValueError, SyntaxError, IndexError) as e:
            print(f"❌ 解析计划时出错：{e}")
            print(f"原始响应：{response_text}")
            return []
        except Exception as e:
            print(f"❌ 解析计划时发生未知错误：{e}")
            return []


class Executor:
    def __init__(self, llm_client, prompt_template: Optional[str] = None, system_prompt: Optional[str] = None):
        self.llm_client = llm_client
        self.prompt_template = prompt_template if prompt_template else DEFAULT_EXECUTOR_PROMPT
        self.system_prompt = system_prompt

    def execute(self, question, plan: list[str], **kwargs):
        """
        根据计划，逐步执行并解决问题
        :param question: 问题
        :param plan: 计划
        :return: 执行结果
        """
        history = ""
        print("\n---正在执行计划---")
        if not plan:
            return "无法执行空计划。"
        for i, step in enumerate(plan):
            print(f"\n-> 正在执行步骤 {i+1}/{len(plan)}: {step}")

            prompt = self.prompt_template.format(
                question=question,
                plan=plan,
                history=history if history else "无",
                current_step = step,
            )

            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            response_text = self.llm_client.invoke(messages, **kwargs)
            history += f"步骤 {i+1}: {step} \n结果：{response_text}\n\n"
            print(f"✅ 步骤 {i+1} 已完成，结果：{response_text}")
        final_answer = response_text
        return final_answer

class PlanAndSolveAgent(Agent):
    def __init__(
            self,
            name:str,
            llm: HelloAgentsLLM,
            system_prompt: Optional[str] = None,
            config: Optional[Config] = None,
            custom_prompts: Optional[Dict[str, str]] = None
    ):
        super().__init__(name, llm, system_prompt, config)
        if custom_prompts:
            planner_prompt = custom_prompts.get("planner")
            executor_prompt = custom_prompts.get("executor")
        else:
            planner_prompt = None
            executor_prompt = None
        self.planner = Planner(self.llm, planner_prompt, system_prompt)
        self.executor = Executor(self.llm, executor_prompt, system_prompt)

    def run(self, input_text:str, **kwargs) -> str:
        """运行agent"""
        print(f"\n--- 开始处理问题 ---\n问题：{input_text}")

        plan = self.planner.plan(input_text, **kwargs)

        # 检查计划是否生成
        if not plan:
            final_answer = "无法生成有效的行动计划，任务终止。"
            print(f"\n--- 任务终止 ---\n{final_answer}")

            # 保存到历史记录
            self.add_message(Message(input_text, "user"))
            self.add_message(Message(final_answer, "assistant"))
            return final_answer

        final_answer = self.executor.execute(input_text, plan, **kwargs)
        print(f"\n--- 任务完成 ---\n最终答案如:{final_answer}")

        # 保存到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_answer, "assistant"))
        return final_answer

if __name__ == '__main__':
    # 加载环境变量
    from dotenv import load_dotenv
    load_dotenv()

    # 创建LLM实例
    llm = HelloAgentsLLM()
    # 创建专门用于数学问题的自定义提示词
    math_prompts = {
        "planner": """
    你是数学问题规划专家。请将数学问题分解为计算步骤:

    问题: {question}

    输出格式:
    python
    ["计算步骤1", "计算步骤2", "求总和"]

    """,
        "executor": """
    你是数学计算专家。请计算当前步骤:

    问题: {question}
    计划: {plan}
    历史: {history}
    当前步骤: {current_step}

    请只输出数值结果:
    """
    }

    # 使用自定义提示词创建数学专用Agent
    math_agent = PlanAndSolveAgent(
        name="数学计算助手",
        llm=llm,
        custom_prompts=math_prompts
    )

    # 测试复杂问题
    question = "一个水果店周一卖出了15个苹果。周二卖出的苹果数量是周一的两倍。周三卖出的数量比周二少了5个。请问这三天总共卖出了多少个苹果？"

    # 测试数学问题
    math_result = math_agent.run(question)
    print(f"数学专用Agent结果: {math_result}")
