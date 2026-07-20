from typing import List, Dict, Any, Optional

from hello_agents.core.agent import Agent
from hello_agents.core.config import Config
from hello_agents.core.llm import HelloAgentsLLM
from hello_agents.core.message import Message

DEFAULT_PROMPTS = {
    "initial": """
请根据以下要求完成任务:

任务: {task}

请提供一个完整、准确的回答。
""",
    "reflect": """
请仔细审查以下回答，并找出可能的问题或改进空间:

# 原始任务:
{task}

# 当前回答:
{content}

请分析这个回答的质量，指出不足之处，并提出具体的改进建议。
如果回答已经很好，请回答"无需改进"。
""",
    "refine": """
请根据反馈意见改进你的回答:

# 原始任务:
{task}

# 上一轮回答:
{last_attempt}

# 反馈意见:
{feedback}

请提供一个改进后的回答。
"""
}

class Memory:
    def __init__(self):
        self.records: List[Dict[str, Any]] =[]

    def add_record(self, record_type:str, content:str):
        """
        增加记忆
        :param record_type: 记录的类型('execution' 或 'reflection')
        :param content: 记录的具体内容(例如：生成的代码或反思的反馈)
        :return: None
        """
        record = {"type":record_type, "content":content}
        self.records.append(record)


    def get_trajectory(self) -> str:
        """
        将所以的记录格式化为一个连贯的文本，用于构建提示词
        :return: 记忆文本
        """
        trajectory_parts = []
        for record in self.records:
            if record["type"] == "execution":
                trajectory_parts.append(f"--- 上一轮尝试(代码) ---\n{record['content']}")
            elif record["type"] == "reflection":
                trajectory_parts.append(f"--- 反思的反馈 ---\n{record['content']}")

        return "\n\n".join(trajectory_parts)

    def get_last_execution(self):
        """
        获取最近的一次执行结果，不存在则返回None
        :return: 执行结果 ｜ NONE
        """
        for record in reversed(self.records):
            if record["type"] == "execution":
                return record["content"]
        return ""

class ReflectionAgent(Agent):
    def __init__(
            self,
            name: str,
            llm: HelloAgentsLLM,
            system_prompt: Optional[str] = None,
            config: Optional[Config] = None,
            max_iterations: int = 5,
            custom_prompts: Optional[Dict[str, str]] = None
    ):
        super().__init__(name, llm, system_prompt, config)
        self.max_iterations = max_iterations
        self.memory = Memory()
        self.prompt_template = custom_prompts if custom_prompts else DEFAULT_PROMPTS

    def _get_llm_response(self, prompt: str, **kwargs) -> str:
        """一个辅助方法，用于调用LLM并获取完整的流式响应。"""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        response_text = self.llm.invoke(messages=messages, **kwargs) or ""
        return response_text

    def run(self, input_text: str, **kwargs):
        # A run is an independent reflection trajectory. Reusing old executions
        # here can leak one task into the next one.
        self.memory = Memory()
        print(f"\n--- 开始处理任务 ---\n任务：{input_text}")

        print("\n--- 正在进行初次尝试 ---")
        initial_prompt = self.prompt_template["initial"].format(task = input_text)
        initial_response = self._get_llm_response(initial_prompt, **kwargs)

        self.memory.add_record("execution", initial_response)

        for iteration in range(self.max_iterations):
            print(f"\n--- 第 {iteration+1}/{self.max_iterations} 轮迭代---")

            print("\n->正在进行反思...")
            content = self.memory.get_last_execution()
            reflect_prompt = self.prompt_template["reflect"].format(
                task=input_text,
                content=content
            )
            feedback = self._get_llm_response(reflect_prompt, **kwargs)
            self.memory.add_record("reflection", feedback)

            if "无需改进" in feedback:
                print("\n✅反思认为当前代码已无需改进，任务完成。")
                break

            print("\n ->正在进行优化...")
            refine_prompt = self.prompt_template["refine"].format(
                task=input_text,
                last_attempt=content,
                feedback=feedback
            )
            refine_content = self._get_llm_response(refine_prompt, **kwargs)
            self.memory.add_record("execution", refine_content)

        final_content = self.memory.get_last_execution()
        print(f"\n--- 任务完成 ---\n最终结果：\n\n{final_content}")

        # 保存到历史记录
        self.add_message(Message(input_text, "user"))
        self.add_message(Message(final_content, "assistant"))

        return final_content
