from typing import List, Dict, Any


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
                trajectory_parts.append("--- 反思的反馈 ---\n{record['content']}")

        return "\n\n".join(trajectory_parts)

    def get_last_execution(self):
        """
        获取最近的一次执行结果，不存在则返回None
        :return: 执行结果 ｜ NONE
        """
        for record in self.records:
            if record["type"] == "execution":
                return record["content"]
        return None
