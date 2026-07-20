from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Dict, Any, List, TYPE_CHECKING

try:
    import tiktoken
except ImportError:  # Context building still has a deterministic coarse fallback.
    tiktoken = None

from hello_agents.core.message import Message

if TYPE_CHECKING:
    from hello_agents.tools.builtin.memory_tool import MemoryTool
    from hello_agents.tools.builtin.rag_tool import RAGTool


@dataclass
class ContextPacket:
    """候选信息包

        Attributes:
            content: 信息内容
            timestamp: 时间戳
            token_count: Token 数量
            relevance_score: 相关性分数(0.0-1.0)
            metadata: 可选的元数据
        """

    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    token_count: int = 0
    relevance_score: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """ 初始化后处理 """
        if not isinstance(self.content, str):
            raise TypeError("ContextPacket.content must be a string")
        if not isinstance(self.timestamp, datetime):
            raise TypeError("ContextPacket.timestamp must be a datetime")
        if self.token_count < 0:
            raise ValueError("ContextPacket.token_count must not be negative")
        if not math.isfinite(float(self.relevance_score)):
            raise ValueError("ContextPacket.relevance_score must be finite")
        # 确保相关性分数在有效范围内
        self.relevance_score = max(0.0, min(1.0, self.relevance_score))

        """自动计算token数"""
        if self.token_count == 0:
            self.token_count = count_tokens(self.content)

@dataclass
class ContextConfig:

    max_tokens: int = 3000
    reserve_ratio: float = 0.2
    min_relevance: float = 0.1
    enable_compress: bool = True
    recency_weight: float = 0.3
    relevance_weight: float = 0.7

    def __post_init__(self):
        numeric_values = (
            self.reserve_ratio,
            self.min_relevance,
            self.recency_weight,
            self.relevance_weight,
        )
        if not all(math.isfinite(float(value)) for value in numeric_values):
            raise ValueError("context ratios and weights must be finite")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be greater than 0")
        if not 0.0 <= self.reserve_ratio < 1.0:
            raise ValueError("reserve_ratio must be between 0 (inclusive) and 1 (exclusive)")
        if not 0.0 <= self.min_relevance <= 1.0:
            raise ValueError("min_relevance must be between 0 and 1")
        if self.recency_weight < 0 or self.relevance_weight < 0:
            raise ValueError("context weights must not be negative")
        if abs(self.recency_weight + self.relevance_weight - 1.0) >= 1e-6:
            raise ValueError("recency_weight + relevance_weight must be 1.0")

class ContextBuilder:

    def __init__(
            self,
            memory_tool: Optional[MemoryTool] = None,
            rag_tool: Optional[RAGTool] = None,
            config: Optional[ContextConfig] = None,
    ):
        self.memory_tool = memory_tool
        self.rag_tool = rag_tool
        self.config = config or ContextConfig()
        self._encoding = tiktoken.get_encoding("cl100k_base") if tiktoken is not None else None

    def build(
            self,
            user_query: str,
            conversation_history: Optional[List[Message]] = None,
            system_instructions: Optional[str] = None,
            additional_packets: Optional[List[ContextPacket]] = None
    ) -> str:
        """构建完整上下文

        Args:
            user_query: 用户查询
            conversation_history: 对话历史
            system_instructions: 系统指令
            additional_packets: 额外的上下文包

        Returns:
            结构化上下文字符串
        """
        # 1. Gather: 收集候选信息
        packets = self._gather(
            user_query=user_query,
            conversation_history=conversation_history or [],
            system_instructions=system_instructions,
            custom_packets=additional_packets or []
        )

        # 2. Select: 筛选与排序
        input_budget = max(1, int(self.config.max_tokens * (1.0 - self.config.reserve_ratio)))
        fixed_tokens = self._count_tokens(user_query) + 32
        packet_budget = max(0, input_budget - fixed_tokens)
        selected_packets = self._select(packets, user_query, packet_budget)

        # 3. Structure: 组织成结构化模板
        structured_context = self._structure(
            selected_packets=selected_packets,
            user_query=user_query
        )

        # 4. Compress: 压缩与规范化（如果超预算）
        final_context = (
            self._compress(structured_context, input_budget)
            if self.config.enable_compress
            else structured_context
        )

        return final_context

    def _gather(
            self,
            user_query: str,
            conversation_history: Optional[List[Message]] = None,
            system_instructions: Optional[str] = None,
            custom_packets: Optional[List[ContextPacket]] = None,
    ) -> List[ContextPacket]:

        packets = []

        # 1、添加系统指令（最高优先级，不参与评分）
        if system_instructions:
            packets.append(ContextPacket(
                content=system_instructions,
                timestamp=datetime.now(),
                relevance_score=1.0,  # 系统指令始终保留
                metadata={"type": "system_instruction", "priority": "high"}
            ))

        # 2、从记忆系统检索相关记忆
        if self.memory_tool:
            try:
                # 搜索任务状态相关记忆
                state_results = self.memory_tool.execute(
                    "search",
                    query="(任务状态 OR 子目标 OR 结论 OR 阻塞)",
                    min_importance=0.7,
                    limit=5
                )
                if self._is_usable_tool_result(state_results):
                    packets.append(ContextPacket(
                        content=state_results,
                        metadata={"type": "task_state", "importance": "high"}
                    ))

                # 搜索与当前查询相关的记忆
                related_results = self.memory_tool.execute(
                    "search",
                    query=user_query,
                    limit=5
                )
                if self._is_usable_tool_result(related_results):
                    packets.append(ContextPacket(
                        content=related_results,
                        metadata={"type": "related_memory"}
                    ))
            except Exception as e:
                print(f"⚠️ 记忆检索失败: {e}")

        # 3、从RAG中获取事实证据
        if self.rag_tool:
            try:
                rag_results = self.rag_tool.run({
                    "action": "search",
                    "query": user_query,
                    "limit": 5
                })
                if self._is_usable_tool_result(rag_results):
                    packets.append(ContextPacket(
                        content=rag_results,
                        metadata={"type": "knowledge_base"}
                    ))
            except Exception as e:
                print(f"⚠️ RAG检索失败: {e}")

        # 4、添加对话历史（仅保留最近的N条）
        if conversation_history:
            recent_history = conversation_history[-5:]
            for msg in recent_history:
                packets.append(ContextPacket(
                    content=f"{msg.role}: {msg.content}",
                    timestamp=getattr(msg, "timestamp", None) or datetime.now(),
                    relevance_score=0.6,
                    metadata={"type": "conversation_history", "role": msg.role}
                ))

        # 5、添加自定义信息包
        if custom_packets:
            packets.extend(custom_packets)

        print(f"[ContextBuilder]汇集了{len(packets)}个候选信息包")
        return packets

    @staticmethod
    def _is_usable_tool_result(result: Any) -> bool:
        if not isinstance(result, str) or not result.strip():
            return False
        lowered = result.lower()
        failure_markers = ("未找到", "错误", "失败", "error", "failed", "unavailable")
        return not any(marker in lowered for marker in failure_markers)


    def _select(
            self,
            packets: List[ContextPacket],
            user_query: str,
            available_tokes: int
    ) -> List[ContextPacket]:
        """选择最相关的信息包

            Args:
                packets: 候选信息包列表
                user_query: 用户查询(用于计算相关性)
                available_tokens: 可用的 token 数量

            Returns:
                List[ContextPacket]: 选中的信息包列表
        """

        # 1、分离系统指令和其他信息
        system_packets = [p for p in packets if p.metadata.get("type") == "system_instruction"]
        other_packets = [p for p in packets if p.metadata.get("type") != "system_instruction"]

        # 2、计算系统指令占用的token
        system_tokens = sum(p.token_count for p in system_packets)
        remaining_tokens = available_tokes - system_tokens

        if remaining_tokens <= 0:
            print("[WARNING] 系统指令已占满所有 token 预算")
            return system_packets

        # 3、为其他信息计算综合分数
        scored_packets = []
        for packet in other_packets:

            # 计算相关性分数（如果尚未计算）
            # 0.5为默认值，重新计算
            if math.isclose(packet.relevance_score, 0.5, rel_tol=1e-09, abs_tol=1e-09):
                relevance = self._calculate_relevance(packet.content, user_query)
                packet.relevance_score = relevance

            # 计算新近性分数
            recency = self._calculate_recency(packet.timestamp)

            # 综合分数 = 相关性权重 x 相关性 + 新近性权重 x 新近性
            combined_score = (
                self.config.relevance_weight * packet.relevance_score +
                self.config.recency_weight * recency
            )

            # 过滤低于最小相关性阈值的信息
            if packet.relevance_score >= self.config.min_relevance:
                scored_packets.append((combined_score, packet))

        # 4、按分数降序排序
        scored_packets.sort(key = lambda x: x[0], reverse = True)

        # 5、贪心选择： 按分数从高到低填充，直至token上限
        selected = system_packets.copy()
        current_tokens = system_tokens

        for score, packet in scored_packets:
            if current_tokens + packet.token_count <= available_tokes:
                selected.append(packet)
                current_tokens += packet.token_count
            # A large high-scoring packet must not prevent later smaller
            # packets from using the remaining budget.

        print(f"[ContextBuilder]选择了{len(selected)} 个信息包，共{current_tokens}tokens")

        return selected

    def _calculate_relevance(self, content: str, query: str) -> float:
        """计算内容与查询的相关性

        使用简单的关键词重叠算法。在生产环境中,可以替换为向量相似度计算。

        Args:
            content: 内容文本
            query: 查询文本

        Returns:
            float: 相关性分数(0.0-1.0)
        """
        # Keep Latin words intact and split CJK text into characters so queries
        # without spaces do not all receive a zero relevance score.
        token_pattern = r"[a-z0-9_]+|[\u4e00-\u9fff]"
        content_words = set(re.findall(token_pattern, content.lower()))
        query_words = set(re.findall(token_pattern, query.lower()))

        if not query_words:
            return 0.0

        # Jaccard 相似度
        intersection = content_words & query_words
        union = content_words | query_words

        return len(intersection) / len(union) if union else 0.0

    def _calculate_recency(self, timestamp: datetime) -> float:
        """计算时间近因性分数

        使用指数衰减模型,24小时内保持高分,之后逐渐衰减。

        Args:
            timestamp: 信息的时间戳

        Returns:
            float: 新近性分数(0.0-1.0)
        """
        import math

        now = datetime.now(timestamp.tzinfo) if timestamp.tzinfo is not None else datetime.now()
        age_hours = (now - timestamp).total_seconds() / 3600

        # 指数衰减:24小时内保持高分,之后逐渐衰减
        decay_factor = 0.1  # 衰减系数
        recency_score = math.exp(-decay_factor * age_hours / 24)

        return max(0.1, min(1.0, recency_score))  # 限制在 [0.1, 1.0] 范围内

    def _structure(
            self,
            selected_packets: List[ContextPacket],
            user_query: str,
    ) -> str:
        """将选中的信息包组织成结构化的上下文模板

            Args:
                selected_packets: 选中的信息包列表
                user_query: 用户查询

            Returns:
                str: 结构化的上下文字符串
        """
        # 按类型分组
        system_instructions = []
        evidence = []
        context = []
        for packet in selected_packets:
            packet_type = packet.metadata.get("type", "general")
            if packet_type == "system_instruction":
                system_instructions.append(packet.content)
            elif packet_type in ["knowledge", "rag_result", "knowledge_base"]:
                evidence.append(packet.content)
            else:
                context.append(packet.content)

        # 构建结构化模板
        sections = []

        # [Role & Policies]
        if system_instructions:
            sections.append("[Role & Policies]\n" + "\n".join(system_instructions))

        # [task]
        sections.append(f"[Task]\n{user_query}")

        # [evidence]
        if evidence:
            sections.append("[Evidence]\n" + "\n---\n".join(evidence))

        # [Context]
        if context:
            sections.append("[Context]\n" + "\n".join(context))

        # [output]
        sections.append("[Output]\n请基于以上信息，提供准确、有据的回答。")

        return "\n\n".join(sections)

    def _compress(
            self,
            context: str,
            max_tokens: int,
    ) -> str:
        """压缩超限的上下文

            Args:
                context: 原始上下文
                max_tokens: 最大 token 限制

            Returns:
                str: 压缩后的上下文
        """

        current_tokens = self._count_tokens(context)
        if current_tokens <= max_tokens:
            return context # 未达限制，无需压缩
        print(f"[ContextBuilder] 上下文超限({current_tokens} > {max_tokens})，执行压缩")

        # 分区压缩：确保结构完整性
        sections = context.split("\n\n")
        compressed_sections = []
        current_total = 0
        for section in sections:
            section_tokens = self._count_tokens(section)

            if current_total + section_tokens <= max_tokens:
                # 完整保留
                compressed_sections.append(section)
                current_total += section_tokens
            else:
                # 部分保留
                remaining_tokens = max_tokens - current_total
                if remaining_tokens > 50: # 至少预留50token
                    # 简单截断，正式生产可以使用LLM摘要
                    truncated = self._truncate_text(section, remaining_tokens)
                    compressed_sections.append(truncated + "\n[...内容已压缩...]")
                break

        compressed_context = "\n\n".join(compressed_sections)
        # The compression marker itself consumes tokens. Enforce the hard
        # contract even when the final partial section plus marker overshoots.
        if self._count_tokens(compressed_context) > max_tokens:
            compressed_context = self._truncate_text(compressed_context, max_tokens)
        final_tokens = self._count_tokens(compressed_context)
        print(f"[ContextBuilder]压缩完成:{current_tokens} -> {final_tokens} tokens")
        return compressed_context


    def _count_tokens(self, text: str) -> int:
        """估算文本的 token 数量

        Args:
            text: 文本内容

        Returns:
            int: token 数量
        """
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return max(1, math.ceil(len(text) / 4)) if text else 0

    def _truncate_text(self, text: str, max_tokens: int) -> str:
        """截断文本到指定 token 数量

        Args:
            text: 原始文本
            max_tokens: 最大 token 数量

        Returns:
            str: 截断后的文本
        """
        if max_tokens <= 0:
            return ""
        if self._encoding is not None:
            encoded = self._encoding.encode(text)
            return self._encoding.decode(encoded[:max_tokens])
        return text[:max_tokens * 4]


def count_tokens(text: str) -> int:
    """计算文本token数（使用tiktoken）"""
    try:
        if tiktoken is None:
            raise RuntimeError("tiktoken unavailable")
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        # 降级方案：粗略估算（1 token ≈ 4 字符）
        return max(1, math.ceil(len(text) / 4)) if text else 0


if __name__ == '__main__':
    from hello_agents.tools.builtin.memory_tool import MemoryTool
    from hello_agents.tools.builtin.rag_tool import RAGTool

    # 1. 初始化工具
    memory_tool = MemoryTool(
        user_id="user123",
        memory_types=["working", "episodic", "semantic"],
    )
    rag_tool = RAGTool(knowledge_base_path="../../../knowledge_base")

    # 2. 创建 ContextBuilder
    config = ContextConfig(
        max_tokens=3000,
        reserve_ratio=0.2,
        min_relevance=0.2,
        enable_compress=True
    )

    builder = ContextBuilder(
        memory_tool=memory_tool,
        rag_tool=rag_tool,
        config=config
    )

    # 3. 准备对话历史
    conversation_history = [
        Message(content="我正在开发一个数据分析工具", role="user", timestamp=datetime.now()),
        Message(content="很好!数据分析工具通常需要处理大量数据。您计划使用什么技术栈?", role="assistant",
                timestamp=datetime.now()),
        Message(content="我打算使用Python和Pandas,已经完成了CSV读取模块", role="user", timestamp=datetime.now()),
        Message(content="不错的选择!Pandas在数据处理方面非常强大。接下来您可能需要考虑数据清洗和转换。", role="assistant",
                timestamp=datetime.now()),
    ]

    # 4. 添加一些记忆
    memory_tool.run({
        "action": "add",
        "content": "用户正在开发数据分析工具,使用Python和Pandas",
        "memory_type": "semantic",
        "importance": 0.8
    })

    memory_tool.run({
        "action": "add",
        "content": "已完成CSV读取模块的开发",
        "memory_type": "episodic",
        "importance": 0.7
    })

    # 5. 构建上下文
    context = builder.build(
        user_query="如何优化Pandas的内存占用?",
        conversation_history=conversation_history,
        system_instructions="你是一位资深的Python数据工程顾问。你的回答需要:1) 提供具体可行的建议 2) 解释技术原理 3) 给出代码示例"
    )

    print("=" * 80)
    print("构建的上下文:")
    print("=" * 80)
    print(context)
    print("=" * 80)
