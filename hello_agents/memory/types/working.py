import heapq
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

from hello_agents.memory.memory_base import MemoryItem, BaseMemory, MemoryConfig


class WorkingMemory(BaseMemory):
    """工作记忆实现

    特点：
    - 容量有限（通常10-20条记忆）
    - 时效性强（会话级别）
    - 优先级管理
    - 自动清理过期记忆
    """

    def __init__(self, config: MemoryConfig, storage_backend=None):
        super().__init__(config, storage_backend)

        # 工作记忆特定配置
        self.max_capacity = self.config.working_memory_capacity
        self.max_tokens = self.config.working_memory_tokens
        self.max_age_minutes = self.config.working_memory_ttl
        self.current_tokens = 0
        self.session_start = datetime.now()

        # 内存存储（工作记忆不需要持久化）
        self.memories: List[MemoryItem] = []

        # 使用优先级队列管理记忆
        self.memory_heap = []  # (priority, timestamp, memory_item)

    def add(self, memory_item: MemoryItem) -> str:
        """添加工作记忆"""
        # Older callers may hydrate values without going through the current
        # MemoryItem validator.  Normalise at the boundary as well so heap
        # ordering and TTL comparisons never mix aware and naive datetimes.
        memory_item.timestamp = self._normalize_timestamp(memory_item.timestamp)
        # 过期清理
        self._expire_old_memories()
        # 计算优先级（重要性 + 时间衰减）
        priority = self._calculate_priority(memory_item)

        # 添加到堆中
        heapq.heappush(self.memory_heap, (-priority, memory_item.timestamp, memory_item.id, memory_item))
        self.memories.append(memory_item)

        # 更新token计数
        self.current_tokens += len(memory_item.content.split())

        # 检查容量限制
        self._enforce_capacity_limits()

        return memory_item.id

    def retrieve(self, query: str, limit: int = 5, user_id: str = None, **kwargs) -> List[MemoryItem]:
        """检索工作记忆 - 混合语义向量检索和关键词匹配"""
        # 过期清理
        self._expire_old_memories()
        if not self.memories:
            return []

        if limit <= 0:
            return []

        min_importance = float(kwargs.get("min_importance", kwargs.get("importance_threshold", 0.0)))

        # 过滤已遗忘的记忆
        active_memories = [m for m in self.memories if not m.metadata.get("forgotten", False)]

        # 按用户ID过滤（如果提供）
        filtered_memories = active_memories
        if user_id:
            filtered_memories = [m for m in active_memories if m.user_id == user_id]
        filtered_memories = [m for m in filtered_memories if m.importance >= min_importance]

        if not filtered_memories:
            return []

        if not query.strip():
            return sorted(
                filtered_memories,
                key=lambda memory: (memory.importance, memory.timestamp),
                reverse=True,
            )[:limit]

        # 尝试语义向量检索（如果有嵌入模型）
        vector_scores = {}
        try:
            # 简单的语义相似度计算（使用TF-IDF或其他轻量级方法）
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            import numpy as np

            # 准备文档
            documents = [query] + [m.content for m in filtered_memories]

            # TF-IDF向量化
            vectorizer = TfidfVectorizer(stop_words=None, lowercase=True)
            tfidf_matrix = vectorizer.fit_transform(documents)

            # 计算相似度
            query_vector = tfidf_matrix[0:1]
            doc_vectors = tfidf_matrix[1:]
            similarities = cosine_similarity(query_vector, doc_vectors).flatten()

            # 存储向量分数
            for i, memory in enumerate(filtered_memories):
                vector_scores[memory.id] = similarities[i]

        except Exception as e:
            # 如果向量检索失败，回退到关键词匹配
            vector_scores = {}

        # 计算最终分数
        query_lower = query.lower()
        scored_memories = []

        for memory in filtered_memories:
            content_lower = memory.content.lower()

            # 获取向量分数（如果有）
            vector_score = vector_scores.get(memory.id, 0.0)

            # 关键词匹配分数
            keyword_score = 0.0
            if query_lower in content_lower:
                keyword_score = len(query_lower) / len(content_lower)
            else:
                # 分词匹配
                query_words = set(query_lower.split())
                content_words = set(content_lower.split())
                intersection = query_words.intersection(content_words)
                if intersection:
                    keyword_score = len(intersection) / len(query_words.union(content_words)) * 0.8

            # 混合分数：向量检索 + 关键词匹配
            if vector_score > 0:
                base_relevance = vector_score * 0.7 + keyword_score * 0.3
            else:
                base_relevance = keyword_score

            # 时间衰减
            time_decay = self._calculate_time_decay(memory.timestamp)
            base_relevance *= time_decay

            # 重要性权重
            importance_weight = 0.8 + (memory.importance * 0.4)
            final_score = base_relevance * importance_weight

            if final_score > 0:
                scored_memories.append((final_score, memory))

        # 按分数排序并返回
        scored_memories.sort(key=lambda x: x[0], reverse=True)
        return [memory for _, memory in scored_memories[:limit]]

    def update(
            self,
            memory_id: str,
            content: str = None,
            importance: float = None,
            metadata: Dict[str, Any] = None,
            user_id: Optional[str] = None,
    ) -> bool:
        """更新工作记忆"""
        self._expire_old_memories()
        for memory in self.memories:
            if memory.id == memory_id and (user_id is None or memory.user_id == user_id):
                old_tokens = len(memory.content.split())

                if content is not None:
                    memory.content = content
                    # 更新token计数
                    new_tokens = len(content.split())
                    self.current_tokens = self.current_tokens - old_tokens + new_tokens

                if importance is not None:
                    memory.importance = importance

                if metadata is not None:
                    memory.metadata.update(metadata)

                # 重新计算优先级并更新堆
                self._update_heap_priority(memory)

                return True
        return False

    def remove(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """删除工作记忆"""
        self._expire_old_memories()
        for i, memory in enumerate(self.memories):
            if memory.id == memory_id and (user_id is None or memory.user_id == user_id):
                # 从列表中删除
                removed_memory = self.memories.pop(i)

                self._rebuild_heap()

                # 更新token计数
                self.current_tokens -= len(removed_memory.content.split())
                self.current_tokens = max(0, self.current_tokens)

                return True
        return False

    def has_memory(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """检查记忆是否存在"""
        self._expire_old_memories()
        return any(
            memory.id == memory_id and (user_id is None or memory.user_id == user_id)
            for memory in self.memories
        )

    def clear(self, user_id: str = None):
        """清空全部或指定用户的工作记忆。"""
        if user_id is None:
            self.memories.clear()
        else:
            self.memories = [memory for memory in self.memories if memory.user_id != user_id]
        self.current_tokens = sum(len(memory.content.split()) for memory in self.memories)
        self._rebuild_heap()

    def get_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """获取工作记忆统计信息"""
        # 过期清理（惰性）
        self._expire_old_memories()

        # 工作记忆中的记忆都是活跃的（已遗忘的记忆会被直接删除）
        active_memories = [
            memory for memory in self.memories
            if user_id is None or memory.user_id == user_id
        ]
        active_tokens = sum(len(memory.content.split()) for memory in active_memories)

        return {
            "count": len(active_memories),  # 活跃记忆数量
            "forgotten_count": 0,  # 工作记忆中已遗忘的记忆会被直接删除
            "total_count": len(active_memories),  # 当前范围内的总记忆数量
            "current_tokens": active_tokens,
            "max_capacity": self.max_capacity,
            "max_tokens": self.max_tokens,
            "max_age_minutes": self.max_age_minutes,
            "session_duration_minutes": (datetime.now() - self.session_start).total_seconds() / 60,
            "avg_importance": sum(m.importance for m in active_memories) / len
                (active_memories) if active_memories else 0.0,
            "capacity_usage": len(active_memories) / self.max_capacity if self.max_capacity > 0 else 0.0,
            "token_usage": active_tokens / self.max_tokens if self.max_tokens > 0 else 0.0,
            "memory_type": "working"
        }

    def get_recent(self, limit: int = 10) -> List[MemoryItem]:
        """获取最近的记忆"""
        self._expire_old_memories()
        sorted_memories = sorted(
            self.memories,
            key=lambda x: x.timestamp,
            reverse=True
        )
        return sorted_memories[:limit]

    def get_important(self, limit: int = 10) -> List[MemoryItem]:
        """获取重要记忆"""
        self._expire_old_memories()
        sorted_memories = sorted(
            self.memories,
            key=lambda x: x.importance,
            reverse=True
        )
        return sorted_memories[:limit]

    def get_all(self, user_id: str = None) -> List[MemoryItem]:
        """获取所有记忆"""
        self._expire_old_memories()
        if user_id is None:
            return self.memories.copy()
        return [memory for memory in self.memories if memory.user_id == user_id]

    def get_context_summary(self, max_length: int = 500) -> str:
        """获取上下文摘要"""
        self._expire_old_memories()
        if not self.memories:
            return "No working memories available."

        # 按重要性和时间排序
        sorted_memories = sorted(
            self.memories,
            key=lambda m: (m.importance, m.timestamp),
            reverse=True
        )

        summary_parts = []
        current_length = 0

        for memory in sorted_memories:
            content = memory.content
            if current_length + len(content) <= max_length:
                summary_parts.append(content)
                current_length += len(content)
            else:
                # 截断最后一个记忆
                remaining = max_length - current_length
                if remaining > 50:  # 至少保留50个字符
                    summary_parts.append(content[:remaining] + "...")
                break

        return "Working Memory Context:\n" + "\n".join(summary_parts)

    def forget(
            self,
            strategy: str = "importance_based",
            threshold: float = 0.1,
            max_age_days: int = 1,
            user_id: Optional[str] = None,
    ) -> int:
        """工作记忆遗忘机制"""
        forgotten_count = 0
        current_time = datetime.now()

        to_remove = []

        # 始终先执行TTL过期（分钟级）
        cutoff_ttl = current_time - timedelta(minutes=self.max_age_minutes)
        scoped_memories = [
            memory for memory in self.memories
            if user_id is None or memory.user_id == user_id
        ]
        for memory in scoped_memories:
            if memory.timestamp < cutoff_ttl:
                to_remove.append(memory.id)

        if strategy == "importance_based":
            # 删除低重要性记忆
            for memory in scoped_memories:
                if memory.importance < threshold:
                    to_remove.append(memory.id)

        elif strategy == "time_based":
            # 删除过期记忆（工作记忆通常以小时计算）
            cutoff_time = current_time - timedelta(hours=max_age_days * 24)
            for memory in scoped_memories:
                if memory.timestamp < cutoff_time:
                    to_remove.append(memory.id)

        elif strategy == "capacity_based":
            # 删除超出容量的记忆
            if len(scoped_memories) > self.max_capacity:
                # 按优先级排序，删除最低的
                sorted_memories = sorted(
                    scoped_memories,
                    key=lambda m: self._calculate_priority(m)
                )
                excess_count = len(scoped_memories) - self.max_capacity
                for memory in sorted_memories[:excess_count]:
                    to_remove.append(memory.id)

        # 执行删除
        for memory_id in dict.fromkeys(to_remove):
            if self.remove(memory_id, user_id=user_id):
                forgotten_count += 1

        return forgotten_count

    def _calculate_priority(self, memory: MemoryItem) -> float:
        """计算记忆优先级"""
        # 基础优先级 = 重要性
        priority = memory.importance

        # 时间衰减
        time_decay = self._calculate_time_decay(memory.timestamp)
        priority *= time_decay

        return priority

    def _calculate_time_decay(self, timestamp: datetime) -> float:
        """计算时间衰减因子"""
        time_diff = datetime.now() - self._normalize_timestamp(timestamp)
        hours_passed = max(0.0, time_diff.total_seconds() / 3600)

        # 指数衰减（工作记忆衰减更快）
        decay_factor = self.config.decay_factor ** (hours_passed / 6)  # 每6小时衰减
        return max(0.1, decay_factor)  # 最小保持10%的权重

    def _enforce_capacity_limits(self):
        """强制执行容量限制"""
        # 检查记忆数量限制
        while len(self.memories) > self.max_capacity:
            self._remove_lowest_priority_memory()

        # 检查token限制
        while self.current_tokens > self.max_tokens:
            self._remove_lowest_priority_memory()

    def _expire_old_memories(self):
        """按TTL清理过期记忆，并同步更新堆与token计数"""
        if not self.memories:
            return
        cutoff_time = datetime.now() - timedelta(minutes=self.max_age_minutes)
        # 过滤保留的记忆
        kept: List[MemoryItem] = []
        removed_token_sum = 0
        for m in self.memories:
            m.timestamp = self._normalize_timestamp(m.timestamp)
            if m.timestamp >= cutoff_time:
                kept.append(m)
            else:
                removed_token_sum += len(m.content.split())
        if len(kept) == len(self.memories):
            return
        # 覆盖列表与token
        self.memories = kept
        self.current_tokens = max(0, self.current_tokens - removed_token_sum)
        # 重建堆
        self.memory_heap = []
        for mem in self.memories:
            priority = self._calculate_priority(mem)
            heapq.heappush(self.memory_heap, (-priority, mem.timestamp, mem.id, mem))

    def _remove_lowest_priority_memory(self):
        """删除优先级最低的记忆"""
        if not self.memories:
            return

        # 找到优先级最低的记忆
        lowest_priority = float('inf')
        lowest_memory = None

        for memory in self.memories:
            priority = self._calculate_priority(memory)
            if priority < lowest_priority:
                lowest_priority = priority
                lowest_memory = memory

        if lowest_memory:
            self.remove(lowest_memory.id)

    def _update_heap_priority(self, memory: MemoryItem):
        """更新堆中记忆的优先级"""
        self._rebuild_heap()

    def _rebuild_heap(self):
        """Rebuild the auxiliary heap with a deterministic tie breaker."""
        self.memory_heap = []
        for mem in self.memories:
            priority = self._calculate_priority(mem)
            heapq.heappush(self.memory_heap, (-priority, mem.timestamp, mem.id, mem))

    def _mark_deleted_in_heap(self, memory_id: str):
        """在堆中标记删除的记忆"""
        # 由于heapq不支持直接删除，我们标记为已删除
        # 在后续操作中会被清理
        pass

    @staticmethod
    def _normalize_timestamp(timestamp: datetime) -> datetime:
        """Convert aware datetimes to the local naive invariant used here."""
        if not isinstance(timestamp, datetime):
            raise TypeError("memory timestamp 必须是 datetime")
        if timestamp.tzinfo is not None and timestamp.utcoffset() is not None:
            return timestamp.astimezone().replace(tzinfo=None)
        return timestamp
