import os
from datetime import datetime, timedelta
from typing import Tuple, List, Dict, Any, Optional

from loguru import logger

from hello_agents.memory.embedding import get_dimension, get_text_embedder
from hello_agents.memory.memory_base import MemoryItem, MemoryConfig, BaseMemory
from hello_agents.memory.storage.document_store import SQLiteDocumentStore


class Episode:
    """情景记忆中的单个情景"""

    def __init__(
            self,
            episode_id: str,
            user_id: str,
            session_id: str,
            timestamp: datetime,
            content: str,
            context: Dict[str, Any],
            outcome: Optional[str] = None,
            importance: float = 0.5
    ):
        self.episode_id = episode_id
        self.user_id = user_id
        self.session_id = session_id
        self.timestamp = timestamp
        self.content = content
        self.context = context
        self.outcome = outcome
        self.importance = importance

class EpisodicMemory(BaseMemory):
    """情景记忆实现

    特点：
    - 存储具体的交互事件
    - 包含丰富的上下文信息
    - 按时间序列组织
    - 支持模式识别和回溯
    """

    def __init__(self, config: MemoryConfig, storage_backend=None):
        super().__init__(config, storage_backend)

        # 本地缓存（内存）
        self.episodes: List[Episode] = []
        self.sessions: Dict[str, List[str]] = {}  # session_id -> episode_ids

        # 模式识别缓存
        self.patterns_cache = {}
        self.last_pattern_analysis = None

        # 权威文档存储（SQLite）
        db_dir = self.config.storage_path if hasattr(self.config, 'storage_path') else "./memory_data"
        os.makedirs(db_dir, exist_ok=True)
        db_path = os.path.join(db_dir, "memory.db")
        self.doc_store = SQLiteDocumentStore(db_path=db_path)

        # 统一嵌入模型（多语言，默认384维）
        self.embedder = get_text_embedder()

        # 向量存储（Qdrant - 使用连接管理器避免重复连接）
        from ..storage.qdrant_store import QdrantConnectionManager
        self.vector_store = QdrantConnectionManager.get_instance(
            url=self.config.qdrant_url,
            api_key=self.config.qdrant_api_key,
            collection_name=self.config.qdrant_collection,
            vector_size=get_dimension(getattr(self.embedder, 'dimension', 384)),
            distance=self.config.qdrant_distance,
            timeout=self.config.qdrant_timeout,
        )

    def add(self, memory_item: MemoryItem) -> str:
        """添加情景记忆"""
        # 从元数据中提取情景信息
        session_id = memory_item.metadata.get("session_id", "default_session")
        context = memory_item.metadata.get("context", {})
        outcome = memory_item.metadata.get("outcome")
        participants = memory_item.metadata.get("participants", [])
        tags = memory_item.metadata.get("tags", [])

        # 创建情景（内存缓存）
        episode = Episode(
            episode_id=memory_item.id,
            user_id=memory_item.user_id,
            session_id=session_id,
            timestamp=memory_item.timestamp,
            content=memory_item.content,
            context=context,
            outcome=outcome,
            importance=memory_item.importance
        )
        self.episodes.append(episode)
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append(episode.episode_id)

        # 1) 权威存储（SQLite）
        ts_int = int(memory_item.timestamp.timestamp())
        self.doc_store.add_memory(
            memory_id=memory_item.id,
            user_id=memory_item.user_id,
            content=memory_item.content,
            memory_type="episodic",
            timestamp=ts_int,
            importance=memory_item.importance,
            properties={
                "session_id": session_id,
                "context": context,
                "outcome": outcome,
                "participants": participants,
                "tags": tags
            }
        )

        # 2) 向量索引（Qdrant）
        try:
            embedding = self.embedder.encode(memory_item.content)
            if hasattr(embedding, "tolist"):
                embedding = embedding.tolist()
            self.vector_store.add_vectors(
                vectors=[embedding],
                metadata=[{
                    "memory_id": memory_item.id,
                    "user_id": memory_item.user_id,
                    "memory_type": "episodic",
                    "importance": memory_item.importance,
                    "session_id": session_id,
                    "content": memory_item.content
                }],
                ids=[memory_item.id]
            )
        except Exception:
            # 向量入库失败不影响权威存储
            pass

        return memory_item.id

    def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
        """检索情景记忆（结构化过滤 + 语义向量检索）"""
        user_id = kwargs.get("user_id")
        session_id = kwargs.get("session_id")
        time_range: Optional[Tuple[datetime, datetime]] = kwargs.get("time_range")
        importance_threshold: Optional[float] = kwargs.get(
            "importance_threshold", kwargs.get("min_importance")
        )

        # 结构化过滤候选（来自权威库）
        candidate_ids: Optional[set] = None
        if time_range is not None or importance_threshold is not None:
            start_ts = int(time_range[0].timestamp()) if time_range else None
            end_ts = int(time_range[1].timestamp()) if time_range else None
            docs = self.doc_store.search_memories(
                user_id=user_id,
                memory_type="episodic",
                start_time=start_ts,
                end_time=end_ts,
                importance_threshold=importance_threshold,
                limit=1000
            )
            candidate_ids = {d["memory_id"] for d in docs}

        # 向量检索（Qdrant）
        try:
            query_vec = self.embedder.encode(query)
            if hasattr(query_vec, "tolist"):
                query_vec = query_vec.tolist()
            where = {"memory_type": "episodic"}
            if user_id:
                where["user_id"] = user_id
            hits = self.vector_store.search_similar(
                query_vector=query_vec,
                limit=max(limit * 5, 20),
                where=where
            )
        except Exception:
            hits = []

        # 过滤与重排
        now_ts = int(datetime.now().timestamp())
        results: List[Tuple[float, MemoryItem]] = []
        seen = set()
        for hit in hits:
            meta = hit.get("metadata", {})
            mem_id = meta.get("memory_id")
            if not mem_id or mem_id in seen:
                continue

            # 检查是否已遗忘
            episode = next((e for e in self.episodes if e.episode_id == mem_id), None)
            if episode and episode.context.get("forgotten", False):
                continue  # 跳过已遗忘的记忆

            if candidate_ids is not None and mem_id not in candidate_ids:
                continue
            if session_id and meta.get("session_id") != session_id:
                continue

            # 从权威库读取完整记录
            doc = self.doc_store.get_memory(mem_id, user_id=user_id)
            if not doc:
                continue

            # 计算综合分数：向量0.6 + 近因0.2 + 重要性0.2
            vec_score = float(hit.get("score", 0.0))
            age_days = max(0.0, (now_ts - int(doc["timestamp"])) / 86400.0)
            recency_score = 1.0 / (1.0 + age_days)
            imp = float(doc.get("importance", 0.5))

            # 新评分算法：向量检索纯基于相似度，重要性作为加权因子
            # 基础相似度得分（不受重要性影响）
            base_relevance = vec_score * 0.8 + recency_score * 0.2

            # 重要性作为乘法加权因子，范围 [0.8, 1.2]
            importance_weight = 0.8 + (imp * 0.4)

            # 最终得分：相似度 * 重要性权重
            combined = base_relevance * importance_weight

            item = MemoryItem(
                id=doc["memory_id"],
                content=doc["content"],
                memory_type=doc["memory_type"],
                user_id=doc["user_id"],
                timestamp=datetime.fromtimestamp(doc["timestamp"]),
                importance=doc.get("importance", 0.5),
                metadata={
                    **doc.get("properties", {}),
                    "relevance_score": combined,
                    "vector_score": vec_score,
                    "recency_score": recency_score
                }
            )
            results.append((combined, item))
            seen.add(mem_id)

        # 若向量检索无结果，回退到权威 SQLite，而不是仅查询进程缓存。
        if not results:
            query_lower = query.lower()
            start_ts = int(time_range[0].timestamp()) if time_range else None
            end_ts = int(time_range[1].timestamp()) if time_range else None
            docs = self.doc_store.search_memories(
                user_id=user_id,
                memory_type="episodic",
                start_time=start_ts,
                end_time=end_ts,
                importance_threshold=importance_threshold,
                limit=max(limit * 20, 100),
            )
            for doc in docs:
                properties = doc.get("properties", {})
                if session_id and properties.get("session_id") != session_id:
                    continue
                if query_lower and query_lower not in doc["content"].lower():
                    continue
                if properties.get("context", {}).get("forgotten", False):
                    continue
                recency_score = 1.0 / (
                    1.0 + max(0.0, (now_ts - int(doc["timestamp"])) / 86400.0)
                )
                    # 回退匹配：新评分算法
                keyword_score = 0.5 if query_lower else 0.25
                base_relevance = keyword_score * 0.8 + recency_score * 0.2
                importance = float(doc.get("importance", 0.5))
                combined = base_relevance * (0.8 + importance * 0.4)
                item = self._document_to_item(doc)
                item.metadata["relevance_score"] = combined
                results.append((combined, item))

        results.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in results[:limit]]

    def update(
            self,
            memory_id: str,
            content: str = None,
            importance: float = None,
            metadata: Dict[str, Any] = None,
            user_id: Optional[str] = None,
    ) -> bool:
        """更新情景记忆（SQLite为权威，Qdrant按需重嵌入）"""
        stored = self.doc_store.get_memory(memory_id, user_id=user_id)
        cached = next(
            (
                episode for episode in self.episodes
                if episode.episode_id == memory_id
                and (user_id is None or episode.user_id == user_id)
            ),
            None,
        )
        if stored is not None:
            if stored.get("memory_type") != "episodic":
                return False
            if user_id is not None and stored.get("user_id") != user_id:
                return False
        elif cached is None:
            return False

        updated = False
        for episode in self.episodes:
            if episode.episode_id == memory_id and (user_id is None or episode.user_id == user_id):
                if content is not None:
                    episode.content = content
                if importance is not None:
                    episode.importance = importance
                if metadata is not None:
                    episode.context.update(metadata.get("context", {}))
                    if "outcome" in metadata:
                        episode.outcome = metadata["outcome"]
                updated = True
                break

        # 更新SQLite
        doc_updated = self.doc_store.update_memory(
            memory_id=memory_id,
            content=content,
            importance=importance,
            properties=metadata,
            user_id=user_id,
        )

        # 如内容变更，重嵌入并upsert到Qdrant
        if content is not None:
            try:
                embedding = self.embedder.encode(content)
                if hasattr(embedding, "tolist"):
                    embedding = embedding.tolist()
                # 获取更新后的记录以同步payload
                doc = self.doc_store.get_memory(memory_id, user_id=user_id)
                payload = {
                    "memory_id": memory_id,
                    "user_id": doc["user_id"] if doc else "",
                    "memory_type": "episodic",
                    "importance": (doc.get("importance") if doc else importance) or 0.5,
                    "session_id": (doc.get("properties", {}) or {}).get("session_id"),
                    "content": content
                }
                self.vector_store.add_vectors(
                    vectors=[embedding],
                    metadata=[payload],
                    ids=[memory_id]
                )
            except Exception:
                pass

        return updated or doc_updated

    def remove(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """删除情景记忆（SQLite + Qdrant）"""
        stored = self.doc_store.get_memory(memory_id, user_id=user_id)
        cached = next(
            (
                episode for episode in self.episodes
                if episode.episode_id == memory_id
                and (user_id is None or episode.user_id == user_id)
            ),
            None,
        )
        if stored is not None:
            if stored.get("memory_type") != "episodic":
                return False
            if user_id is not None and stored.get("user_id") != user_id:
                return False
        elif cached is None:
            return False

        removed = False
        for i, episode in enumerate(self.episodes):
            if episode.episode_id == memory_id and (user_id is None or episode.user_id == user_id):
                removed_episode = self.episodes.pop(i)
                session_id = removed_episode.session_id
                if session_id in self.sessions:
                    self.sessions[session_id].remove(memory_id)
                    if not self.sessions[session_id]:
                        del self.sessions[session_id]
                removed = True
                break

        # 权威库删除
        doc_deleted = (
            self.doc_store.delete_memory(memory_id, user_id=user_id)
            if stored is not None else False
        )

        # 向量库删除
        try:
            self.vector_store.delete_memories([memory_id])
        except Exception:
            pass

        return removed or doc_deleted

    def has_memory(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """检查记忆是否存在"""
        if any(
            episode.episode_id == memory_id and (user_id is None or episode.user_id == user_id)
            for episode in self.episodes
        ):
            return True
        document = self.doc_store.get_memory(memory_id, user_id=user_id)
        return bool(
            document
            and document.get("memory_type") == "episodic"
            and (user_id is None or document.get("user_id") == user_id)
        )

    def clear(self, user_id: str = None):
        """清空指定用户（或全部用户）的情景记忆。"""
        # 内存缓存
        if user_id is None:
            self.episodes.clear()
        else:
            self.episodes = [episode for episode in self.episodes if episode.user_id != user_id]
        self.sessions = {}
        for episode in self.episodes:
            self.sessions.setdefault(episode.session_id, []).append(episode.episode_id)
        self.patterns_cache.clear()

        ids = self.doc_store.delete_memories(user_id=user_id, memory_type="episodic")

        # Qdrant按ID删除对应向量
        if ids:
            self.vector_store.delete_memories(ids)

    def forget(
            self,
            strategy: str = "importance_based",
            threshold: float = 0.1,
            max_age_days: int = 30,
            user_id: Optional[str] = None,
    ) -> int:
        """情景记忆遗忘机制（硬删除）"""
        forgotten_count = 0
        current_time = datetime.now()

        to_remove = []  # 收集要删除的记忆ID

        memories = self.get_all(user_id=user_id)
        for memory in memories:
            should_forget = False

            if strategy == "importance_based":
                # 基于重要性遗忘
                if memory.importance < threshold:
                    should_forget = True
            elif strategy == "time_based":
                # 基于时间遗忘
                cutoff_time = current_time - timedelta(days=max_age_days)
                if memory.timestamp < cutoff_time:
                    should_forget = True
            elif strategy == "capacity_based":
                # 基于容量遗忘（保留最重要的）
                if len(memories) > self.config.max_capacity:
                    sorted_memories = sorted(memories, key=lambda item: item.importance)
                    excess_count = len(memories) - self.config.max_capacity
                    if memory in sorted_memories[:excess_count]:
                        should_forget = True

            if should_forget:
                to_remove.append(memory.id)

        # 执行硬删除
        for episode_id in to_remove:
            if self.remove(episode_id, user_id=user_id):
                forgotten_count += 1
                logger.info(f"情景记忆硬删除: {episode_id[:8]}... (策略: {strategy})")

        return forgotten_count

    def get_all(self, user_id: str = None) -> List[MemoryItem]:
        """从权威 SQLite 获取情景记忆。"""
        documents = self.doc_store.search_memories(
            user_id=user_id,
            memory_type="episodic",
            limit=self.config.max_capacity,
        )
        return [self._document_to_item(document) for document in documents]

    @staticmethod
    def _document_to_item(document: Dict[str, Any]) -> MemoryItem:
        return MemoryItem(
            id=document["memory_id"],
            content=document["content"],
            memory_type="episodic",
            user_id=document["user_id"],
            timestamp=datetime.fromtimestamp(document["timestamp"]),
            importance=document.get("importance", 0.5),
            metadata=dict(document.get("properties", {})),
        )

    def get_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """获取情景记忆统计信息（合并SQLite与Qdrant）"""
        active_memories = self.get_all(user_id=user_id)
        try:
            vs_stats = self.vector_store.get_collection_stats()
            where = {"memory_type": "episodic"}
            if user_id is not None:
                where["user_id"] = user_id
            scoped_count = self.vector_store.count(where)
            vs_stats["collection_points_count"] = vs_stats.get("points_count", 0)
            vs_stats["points_count"] = scoped_count
            vs_stats["vectors_count"] = scoped_count
        except Exception:
            vs_stats = {"store_type": "qdrant"}
        session_ids = {
            memory.metadata.get("session_id", "default_session")
            for memory in active_memories
        }
        timestamps = [memory.timestamp for memory in active_memories]
        time_span_days = (
            (max(timestamps) - min(timestamps)).total_seconds() / 86400
            if len(timestamps) > 1 else 0.0
        )
        return {
            "count": len(active_memories),
            "forgotten_count": 0,  # 硬删除模式下已遗忘的记忆会被直接删除
            "total_count": len(active_memories),
            "sessions_count": len(session_ids),
            "avg_importance": sum(item.importance for item in active_memories) / len(
                active_memories) if active_memories else 0.0,
            "time_span_days": time_span_days,
            "memory_type": "episodic",
            "vector_store": vs_stats,
            "document_store": {
                "store_type": "sqlite",
                "db_path": self.doc_store.db_path,
                "memories_count": len(active_memories),
            },
        }

    def get_session_episodes(self, session_id: str) -> List[Episode]:
        """获取指定会话的所有情景"""
        if session_id not in self.sessions:
            return []

        episode_ids = self.sessions[session_id]
        return [e for e in self.episodes if e.episode_id in episode_ids]

    def find_patterns(self, user_id: str = None, min_frequency: int = 2) -> List[Dict[str, Any]]:
        """发现用户行为模式"""
        # 检查缓存
        cache_key = f"{user_id}_{min_frequency}"
        if (cache_key in self.patterns_cache and
                self.last_pattern_analysis and
                (datetime.now() - self.last_pattern_analysis).total_seconds() < 3600):
            return self.patterns_cache[cache_key]

        # 过滤情景
        episodes = [e for e in self.episodes if user_id is None or e.user_id == user_id]

        # 简单的模式识别：基于内容关键词
        keyword_patterns = {}
        context_patterns = {}

        for episode in episodes:
            # 提取关键词
            words = episode.content.lower().split()
            for word in words:
                if len(word) > 3:  # 忽略短词
                    keyword_patterns[word] = keyword_patterns.get(word, 0) + 1

            # 提取上下文模式
            for key, value in episode.context.items():
                pattern_key = f"{key}:{value}"
                context_patterns[pattern_key] = context_patterns.get(pattern_key, 0) + 1

        # 筛选频繁模式
        patterns = []

        for keyword, frequency in keyword_patterns.items():
            if frequency >= min_frequency:
                patterns.append({
                    "type": "keyword",
                    "pattern": keyword,
                    "frequency": frequency,
                    "confidence": frequency / len(episodes)
                })

        for context_pattern, frequency in context_patterns.items():
            if frequency >= min_frequency:
                patterns.append({
                    "type": "context",
                    "pattern": context_pattern,
                    "frequency": frequency,
                    "confidence": frequency / len(episodes)
                })

        # 按频率排序
        patterns.sort(key=lambda x: x["frequency"], reverse=True)

        # 缓存结果
        self.patterns_cache[cache_key] = patterns
        self.last_pattern_analysis = datetime.now()

        return patterns

    def get_timeline(self, user_id: str = None, limit: int = 50) -> List[Dict[str, Any]]:
        """获取时间线视图"""
        episodes = [e for e in self.episodes if user_id is None or e.user_id == user_id]
        episodes.sort(key=lambda x: x.timestamp, reverse=True)

        timeline = []
        for episode in episodes[:limit]:
            timeline.append({
                "episode_id": episode.episode_id,
                "timestamp": episode.timestamp.isoformat(),
                "content": episode.content[:100] + "..." if len(episode.content) > 100 else episode.content,
                "session_id": episode.session_id,
                "importance": episode.importance,
                "outcome": episode.outcome
            })

        return timeline

    def _filter_episodes(
            self,
            user_id: str = None,
            session_id: str = None,
            time_range: Tuple[datetime, datetime] = None
    ) -> List[Episode]:
        """过滤情景"""
        filtered = self.episodes

        if user_id:
            filtered = [e for e in filtered if e.user_id == user_id]

        if session_id:
            filtered = [e for e in filtered if e.session_id == session_id]

        if time_range:
            start_time, end_time = time_range
            filtered = [e for e in filtered if start_time <= e.timestamp <= end_time]

        return filtered

    def _calculate_time_span(self) -> float:
        """计算记忆时间跨度（天）"""
        if not self.episodes:
            return 0.0

        timestamps = [e.timestamp for e in self.episodes]
        min_time = min(timestamps)
        max_time = max(timestamps)

        return (max_time - min_time).days

    def _persist_episode(self, episode: Episode):
        """持久化情景到存储后端"""
        if self.storage and hasattr(self.storage, 'add_memory'):
            self.storage.add_memory(
                memory_id=episode.episode_id,
                user_id=episode.user_id,
                content=episode.content,
                memory_type="episodic",
                timestamp=int(episode.timestamp.timestamp()),
                importance=episode.importance,
                properties={
                    "session_id": episode.session_id,
                    "context": episode.context,
                    "outcome": episode.outcome
                }
            )

    def _remove_from_storage(self, memory_id: str):
        """从存储后端删除"""
        if self.storage and hasattr(self.storage, 'delete_memory'):
            self.storage.delete_memory(memory_id)
