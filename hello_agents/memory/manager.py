import uuid
import math
from datetime import datetime
from typing import Optional, Dict, Any, List

from loguru import logger

from hello_agents.memory.memory_base import MemoryConfig, MemoryItem


class MemoryManager:
    """记忆管理器 - 统一的记忆操作接口

    负责：
    - 记忆生命周期管理
    - 记忆优先级和重要性评估
    - 记忆遗忘和清理机制
    - 多类型记忆的协调管理
    """

    def __init__(
            self,
            config: Optional[MemoryConfig] = None,
            user_id: str = "default_user",
            enable_working: bool = True,
            enable_episodic: bool = True,
            enable_semantic: bool = True,
            enable_perceptual: bool = False
    ):
        self.config = config or MemoryConfig()
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id 必须是非空字符串")
        self.user_id = user_id

        # 存储和检索功能已移至各记忆类型内部实现

        # 初始化各类型记忆
        self.memory_types = {}

        if enable_working:
            from hello_agents.memory.types.working import WorkingMemory
            self.memory_types['working'] = WorkingMemory(self.config)

        if enable_episodic:
            from hello_agents.memory.types.episodic import EpisodicMemory
            self.memory_types['episodic'] = EpisodicMemory(self.config)

        if enable_semantic:
            from hello_agents.memory.types.semantic import SemanticMemory
            self.memory_types['semantic'] = SemanticMemory(self.config)

        if enable_perceptual:
            from hello_agents.memory.types.perceptual import PerceptualMemory
            self.memory_types['perceptual'] = PerceptualMemory(self.config)

        logger.info(f"MemoryManager初始化完成，启用记忆类型: {list(self.memory_types.keys())}")

    def add_memory(
            self,
            content: str,
            memory_type: str = "working",
            importance: Optional[float] = None,
            metadata: Optional[Dict[str, Any]] = None,
            auto_classify: bool = True
    ) -> str:
        """添加记忆

        Args:
            content: 记忆内容
            memory_type: 记忆类型
            importance: 重要性分数 (0-1)
            metadata: 元数据
            auto_classify: 是否自动分类到合适的记忆类型

        Returns:
            记忆ID
        """
        if not isinstance(content, str) or not content.strip():
            raise ValueError("content 必须是非空字符串")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata 必须是字典")
        # 自动分类记忆类型
        if auto_classify:
            memory_type = self._classify_memory_type(content, metadata)

        # 计算重要性
        if importance is None:
            importance = self._calculate_importance(content, metadata)

        # 创建记忆项
        memory_item = MemoryItem(
            id=str(uuid.uuid4()),
            content=content,
            memory_type=memory_type,
            user_id=self.user_id,
            timestamp=datetime.now(),
            importance=importance,
            metadata=metadata or {}
        )

        # 添加到对应的记忆类型
        if memory_type in self.memory_types:
            memory_id = self.memory_types[memory_type].add(memory_item)
            logger.debug(f"添加记忆到 {memory_type}: {memory_id}")
            return memory_id
        else:
            raise ValueError(f"不支持的记忆类型: {memory_type}")

    def retrieve_memories(
            self,
            query: str,
            memory_types: Optional[List[str]] = None,
            limit: int = 10,
            min_importance: float = 0.0,
            time_range: Optional[tuple] = None
    ) -> List[MemoryItem]:
        """检索记忆

        Args:
            query: 查询内容
            memory_types: 要检索的记忆类型列表
            limit: 返回数量限制
            min_importance: 最小重要性阈值
            time_range: 时间范围 (start_time, end_time)

        Returns:
            检索到的记忆列表
        """
        if not isinstance(query, str):
            raise TypeError("query 必须是字符串")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit 必须是整数")
        if isinstance(min_importance, bool) or not isinstance(min_importance, (int, float)):
            raise TypeError("min_importance 必须是数值")
        if not math.isfinite(float(min_importance)) or not 0.0 <= float(min_importance) <= 1.0:
            raise ValueError("min_importance 必须在 0 到 1 之间")
        if time_range is not None:
            if (
                    not isinstance(time_range, tuple)
                    or len(time_range) != 2
                    or not all(isinstance(value, datetime) for value in time_range)
                    or time_range[0] > time_range[1]
            ):
                raise ValueError("time_range 必须是按时间升序排列的 (start, end)")

        if memory_types is None:
            memory_types = list(self.memory_types.keys())
        else:
            if not isinstance(memory_types, (list, tuple, set)) or not all(
                    isinstance(memory_type, str) for memory_type in memory_types
            ):
                raise TypeError("memory_types 必须是字符串集合")
            unknown_types = set(memory_types) - set(self.memory_types)
            if unknown_types:
                raise ValueError(f"未启用的记忆类型: {sorted(unknown_types)}")
            memory_types = list(dict.fromkeys(memory_types))

        if limit <= 0 or not memory_types:
            return []
        min_importance = float(min_importance)

        # 从各个记忆类型中检索
        all_results = []
        successful_types = 0
        failures: Dict[str, Exception] = {}
        # Each backend may own all of the relevant results; dividing the limit
        # by backend count can starve the global top-k before merging.
        per_type_limit = limit

        for memory_type in memory_types:
            if memory_type in self.memory_types:
                memory_instance = self.memory_types[memory_type]
                try:
                    # 使用各个记忆类型自己的检索方法
                    type_results = memory_instance.retrieve(
                        query=query,
                        limit=per_type_limit,
                        min_importance=min_importance,
                        importance_threshold=min_importance,
                        time_range=time_range,
                        user_id=self.user_id
                    )
                    all_results.extend(
                        result for result in type_results
                        if result.user_id == self.user_id and result.importance >= min_importance
                    )
                    successful_types += 1
                except Exception as e:
                    logger.warning(f"检索 {memory_type} 记忆时出错: {e}")
                    failures[memory_type] = e
                    continue

        if successful_types == 0 and failures:
            failed_types = ", ".join(sorted(failures))
            raise RuntimeError(f"所有记忆后端检索失败: {failed_types}") from next(iter(failures.values()))

        # 按重要性和相关性排序
        all_results.sort(key=lambda x: x.importance, reverse=True)
        return all_results[:limit]

    def update_memory(
            self,
            memory_id: str,
            content: Optional[str] = None,
            importance: Optional[float] = None,
            metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """更新记忆

        Args:
            memory_id: 记忆ID
            content: 新内容
            importance: 新重要性
            metadata: 新元数据

        Returns:
            是否更新成功
        """
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id 必须是非空字符串")
        if content is not None and (not isinstance(content, str) or not content.strip()):
            raise ValueError("content 必须是非空字符串")
        if importance is not None and (
                isinstance(importance, bool)
                or not isinstance(importance, (int, float))
                or not math.isfinite(float(importance))
                or not 0.0 <= float(importance) <= 1.0
        ):
            raise ValueError("importance 必须是 0 到 1 之间的有限数值")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata 必须是字典")
        if content is None and importance is None and metadata is None:
            return False

        # 查找记忆所在的类型
        for memory_type, memory_instance in self.memory_types.items():
            if memory_instance.has_memory(memory_id, user_id=self.user_id):
                return memory_instance.update(
                    memory_id,
                    content,
                    importance,
                    metadata,
                    user_id=self.user_id,
                )

        logger.warning(f"未找到记忆: {memory_id}")
        return False

    def remove_memory(self, memory_id: str) -> bool:
        """删除记忆

        Args:
            memory_id: 记忆ID

        Returns:
            是否删除成功
        """
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("memory_id 必须是非空字符串")
        for memory_type, memory_instance in self.memory_types.items():
            if memory_instance.has_memory(memory_id, user_id=self.user_id):
                return memory_instance.remove(memory_id, user_id=self.user_id)

        logger.warning(f"未找到记忆: {memory_id}")
        return False

    def forget_memories(
            self,
            strategy: str = "importance_based",
            threshold: float = 0.1,
            max_age_days: int = 30
    ) -> int:
        """记忆遗忘机制

        Args:
            strategy: 遗忘策略 ("importance_based", "time_based", "capacity_based")
            threshold: 遗忘阈值
            max_age_days: 最大保存天数

        Returns:
            遗忘的记忆数量
        """
        total_forgotten = 0
        if strategy not in {"importance_based", "time_based", "capacity_based"}:
            raise ValueError(f"不支持的遗忘策略: {strategy}")
        if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(float(threshold))
                or not 0.0 <= float(threshold) <= 1.0
        ):
            raise ValueError("threshold 必须在 0 到 1 之间")
        if isinstance(max_age_days, bool) or not isinstance(max_age_days, int) or max_age_days < 0:
            raise ValueError("max_age_days 不能为负数")

        for memory_type, memory_instance in self.memory_types.items():
            if hasattr(memory_instance, 'forget'):
                forgotten = memory_instance.forget(
                    strategy,
                    threshold,
                    max_age_days,
                    user_id=self.user_id,
                )
                total_forgotten += forgotten

        logger.info(f"记忆遗忘完成: {total_forgotten} 条记忆")
        return total_forgotten

    def consolidate_memories(
            self,
            from_type: str = "working",
            to_type: str = "episodic",
            importance_threshold: float = 0.7
    ) -> int:
        """记忆整合 - 将重要的短期记忆转换为长期记忆

        Args:
            from_type: 源记忆类型
            to_type: 目标记忆类型
            importance_threshold: 重要性阈值

        Returns:
            整合的记忆数量
        """
        if not isinstance(from_type, str) or not isinstance(to_type, str):
            raise TypeError("from_type 和 to_type 必须是字符串")
        if from_type not in self.memory_types or to_type not in self.memory_types:
            logger.warning(f"记忆类型不存在: {from_type} -> {to_type}")
            return 0
        if from_type == to_type:
            raise ValueError("整合的来源类型和目标类型不能相同")
        if (
                isinstance(importance_threshold, bool)
                or not isinstance(importance_threshold, (int, float))
                or not math.isfinite(float(importance_threshold))
                or not 0.0 <= float(importance_threshold) <= 1.0
        ):
            raise ValueError("importance_threshold 必须在 0 到 1 之间")

        # 获取高重要性的源记忆
        source_memory = self.memory_types[from_type]
        target_memory = self.memory_types[to_type]

        # 获取需要整合的记忆
        try:
            all_memories = source_memory.get_all(user_id=self.user_id)
        except TypeError:
            all_memories = source_memory.get_all()
        candidates = [
            m for m in all_memories
            if m.user_id == self.user_id and m.importance >= importance_threshold
        ]

        consolidated_count = 0
        for memory in candidates:
            moved = memory.model_copy(deep=True)
            source_id = memory.id
            moved.id = str(uuid.uuid4())
            moved.memory_type = to_type
            moved.importance = min(1.0, moved.importance * 1.1)
            moved.metadata.update({
                "consolidated_from_id": source_id,
                "consolidated_from_type": from_type,
            })
            try:
                target_id = target_memory.add(moved)
            except Exception as exc:
                logger.warning(f"整合记忆 {memory.id} 写入目标失败: {exc}")
                continue
            target_id = target_id or moved.id
            source_error = None
            try:
                source_removed = source_memory.remove(source_id, user_id=self.user_id)
            except Exception as exc:
                source_removed = False
                source_error = exc

            if source_removed:
                consolidated_count += 1
            else:
                rollback_succeeded = False
                try:
                    rollback_succeeded = bool(
                        target_memory.remove(target_id, user_id=self.user_id)
                    )
                except Exception as rollback_exc:
                    logger.error(
                        f"整合记忆 {memory.id} 回滚目标写入失败: {rollback_exc}"
                    )
                failure_reason = f": {source_error}" if source_error else ""
                rollback_status = "已回滚目标写入" if rollback_succeeded else "目标回滚未成功"
                logger.warning(
                    f"整合记忆 {memory.id} 删除源记录失败{failure_reason}，{rollback_status}"
                )

        logger.info(f"记忆整合完成: {consolidated_count} 条记忆从 {from_type} 转移到 {to_type}")
        return consolidated_count

    def get_memory_stats(self) -> Dict[str, Any]:
        """获取记忆统计信息"""
        stats = {
            "user_id": self.user_id,
            "enabled_types": list(self.memory_types.keys()),
            "total_memories": 0,
            "memories_by_type": {},
            "config": {
                "max_capacity": self.config.max_capacity,
                "importance_threshold": self.config.importance_threshold,
                "decay_factor": self.config.decay_factor
            }
        }

        for memory_type, memory_instance in self.memory_types.items():
            type_stats = memory_instance.get_stats(user_id=self.user_id)
            stats["memories_by_type"][memory_type] = type_stats
            # 使用count字段（活跃记忆数），而不是total_count（包含已遗忘的）
            stats["total_memories"] += type_stats.get("count", 0)

        return stats

    def clear_all_memories(self):
        """清空当前用户的所有记忆。"""
        for memory_type, memory_instance in self.memory_types.items():
            memory_instance.clear(user_id=self.user_id)
        logger.info(f"用户 {self.user_id} 的所有记忆已清空")




    def _classify_memory_type(self, content: str, metadata: Optional[Dict[str, Any]]) -> str:
        """自动分类记忆类型"""
        if metadata and metadata.get("type") in self.memory_types:
            return metadata["type"]

        # 简单的分类逻辑，可以扩展为更复杂的分类器
        if self._is_episodic_content(content):
            candidate = "episodic"
        elif self._is_semantic_content(content):
            candidate = "semantic"
        else:
            candidate = "working"
        if candidate in self.memory_types:
            return candidate
        if "working" in self.memory_types:
            return "working"
        if self.memory_types:
            return next(iter(self.memory_types))
        raise ValueError("没有启用任何记忆类型")

    def _is_episodic_content(self, content: str) -> bool:
        """判断是否为情景记忆内容"""
        episodic_keywords = ["昨天", "今天", "明天", "上次", "记得", "发生", "经历"]
        return any(keyword in content for keyword in episodic_keywords)

    def _is_semantic_content(self, content: str) -> bool:
        """判断是否为语义记忆内容"""
        semantic_keywords = ["定义", "概念", "规则", "知识", "原理", "方法"]
        return any(keyword in content for keyword in semantic_keywords)

    def _calculate_importance(self, content: str, metadata: Optional[Dict[str, Any]]) -> float:
        """计算记忆重要性"""
        importance = 0.5  # 基础重要性

        # 基于内容长度
        if len(content) > 100:
            importance += 0.1

        # 基于关键词
        important_keywords = ["重要", "关键", "必须", "注意", "警告", "错误"]
        if any(keyword in content for keyword in important_keywords):
            importance += 0.2

        # 基于元数据
        if metadata:
            if metadata.get("priority") == "high":
                importance += 0.3
            elif metadata.get("priority") == "low":
                importance -= 0.2

        return max(0.0, min(1.0, importance))


    def __str__(self) -> str:
        stats = self.get_memory_stats()
        return f"MemoryManager(user={self.user_id}, total={stats['total_memories']})"
