import os
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

class MemoryItem(BaseModel):
    """记忆项数据结构"""
    id: str
    content: str
    memory_type: str
    user_id: str
    timestamp: datetime
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        """Keep one internal invariant: local wall-clock naive datetimes."""
        if value.tzinfo is not None and value.utcoffset() is not None:
            return value.astimezone().replace(tzinfo=None)
        return value

class MemoryConfig(BaseModel):
    model_config = ConfigDict(validate_default=True)

    # 存储路径
    storage_path: str = Field(default_factory=lambda: os.getenv("MEMORY_STORE_PATH", "./memory_data"))
    working_memory_capacity: int = Field(
        default_factory=lambda: int(os.getenv("WORKING_MEMORY_CAPACITY", "100")), gt=0
    )
    working_memory_ttl: int = Field(
        default_factory=lambda: int(os.getenv("WORKING_MEMORY_TTL", "60")),
        gt=0,
        description="工作记忆 TTL（分钟）",
    )
    working_memory_tokens: int = Field(
        default_factory=lambda: int(os.getenv("WORKING_MEMORY_TOKENS", "2000")), gt=0
    )

    # Shared lifecycle settings used by all memory implementations.
    max_capacity: int = Field(
        default_factory=lambda: int(os.getenv("MEMORY_MAX_CAPACITY", "10000")), gt=0
    )
    importance_threshold: float = Field(
        default_factory=lambda: float(os.getenv("MEMORY_IMPORTANCE_THRESHOLD", "0.1")),
        ge=0.0,
        le=1.0,
    )
    decay_factor: float = Field(
        default_factory=lambda: float(os.getenv("MEMORY_DECAY_FACTOR", "0.95")),
        gt=0.0,
        le=1.0,
    )

    qdrant_url: Optional[str] = Field(default_factory=lambda: os.getenv("QDRANT_URL"))
    qdrant_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("QDRANT_API_KEY"))
    qdrant_collection: str = Field(default_factory=lambda: os.getenv("QDRANT_COLLECTION", "hello_agents_vectors"))
    qdrant_vector_size: int = Field(default_factory=lambda: int(os.getenv("QDRANT_VECTOR_SIZE", "384")), gt=0)
    qdrant_distance: str = Field(default_factory=lambda: os.getenv("QDRANT_DISTANCE", "cosine"))
    qdrant_timeout: int = Field(default_factory=lambda: int(os.getenv("QDRANT_TIMEOUT", "30")), gt=0)

    neo4j_url: str = Field(default_factory=lambda: os.getenv("NEO4J_URL", "bolt://localhost:7687"))
    neo4j_username: str = Field(default_factory=lambda: os.getenv("NEO4J_USERNAME", "neo4j"))
    neo4j_password: str = Field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""))
    neo4j_database: str = Field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))
    neo4j_max_connection_lifetime: int = Field(
        default_factory=lambda: int(os.getenv("NEO4J_MAX_CONNECTION_LIFETIME", "3600")), gt=0
    )
    neo4j_max_connection_pool_size: int = Field(
        default_factory=lambda: int(os.getenv("NEO4J_MAX_CONNECTION_POOL_SIZE", "50")), gt=0
    )
    neo4j_connection_timeout: int = Field(
        default_factory=lambda: int(os.getenv("NEO4J_CONNECTION_TIMEOUT", "60")), gt=0
    )

    # 感知记忆特定配置
    perceptual_memory_modalities: List[str] = Field(
        default_factory=lambda: ["text", "image", "audio", "video"]
    )

class BaseMemory(ABC):
    """记忆基类

    定义所有记忆类型的通用接口和行为
    """

    def __init__(self, config: MemoryConfig, storage_backend=None):
        self.config = config
        self.storage = storage_backend
        self.memory_type = self.__class__.__name__.lower().replace("memory", "")

    @abstractmethod
    def add(self, memory_item: MemoryItem) -> str:
        """添加记忆项

        Args:
            memory_item: 记忆项对象

        Returns:
            记忆ID
        """
        pass

    @abstractmethod
    def retrieve(self, query: str, limit: int = 5, **kwargs) -> List[MemoryItem]:
        """检索相关记忆

        Args:
            query: 查询内容
            limit: 返回数量限制
            **kwargs: 其他检索参数

        Returns:
            相关记忆列表
        """
        pass

    @abstractmethod
    def update(self, memory_id: str, content: str = None,
               importance: float = None, metadata: Dict[str, Any] = None,
               user_id: Optional[str] = None) -> bool:
        """更新记忆

        Args:
            memory_id: 记忆ID
            content: 新内容
            importance: 新重要性
            metadata: 新元数据

        Returns:
            是否更新成功
        """
        pass

    @abstractmethod
    def remove(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """删除记忆

        Args:
            memory_id: 记忆ID

        Returns:
            是否删除成功
        """
        pass

    @abstractmethod
    def has_memory(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """检查记忆是否存在

        Args:
            memory_id: 记忆ID

        Returns:
            是否存在
        """
        pass

    @abstractmethod
    def clear(self, user_id: Optional[str] = None):
        """清空记忆；提供 user_id 时仅清理该用户。"""
        pass

    @abstractmethod
    def get_stats(self, user_id: Optional[str] = None) -> Dict[str, Any]:
        """获取记忆统计信息

        Returns:
            统计信息字典
        """
        pass

    def _generate_id(self) -> str:
        """生成记忆ID"""
        import uuid
        return str(uuid.uuid4())

    def _calculate_importance(self, content: str, base_importance: float = 0.5) -> float:
        """计算记忆重要性

        Args:
            content: 记忆内容
            base_importance: 基础重要性

        Returns:
            计算后的重要性分数
        """
        importance = base_importance

        # 基于内容长度
        if len(content) > 100:
            importance += 0.1

        # 基于关键词
        important_keywords = ["重要", "关键", "必须", "注意", "警告", "错误"]
        if any(keyword in content for keyword in important_keywords):
            importance += 0.2

        return max(0.0, min(1.0, importance))

    def __str__(self) -> str:
        stats = self.get_stats()
        return f"{self.__class__.__name__}(count={stats.get('count', 0)})"

    def __repr__(self) -> str:
        return self.__str__()
