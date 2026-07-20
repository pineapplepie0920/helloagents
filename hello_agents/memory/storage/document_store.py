import json
import os
import sqlite3
import threading
from abc import abstractmethod, ABC
from typing import Optional, Dict, Any, List


class DocumentStore(ABC):
    """文档存储基类"""

    @abstractmethod
    def add_memory(
            self,
            memory_id: str,
            user_id: str,
            content: str,
            memory_type: str,
            timestamp: int,
            importance: float,
            properties: Dict[str, Any] = None
    ) -> str:
        """添加记忆"""
        pass

    @abstractmethod
    def get_memory(
            self,
            memory_id: str,
            user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """获取单个记忆"""
        pass

    @abstractmethod
    def search_memories(
            self,
            user_id: Optional[str] = None,
            memory_type: Optional[str] = None,
            start_time: Optional[int] = None,
            end_time: Optional[int] = None,
            importance_threshold: Optional[float] = None,
            limit: int = 10
    ) -> List[Dict[str, Any]]:
        """搜索记忆"""
        pass

    @abstractmethod
    def update_memory(
            self,
            memory_id: str,
            content: str = None,
            importance: float = None,
            properties: Dict[str, Any] = None,
            user_id: Optional[str] = None,
    ) -> bool:
        """更新记忆"""
        pass

    @abstractmethod
    def delete_memory(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """删除记忆"""
        pass

    @abstractmethod
    def get_database_stats(self) -> Dict[str, Any]:
        """获取数据库统计信息"""
        pass

    @abstractmethod
    def add_document(self, content: str, metadata: Dict[str, Any] = None) -> str:
        """添加文档"""
        pass

    @abstractmethod
    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """获取文档"""
        pass


class SQLiteDocumentStore(DocumentStore):
    """SQLite文档存储实现"""

    _instances = {}  # 存储已创建的实例
    _initialized_dbs = set()  # 存储已初始化的数据库路径
    _instance_lock = threading.Lock()

    def __new__(cls, db_path: str = "./memory.db"):
        """单例模式，同一路径只创建一个实例"""
        abs_path = os.path.abspath(db_path)
        with cls._instance_lock:
            if abs_path not in cls._instances:
                instance = super(SQLiteDocumentStore, cls).__new__(cls)
                cls._instances[abs_path] = instance
        return cls._instances[abs_path]

    def __init__(self, db_path: str = "./memory.db"):
        with self._instance_lock:
            # 避免同一路径在并发构造时重复初始化。
            if hasattr(self, '_initialized'):
                return

            self.db_path = os.path.abspath(db_path)
            self.local = threading.local()

            # 确保目录存在
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

            if self.db_path not in self._initialized_dbs:
                self._init_database()
                self._initialized_dbs.add(self.db_path)
                print(f"[OK] SQLite 文档存储初始化完成: {self.db_path}")

            self._initialized = True

    def _get_connection(self):
        """获取线程本地连接"""
        if not hasattr(self.local, 'connection'):
            self.local.connection = sqlite3.connect(self.db_path, timeout=5.0)
            self.local.connection.row_factory = sqlite3.Row  # 使结果可以按列名访问
            self.local.connection.execute("PRAGMA foreign_keys = ON")
            self.local.connection.execute("PRAGMA busy_timeout = 5000")
        return self.local.connection

    def _init_database(self):
        """初始化数据库表"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # 创建用户表
        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS users
                       (
                           id
                           TEXT
                           PRIMARY
                           KEY,
                           name
                           TEXT,
                           properties
                           TEXT,
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP
                       )
                       """)

        # 创建记忆表
        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS memories
                       (
                           id
                           TEXT
                           PRIMARY
                           KEY,
                           user_id
                           TEXT
                           NOT
                           NULL,
                           content
                           TEXT
                           NOT
                           NULL,
                           memory_type
                           TEXT
                           NOT
                           NULL,
                           timestamp
                           INTEGER
                           NOT
                           NULL,
                           importance
                           REAL
                           NOT
                           NULL,
                           properties
                           TEXT,
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP,
                           updated_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP,
                           FOREIGN
                           KEY
                       (
                           user_id
                       ) REFERENCES users
                       (
                           id
                       )
                           )
                       """)

        # 创建概念表
        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS concepts
                       (
                           id
                           TEXT
                           PRIMARY
                           KEY,
                           name
                           TEXT
                           NOT
                           NULL,
                           description
                           TEXT,
                           properties
                           TEXT,
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP
                       )
                       """)

        # 创建记忆-概念关联表
        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS memory_concepts
                       (
                           memory_id
                           TEXT
                           NOT
                           NULL,
                           concept_id
                           TEXT
                           NOT
                           NULL,
                           relevance_score
                           REAL
                           DEFAULT
                           1.0,
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP,
                           PRIMARY
                           KEY
                       (
                           memory_id,
                           concept_id
                       ),
                           FOREIGN KEY
                       (
                           memory_id
                       ) REFERENCES memories
                       (
                           id
                       ) ON DELETE CASCADE,
                           FOREIGN KEY
                       (
                           concept_id
                       ) REFERENCES concepts
                       (
                           id
                       )
                         ON DELETE CASCADE
                           )
                       """)

        # 创建概念关系表
        cursor.execute("""
                       CREATE TABLE IF NOT EXISTS concept_relationships
                       (
                           from_concept_id
                           TEXT
                           NOT
                           NULL,
                           to_concept_id
                           TEXT
                           NOT
                           NULL,
                           relationship_type
                           TEXT
                           NOT
                           NULL,
                           strength
                           REAL
                           DEFAULT
                           1.0,
                           properties
                           TEXT,
                           created_at
                           TIMESTAMP
                           DEFAULT
                           CURRENT_TIMESTAMP,
                           PRIMARY
                           KEY
                       (
                           from_concept_id,
                           to_concept_id,
                           relationship_type
                       ),
                           FOREIGN KEY
                       (
                           from_concept_id
                       ) REFERENCES concepts
                       (
                           id
                       ) ON DELETE CASCADE,
                           FOREIGN KEY
                       (
                           to_concept_id
                       ) REFERENCES concepts
                       (
                           id
                       )
                         ON DELETE CASCADE
                           )
                       """)

        # 创建索引
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_memories_user_id ON memories (user_id)",
            "CREATE INDEX IF NOT EXISTS idx_memories_type ON memories (memory_type)",
            "CREATE INDEX IF NOT EXISTS idx_memories_timestamp ON memories (timestamp)",
            "CREATE INDEX IF NOT EXISTS idx_memories_importance ON memories (importance)",
            "CREATE INDEX IF NOT EXISTS idx_memory_concepts_memory ON memory_concepts (memory_id)",
            "CREATE INDEX IF NOT EXISTS idx_memory_concepts_concept ON memory_concepts (concept_id)"
        ]

        for index_sql in indexes:
            cursor.execute(index_sql)

        conn.commit()
        print("[OK] SQLite 数据库表和索引创建完成")

    def add_memory(
            self,
            memory_id: str,
            user_id: str,
            content: str,
            memory_type: str,
            timestamp: int,
            importance: float,
            properties: Dict[str, Any] = None
    ) -> str:
        """添加记忆"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # 确保用户存在
        cursor.execute("INSERT OR IGNORE INTO users (id, name) VALUES (?, ?)", (user_id, user_id))

        # 同一 ID 只能由原属用户更新；绝不允许 upsert 改写所有权。
        cursor.execute("""
            INSERT INTO memories
                (id, user_id, content, memory_type, timestamp, importance, properties, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                content = excluded.content,
                memory_type = excluded.memory_type,
                timestamp = excluded.timestamp,
                importance = excluded.importance,
                properties = excluded.properties,
                updated_at = CURRENT_TIMESTAMP
            WHERE memories.user_id = excluded.user_id
        """, (
            memory_id,
            user_id,
            content,
            memory_type,
            timestamp,
            importance,
            json.dumps(properties, ensure_ascii=False) if properties else None
        ))

        if cursor.rowcount == 0:
            owner_row = cursor.execute(
                "SELECT user_id FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
            if owner_row and owner_row["user_id"] != user_id:
                conn.rollback()
                raise PermissionError(f"memory_id {memory_id!r} 已属于其他用户")

        conn.commit()
        return memory_id

    def get_memory(
            self,
            memory_id: str,
            user_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """获取单个记忆"""
        conn = self._get_connection()
        cursor = conn.cursor()

        if user_id is None:
            cursor.execute("""
                           SELECT id, user_id, content, memory_type, timestamp, importance, properties, created_at
                           FROM memories
                           WHERE id = ?
                           """, (memory_id,))
        else:
            cursor.execute("""
                           SELECT id, user_id, content, memory_type, timestamp, importance, properties, created_at
                           FROM memories
                           WHERE id = ? AND user_id = ?
                           """, (memory_id, user_id))

        row = cursor.fetchone()
        if not row:
            return None

        return {
            "memory_id": row["id"],
            "user_id": row["user_id"],
            "content": row["content"],
            "memory_type": row["memory_type"],
            "timestamp": row["timestamp"],
            "importance": row["importance"],
            "properties": json.loads(row["properties"]) if row["properties"] else {},
            "created_at": row["created_at"]
        }

    def search_memories(
            self,
            user_id: Optional[str] = None,
            memory_type: Optional[str] = None,
            start_time: Optional[int] = None,
            end_time: Optional[int] = None,
            importance_threshold: Optional[float] = None,
            limit: int = 10
    ) -> List[Dict[str, Any]]:
        """搜索记忆"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # 构建查询条件
        where_conditions = []
        params = []

        if user_id is not None:
            where_conditions.append("user_id = ?")
            params.append(user_id)

        if memory_type is not None:
            where_conditions.append("memory_type = ?")
            params.append(memory_type)

        if start_time is not None:
            where_conditions.append("timestamp >= ?")
            params.append(start_time)

        if end_time is not None:
            where_conditions.append("timestamp <= ?")
            params.append(end_time)

        if importance_threshold is not None:
            where_conditions.append("importance >= ?")
            params.append(importance_threshold)

        where_clause = ""
        if where_conditions:
            where_clause = "WHERE " + " AND ".join(where_conditions)

        limit = int(limit)
        if limit <= 0:
            return []
        limit = min(limit, 100000)

        cursor.execute(f"""
            SELECT id, user_id, content, memory_type, timestamp, importance, properties, created_at
            FROM memories
            {where_clause}
            ORDER BY importance DESC, timestamp DESC
            LIMIT ?
        """, params + [limit])

        memories = []
        for row in cursor.fetchall():
            memories.append({
                "memory_id": row["id"],
                "user_id": row["user_id"],
                "content": row["content"],
                "memory_type": row["memory_type"],
                "timestamp": row["timestamp"],
                "importance": row["importance"],
                "properties": json.loads(row["properties"]) if row["properties"] else {},
                "created_at": row["created_at"]
            })

        return memories

    def update_memory(
            self,
            memory_id: str,
            content: str = None,
            importance: float = None,
            properties: Dict[str, Any] = None,
            user_id: Optional[str] = None,
    ) -> bool:
        """更新记忆"""
        conn = self._get_connection()
        cursor = conn.cursor()

        # 构建更新字段
        update_fields = []
        params = []

        if content is not None:
            update_fields.append("content = ?")
            params.append(content)

        if importance is not None:
            update_fields.append("importance = ?")
            params.append(importance)

        if properties is not None:
            existing = self.get_memory(memory_id, user_id=user_id)
            merged_properties = dict(existing.get("properties", {}) if existing else {})
            merged_properties.update(properties)
            update_fields.append("properties = ?")
            params.append(json.dumps(merged_properties, ensure_ascii=False))

        if not update_fields:
            return False

        update_fields.append("updated_at = CURRENT_TIMESTAMP")
        params.append(memory_id)
        where_clause = "id = ?"
        if user_id is not None:
            where_clause += " AND user_id = ?"
            params.append(user_id)

        cursor.execute(f"""
            UPDATE memories
            SET {', '.join(update_fields)}
            WHERE {where_clause}
        """, params)

        conn.commit()
        return cursor.rowcount > 0

    def delete_memory(self, memory_id: str, user_id: Optional[str] = None) -> bool:
        """删除记忆"""
        conn = self._get_connection()
        cursor = conn.cursor()

        if user_id is None:
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        else:
            cursor.execute(
                "DELETE FROM memories WHERE id = ? AND user_id = ?",
                (memory_id, user_id),
            )
        deleted_count = cursor.rowcount

        conn.commit()
        return deleted_count > 0

    def delete_memories(
            self,
            user_id: Optional[str] = None,
            memory_type: Optional[str] = None,
    ) -> List[str]:
        """Delete a scoped set of memories and return the deleted IDs."""
        if user_id is None and memory_type is None:
            raise ValueError("拒绝无 user_id/memory_type 约束的批量删除")
        conditions = []
        params = []
        if user_id is not None:
            conditions.append("user_id = ?")
            params.append(user_id)
        if memory_type is not None:
            conditions.append("memory_type = ?")
            params.append(memory_type)

        conn = self._get_connection()
        cursor = conn.cursor()
        where_clause = " AND ".join(conditions)
        cursor.execute(f"SELECT id FROM memories WHERE {where_clause}", params)
        ids = [row["id"] for row in cursor.fetchall()]
        cursor.execute(f"DELETE FROM memories WHERE {where_clause}", params)
        conn.commit()
        return ids

    def get_database_stats(self) -> Dict[str, Any]:
        """获取数据库统计信息"""
        conn = self._get_connection()
        cursor = conn.cursor()

        stats = {}

        # 统计各表的记录数
        tables = ["users", "memories", "concepts", "memory_concepts", "concept_relationships"]
        for table in tables:
            cursor.execute(f"SELECT COUNT(*) as count FROM {table}")
            stats[f"{table}_count"] = cursor.fetchone()["count"]

        # 统计记忆类型分布
        cursor.execute("""
                       SELECT memory_type, COUNT(*) as count
                       FROM memories
                       GROUP BY memory_type
                       """)
        memory_types = {}
        for row in cursor.fetchall():
            memory_types[row["memory_type"]] = row["count"]
        stats["memory_types"] = memory_types

        # 统计用户分布
        cursor.execute("""
                       SELECT user_id, COUNT(*) as count
                       FROM memories
                       GROUP BY user_id
                       ORDER BY count DESC
                           LIMIT 10
                       """)
        top_users = {}
        for row in cursor.fetchall():
            top_users[row["user_id"]] = row["count"]
        stats["top_users"] = top_users

        stats["store_type"] = "sqlite"
        stats["db_path"] = self.db_path

        return stats

    def add_document(self, content: str, metadata: Dict[str, Any] = None) -> str:
        """添加文档"""
        import uuid
        import time

        doc_id = str(uuid.uuid4())
        user_id = metadata.get("user_id", "system") if metadata else "system"

        return self.add_memory(
            memory_id=doc_id,
            user_id=user_id,
            content=content,
            memory_type="document",
            timestamp=int(time.time()),
            importance=0.5,
            properties=metadata or {}
        )

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """获取文档"""
        return self.get_memory(document_id)

    def close(self):
        """关闭数据库连接"""
        if hasattr(self.local, 'connection'):
            self.local.connection.close()
            delattr(self.local, 'connection')
            print("[OK] SQLite 连接已关闭")
