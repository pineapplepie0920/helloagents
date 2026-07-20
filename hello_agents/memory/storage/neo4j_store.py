import re
from datetime import datetime
from typing import Dict, Any, List, Optional

from loguru import logger

try:
    from neo4j import GraphDatabase
    from neo4j.exceptions import ServiceUnavailable, AuthError
    NEO4J_AVAILABLE = True
except ImportError:
    GraphDatabase = None
    ServiceUnavailable = AuthError = Exception
    NEO4J_AVAILABLE = False

class Neo4jGraphStore:
    """Neo4j图数据库存储实现"""

    IDENTIFIER_PATTERN = re.compile(r"^[A-Z_][A-Z0-9_]*$")

    @classmethod
    def _relationship_identifier(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("关系类型必须是字符串")
        normalized = value.strip().upper()
        if not cls.IDENTIFIER_PATTERN.fullmatch(normalized):
            raise ValueError(f"非法关系类型: {value!r}")
        return normalized

    def __init__(
            self,
            uri: str = "bolt://localhost:7687",
            username: str = "neo4j",
            password: str = "",
            database: str = "neo4j",
            max_connection_lifetime: int = 3600,
            max_connection_pool_size: int = 50,
            connection_acquisition_timeout: int = 60,
            **kwargs
    ):
        """
        初始化Neo4j图存储 (支持云API)

        Args:
            uri: Neo4j连接URI (本地: bolt://localhost:7687, 云: neo4j+s://xxx.databases.neo4j.io)
            username: 用户名
            password: 密码
            database: 数据库名称
            max_connection_lifetime: 最大连接生命周期(秒)
            max_connection_pool_size: 最大连接池大小
            connection_acquisition_timeout: 连接获取超时(秒)
        """
        if not NEO4J_AVAILABLE:
            raise ImportError(
                "neo4j未安装。请运行: pip install neo4j>=5.0.0"
            )

        self.uri = uri
        self.username = username
        self.password = password
        self.database = database

        # 初始化驱动
        self.driver = None
        self._initialize_driver(
            max_connection_lifetime=max_connection_lifetime,
            max_connection_pool_size=max_connection_pool_size,
            connection_acquisition_timeout=connection_acquisition_timeout
        )

        # 创建索引
        self._create_indexes()

    def _initialize_driver(self, **config):
        """初始化Neo4j驱动"""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password),
                **config
            )

            # 验证连接
            self.driver.verify_connectivity()

            # 检查是否是云服务
            if "neo4j.io" in self.uri or "aura" in self.uri.lower():
                logger.info(f"✅ 成功连接到Neo4j云服务: {self.uri}")
            else:
                logger.info(f"✅ 成功连接到Neo4j服务: {self.uri}")

        except AuthError as e:
            logger.error(f"❌ Neo4j认证失败: {e}")
            logger.info("💡 请检查用户名和密码是否正确")
            raise
        except ServiceUnavailable as e:
            logger.error(f"❌ Neo4j服务不可用: {e}")
            if "localhost" in self.uri:
                logger.info("💡 本地连接失败，可以考虑使用Neo4j Aura云服务")
                logger.info("💡 或启动本地服务: docker run -p 7474:7474 -p 7687:7687 neo4j:5.14")
            else:
                logger.info("💡 请检查URL和网络连接")
            raise
        except Exception as e:
            logger.error(f"❌ Neo4j连接失败: {e}")
            raise

    def _create_indexes(self):
        """创建必要的索引以提高查询性能"""
        indexes = [
            # 实体索引
            "CREATE INDEX entity_id_index IF NOT EXISTS FOR (e:Entity) ON (e.id)",
            "CREATE INDEX entity_name_index IF NOT EXISTS FOR (e:Entity) ON (e.name)",
            "CREATE INDEX entity_type_index IF NOT EXISTS FOR (e:Entity) ON (e.type)",

            # 记忆索引
            "CREATE INDEX memory_id_index IF NOT EXISTS FOR (m:Memory) ON (m.id)",
            "CREATE INDEX memory_type_index IF NOT EXISTS FOR (m:Memory) ON (m.memory_type)",
            "CREATE INDEX memory_timestamp_index IF NOT EXISTS FOR (m:Memory) ON (m.timestamp)",
        ]

        with self.driver.session(database=self.database) as session:
            for index_query in indexes:
                try:
                    session.run(index_query)
                except Exception as e:
                    logger.debug(f"索引创建跳过 (可能已存在): {e}")

        logger.info("✅ Neo4j索引创建完成")

    def add_entity(self, entity_id: str, name: str, entity_type: str, properties: Dict[str, Any] = None) -> bool:
        """
        添加实体节点

        Args:
            entity_id: 实体ID
            name: 实体名称
            entity_type: 实体类型
            properties: 附加属性

        Returns:
            bool: 是否成功
        """
        try:
            props = dict(properties or {})
            memory_id = props.pop("memory_id", None)
            user_id = props.pop("user_id", None)
            props.update({
                "id": entity_id,
                "name": name,
                "type": entity_type,
                "updated_at": datetime.now().isoformat()
            })

            query = """
            MERGE (e:Entity {id: $entity_id})
            ON CREATE SET e.created_at = $created_at
            SET e += $properties
            FOREACH (_ IN CASE WHEN $memory_id IS NULL THEN [] ELSE [1] END |
                SET e.memory_ids = CASE
                    WHEN e.memory_ids IS NULL THEN [$memory_id]
                    WHEN NOT $memory_id IN e.memory_ids THEN e.memory_ids + $memory_id
                    ELSE e.memory_ids END)
            FOREACH (_ IN CASE WHEN $user_id IS NULL THEN [] ELSE [1] END |
                SET e.user_ids = CASE
                    WHEN e.user_ids IS NULL THEN [$user_id]
                    WHEN NOT $user_id IN e.user_ids THEN e.user_ids + $user_id
                    ELSE e.user_ids END)
            RETURN e
            """

            with self.driver.session(database=self.database) as session:
                result = session.run(
                    query,
                    entity_id=entity_id,
                    properties=props,
                    created_at=datetime.now().isoformat(),
                    memory_id=memory_id,
                    user_id=user_id,
                )
                record = result.single()

                if record:
                    logger.debug(f"✅ 添加实体: {name} ({entity_type})")
                    return True
                return False

        except Exception as e:
            logger.error(f"❌ 添加实体失败: {e}")
            return False

    def add_relationship(
            self,
            from_entity_id: str,
            to_entity_id: str,
            relationship_type: str,
            properties: Dict[str, Any] = None
    ) -> bool:
        """
        添加实体间关系

        Args:
            from_entity_id: 源实体ID
            to_entity_id: 目标实体ID
            relationship_type: 关系类型
            properties: 关系属性

        Returns:
            bool: 是否成功
        """
        try:
            relationship_type = self._relationship_identifier(relationship_type)
            props = dict(properties or {})
            props.update({
                "type": relationship_type,
                "updated_at": datetime.now().isoformat()
            })
            memory_id = props.get("memory_id")

            identity = " {memory_id: $memory_id}" if memory_id is not None else ""
            query = f"""
            MATCH (from:Entity {{id: $from_id}})
            MATCH (to:Entity {{id: $to_id}})
            MERGE (from)-[r:{relationship_type}{identity}]->(to)
            ON CREATE SET r.created_at = $created_at
            SET r += $properties
            RETURN r
            """

            with self.driver.session(database=self.database) as session:
                result = session.run(
                    query,
                    from_id=from_entity_id,
                    to_id=to_entity_id,
                    properties=props,
                    memory_id=memory_id,
                    created_at=datetime.now().isoformat(),
                )
                record = result.single()

                if record:
                    logger.debug(f"✅ 添加关系: {from_entity_id} -{relationship_type}-> {to_entity_id}")
                    return True
                return False

        except Exception as e:
            logger.error(f"❌ 添加关系失败: {e}")
            return False

    def find_related_entities(
            self,
            entity_id: str,
            relationship_types: List[str] = None,
            max_depth: int = 2,
            limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        查找相关实体

        Args:
            entity_id: 起始实体ID
            relationship_types: 关系类型过滤
            max_depth: 最大搜索深度
            limit: 结果限制

        Returns:
            List[Dict]: 相关实体列表
        """
        try:
            max_depth = int(max_depth)
            limit = max(1, min(int(limit), 1000))
            if not 1 <= max_depth <= 5:
                raise ValueError("max_depth 必须在 1 到 5 之间")
            # 构建关系类型过滤
            rel_filter = ""
            if relationship_types:
                rel_types = "|".join(
                    self._relationship_identifier(item) for item in relationship_types
                )
                rel_filter = f":{rel_types}"

            query = f"""
            MATCH path = (start:Entity {{id: $entity_id}})-[r{rel_filter}*1..{max_depth}]-(related:Entity)
            WHERE start.id <> related.id
            RETURN DISTINCT related,
                   length(path) as distance,
                   [rel in relationships(path) | type(rel)] as relationship_path
            ORDER BY distance, related.name
            LIMIT $limit
            """

            with self.driver.session(database=self.database) as session:
                result = session.run(query, entity_id=entity_id, limit=limit)

                entities = []
                for record in result:
                    entity_data = dict(record["related"])
                    entity_data["distance"] = record["distance"]
                    entity_data["relationship_path"] = record["relationship_path"]
                    entities.append(entity_data)

                logger.debug(f"🔍 找到 {len(entities)} 个相关实体")
                return entities

        except Exception as e:
            logger.error(f"❌ 查找相关实体失败: {e}")
            return []

    def search_entities_by_name(self, name_pattern: str, entity_types: List[str] = None, limit: int = 20) -> List[
        Dict[str, Any]]:
        """
        按名称搜索实体

        Args:
            name_pattern: 名称模式 (支持部分匹配)
            entity_types: 实体类型过滤
            limit: 结果限制

        Returns:
            List[Dict]: 匹配的实体列表
        """
        try:
            limit = max(1, min(int(limit), 1000))
            # 构建类型过滤
            type_filter = ""
            params = {"pattern": f"(?i).*{re.escape(name_pattern)}.*", "limit": limit}

            if entity_types:
                type_filter = "AND e.type IN $types"
                params["types"] = entity_types

            query = f"""
            MATCH (e:Entity)
            WHERE e.name =~ $pattern {type_filter}
            RETURN e
            ORDER BY e.name
            LIMIT $limit
            """

            with self.driver.session(database=self.database) as session:
                result = session.run(query, **params)

                entities = []
                for record in result:
                    entity_data = dict(record["e"])
                    entities.append(entity_data)

                logger.debug(f"🔍 按名称搜索到 {len(entities)} 个实体")
                return entities

        except Exception as e:
            logger.error(f"❌ 按名称搜索实体失败: {e}")
            return []

    def get_entity_relationships(self, entity_id: str) -> List[Dict[str, Any]]:
        """
        获取实体的所有关系

        Args:
            entity_id: 实体ID

        Returns:
            List[Dict]: 关系列表
        """
        try:
            query = """
            MATCH (e:Entity {id: $entity_id})-[r]-(other:Entity)
            RETURN r, other,
                   CASE WHEN startNode(r).id = $entity_id THEN 'outgoing' ELSE 'incoming' END as direction
            """

            with self.driver.session(database=self.database) as session:
                result = session.run(query, entity_id=entity_id)

                relationships = []
                for record in result:
                    rel_data = dict(record["r"])
                    other_data = dict(record["other"])

                    relationship = {
                        "relationship": rel_data,
                        "other_entity": other_data,
                        "direction": record["direction"]
                    }
                    relationships.append(relationship)

                return relationships

        except Exception as e:
            logger.error(f"❌ 获取实体关系失败: {e}")
            return []

    def delete_entity(self, entity_id: str) -> bool:
        """
        删除实体及其所有关系

        Args:
            entity_id: 实体ID

        Returns:
            bool: 是否成功
        """
        try:
            query = """
            MATCH (e:Entity {id: $entity_id})
            DETACH DELETE e
            """

            with self.driver.session(database=self.database) as session:
                result = session.run(query, entity_id=entity_id)
                summary = result.consume()

                deleted_count = summary.counters.nodes_deleted
                logger.info(f"✅ 删除实体: {entity_id} (删除 {deleted_count} 个节点)")
                return deleted_count > 0

        except Exception as e:
            logger.error(f"❌ 删除实体失败: {e}")
            return False

    def delete_memory_data(
            self,
            user_id: Optional[str] = None,
            memory_ids: Optional[List[str]] = None,
    ) -> bool:
        """Delete only graph provenance attributable to a user or memory IDs."""
        memory_ids = list(memory_ids) if memory_ids else None
        if user_id is None and not memory_ids:
            raise ValueError("拒绝无 user_id/memory_ids 约束的图数据删除")
        try:
            with self.driver.session(database=self.database) as session:
                session.run(
                    """
                    MATCH ()-[r]-()
                    WHERE ($user_id IS NOT NULL AND r.user_id = $user_id)
                       OR ($memory_ids IS NOT NULL AND r.memory_id IN $memory_ids)
                    DELETE r
                    """,
                    user_id=user_id,
                    memory_ids=memory_ids,
                ).consume()
                session.run(
                    """
                    MATCH (e:Entity)
                    WHERE ($user_id IS NOT NULL AND $user_id IN coalesce(e.user_ids, []))
                       OR ($memory_ids IS NOT NULL AND any(mid IN coalesce(e.memory_ids, []) WHERE mid IN $memory_ids))
                    SET e.user_ids = CASE WHEN $user_id IS NULL
                            THEN coalesce(e.user_ids, [])
                            ELSE [uid IN coalesce(e.user_ids, []) WHERE uid <> $user_id] END,
                        e.memory_ids = CASE WHEN $memory_ids IS NULL
                            THEN coalesce(e.memory_ids, [])
                            ELSE [mid IN coalesce(e.memory_ids, []) WHERE NOT mid IN $memory_ids] END
                    """,
                    user_id=user_id,
                    memory_ids=memory_ids,
                ).consume()
                session.run(
                    """
                    MATCH (e:Entity)
                    WHERE e.memory_ids IS NOT NULL AND size(e.memory_ids) = 0 AND NOT (e)--()
                    DELETE e
                    """,
                ).consume()
            return True
        except Exception as exc:
            logger.error(f"❌ 删除记忆图数据失败: {exc}")
            return False

    def clear_all(self, confirm: bool = False) -> bool:
        """
        清空所有数据（仅管理员维护场景）。

        ``confirm`` 必须是布尔值 ``True``；字符串或其他 truthy
        值不会触发整库删除。

        Returns:
            bool: 是否成功
        """
        if confirm is not True:
            logger.warning("⚠️ 拒绝未明确确认的Neo4j整库清空操作")
            return False
        try:
            query = "MATCH (n) DETACH DELETE n"

            with self.driver.session(database=self.database) as session:
                result = session.run(query)
                summary = result.consume()

                deleted_nodes = summary.counters.nodes_deleted
                deleted_relationships = summary.counters.relationships_deleted

                logger.info(f"✅ 清空Neo4j数据库: 删除 {deleted_nodes} 个节点, {deleted_relationships} 个关系")
                return True

        except Exception as e:
            logger.error(f"❌ 清空数据库失败: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """
        获取图数据库统计信息

        Returns:
            Dict: 统计信息
        """
        try:
            queries = {
                "total_nodes": "MATCH (n) RETURN count(n) as count",
                "total_relationships": "MATCH ()-[r]->() RETURN count(r) as count",
                "entity_nodes": "MATCH (n:Entity) RETURN count(n) as count",
                "memory_nodes": "MATCH (n:Memory) RETURN count(n) as count",
            }

            stats = {}
            with self.driver.session(database=self.database) as session:
                for key, query in queries.items():
                    result = session.run(query)
                    record = result.single()
                    stats[key] = record["count"] if record else 0

            return stats

        except Exception as e:
            logger.error(f"❌ 获取统计信息失败: {e}")
            return {}

    def health_check(self) -> bool:
        """
        健康检查

        Returns:
            bool: 服务是否健康
        """
        try:
            with self.driver.session(database=self.database) as session:
                result = session.run("RETURN 1 as health")
                record = result.single()
                return record["health"] == 1
        except Exception as e:
            logger.error(f"❌ Neo4j健康检查失败: {e}")
            return False

    def __del__(self):
        """析构函数，清理资源"""
        self.close()

    def close(self) -> None:
        """Deterministically release the Neo4j driver."""
        if hasattr(self, 'driver') and self.driver:
            try:
                self.driver.close()
            except Exception:
                pass
            finally:
                self.driver = None
