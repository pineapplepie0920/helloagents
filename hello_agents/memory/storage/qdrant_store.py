import hashlib
import math
import os
import threading
import uuid
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple

from loguru import logger

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    from qdrant_client.http.models import (
        Distance, VectorParams, PointStruct,
        Filter, FieldCondition, MatchValue, SearchRequest
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    QdrantClient = None
    models = None


class QdrantConnectionManager:
    """Qdrant连接管理器 - 防止重复连接和初始化"""
    _instances = {}
    _lock = threading.Lock()

    @classmethod
    def get_instance(
            cls,
            url: Optional[str] = None,
            api_key: Optional[str] = None,
            collection_name: str = "hello_agents_vectors",
            vector_size: int = 384,
            distance: str = "cosine",
            timeout: int = 30,
            **kwargs
    ) -> 'QdrantVectorStore':
        """获取或创建Qdrant实例（单例模式）"""
        credential_fingerprint = hashlib.sha256((api_key or "").encode()).hexdigest()[:16]
        key = (
            url or "local",
            collection_name,
            int(vector_size),
            distance.lower(),
            int(timeout),
            credential_fingerprint,
            tuple(sorted((name, repr(value)) for name, value in kwargs.items())),
        )

        if key not in cls._instances:
            with cls._lock:
                # 双重检查锁定
                if key not in cls._instances:
                    logger.debug(f"🔄 创建新的Qdrant连接: {collection_name}")
                    cls._instances[key] = QdrantVectorStore(
                        url=url,
                        api_key=api_key,
                        collection_name=collection_name,
                        vector_size=vector_size,
                        distance=distance,
                        timeout=timeout,
                        **kwargs
                    )
                else:
                    logger.debug(f"♻️ 复用现有Qdrant连接: {collection_name}")
        else:
            logger.debug(f"♻️ 复用现有Qdrant连接: {collection_name}")

        return cls._instances[key]

    @classmethod
    def close_all(cls) -> None:
        """Close and forget cached stores, primarily for lifecycle management/tests."""
        with cls._lock:
            instances = list(cls._instances.values())
            cls._instances.clear()
        for instance in instances:
            instance.close()

class QdrantVectorStore:
    """Qdrant向量数据库存储实现"""

    def __init__(
            self,
            url: Optional[str] = None,
            api_key: Optional[str] = None,
            collection_name: str = "hello_agents_vectors",
            vector_size: int = 384,
            distance: str = "cosine",
            timeout: int = 30,
            **kwargs
    ):
        """
        初始化Qdrant向量存储 (支持云API)

        Args:
            url: Qdrant云服务URL (如果为None则使用本地)
            api_key: Qdrant云服务API密钥
            collection_name: 集合名称
            vector_size: 向量维度
            distance: 距离度量方式 (cosine, dot, euclidean)
            timeout: 连接超时时间
        """
        if not QDRANT_AVAILABLE:
            raise ImportError(
                "qdrant-client未安装。请运行: pip install qdrant-client>=1.6.0"
            )

        if not collection_name.strip():
            raise ValueError("collection_name 不能为空")
        if vector_size <= 0:
            raise ValueError("vector_size 必须大于 0")
        if timeout <= 0:
            raise ValueError("timeout 必须大于 0")

        self.url = url
        self.api_key = api_key
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.timeout = timeout
        # HNSW/Query params via env
        try:
            self.hnsw_m = int(os.getenv("QDRANT_HNSW_M", "32"))
        except Exception:
            self.hnsw_m = 32
        try:
            self.hnsw_ef_construct = int(os.getenv("QDRANT_HNSW_EF_CONSTRUCT", "256"))
        except Exception:
            self.hnsw_ef_construct = 256
        try:
            self.search_ef = int(os.getenv("QDRANT_SEARCH_EF", "128"))
        except Exception:
            self.search_ef = 128
        self.search_exact = os.getenv("QDRANT_SEARCH_EXACT", "0") == "1"

        # 距离度量映射
        distance_map = {
            "cosine": Distance.COSINE,
            "dot": Distance.DOT,
            "euclidean": Distance.EUCLID,
        }
        normalized_distance = distance.lower()
        if normalized_distance not in distance_map:
            raise ValueError(f"不支持的距离类型: {distance}")
        self.distance = distance_map[normalized_distance]

        # 初始化客户端
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        """初始化Qdrant客户端和集合"""
        try:
            # 根据配置创建客户端连接
            if self.url and self.api_key:
                # 使用云服务API
                self.client = QdrantClient(
                    url=self.url,
                    api_key=self.api_key,
                    timeout=self.timeout
                )
                logger.info(f"✅ 成功连接到Qdrant云服务: {self.url}")
            elif self.url:
                # 使用自定义URL（无API密钥）
                self.client = QdrantClient(
                    url=self.url,
                    timeout=self.timeout
                )
                logger.info(f"✅ 成功连接到Qdrant服务: {self.url}")
            else:
                # 使用本地服务（默认）
                self.client = QdrantClient(
                    host="localhost",
                    port=6333,
                    timeout=self.timeout
                )
                logger.info("✅ 成功连接到本地Qdrant服务: localhost:6333")

            # 检查连接
            collections = self.client.get_collections()

            # 创建或获取集合
            self._ensure_collection()

        except Exception as e:
            logger.error(f"❌ Qdrant连接失败: {e}")
            if not self.url:
                logger.info("💡 本地连接失败，可以考虑使用Qdrant云服务")
                logger.info("💡 或启动本地服务: docker run -p 6333:6333 qdrant/qdrant")
            else:
                logger.info("💡 请检查URL和API密钥是否正确")
            raise

    def _ensure_collection(self):
        """确保集合存在，不存在则创建"""
        try:
            # 检查集合是否存在
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]

            if self.collection_name in collection_names:
                existing_size, _ = self._get_collection_vector_config(self.collection_name)
                if existing_size is None:
                    raise ValueError(f"无法读取Qdrant集合 {self.collection_name} 的向量配置")
                if existing_size != self.vector_size:
                    original_name = self.collection_name
                    self.collection_name = self._dimensioned_collection_name(original_name)
                    logger.warning(
                        f"⚠️ Qdrant集合维度不匹配: {original_name} 实际{existing_size}维, "
                        f"请求{self.vector_size}维，切换到 {self.collection_name}"
                    )

            if self.collection_name in collection_names:
                self._validate_collection_schema(self.collection_name)

            if self.collection_name not in collection_names:
                # 创建新集合
                hnsw_cfg = None
                try:
                    hnsw_cfg = models.HnswConfigDiff(m=self.hnsw_m, ef_construct=self.hnsw_ef_construct)
                except Exception:
                    hnsw_cfg = None
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.vector_size,
                        distance=self.distance
                    ),
                    hnsw_config=hnsw_cfg
                )
                logger.info(f"✅ 创建Qdrant集合: {self.collection_name}")
            else:
                logger.info(f"✅ 使用现有Qdrant集合: {self.collection_name}")
                # 尝试更新 HNSW 配置
                try:
                    self.client.update_collection(
                        collection_name=self.collection_name,
                        hnsw_config=models.HnswConfigDiff(m=self.hnsw_m, ef_construct=self.hnsw_ef_construct)
                    )
                except Exception as ie:
                    logger.debug(f"跳过更新HNSW配置: {ie}")
            # 确保必要的payload索引
            self._ensure_payload_indexes()

        except Exception as e:
            logger.error(f"❌ 集合初始化失败: {e}")
            raise

    def _dimensioned_collection_name(self, collection_name: str) -> str:
        suffix = f"_{self.vector_size}d"
        if collection_name.endswith(suffix):
            return collection_name
        return f"{collection_name}{suffix}"

    def _get_collection_vector_size(self, collection_name: str) -> Optional[int]:
        size, _ = self._get_collection_vector_config(collection_name)
        return size

    @staticmethod
    def _extract_collection_vector_config(collection_info: Any) -> Tuple[Optional[int], Optional[Any]]:
        params = getattr(getattr(collection_info, "config", None), "params", None)
        vectors_config = getattr(params, "vectors", None)
        vector_params = vectors_config
        if isinstance(vectors_config, dict):
            vector_params = vectors_config.get("")
            if vector_params is None and len(vectors_config) == 1:
                vector_params = next(iter(vectors_config.values()))
        if not hasattr(vector_params, "size"):
            return None, None
        return int(vector_params.size), getattr(vector_params, "distance", None)

    def _get_collection_vector_config(
            self,
            collection_name: str,
    ) -> Tuple[Optional[int], Optional[Any]]:
        try:
            collection_info = self.client.get_collection(collection_name)
            return self._extract_collection_vector_config(collection_info)
        except Exception as e:
            logger.debug(f"无法读取Qdrant集合向量配置: {collection_name}, {e}")
        return None, None

    @staticmethod
    def _distance_name(distance: Any) -> str:
        return str(getattr(distance, "value", distance)).strip().lower()

    def _validate_collection_schema(self, collection_name: str) -> None:
        actual_size, actual_distance = self._get_collection_vector_config(collection_name)
        if actual_size is None or actual_distance is None:
            raise ValueError(f"无法读取Qdrant集合 {collection_name} 的向量配置")
        if actual_size != self.vector_size:
            raise ValueError(
                f"Qdrant集合 {collection_name} 维度不匹配: "
                f"实际{actual_size}维, 请求{self.vector_size}维"
            )
        if self._distance_name(actual_distance) != self._distance_name(self.distance):
            raise ValueError(
                f"Qdrant集合 {collection_name} 距离度量不匹配: "
                f"实际{getattr(actual_distance, 'value', actual_distance)}, "
                f"请求{getattr(self.distance, 'value', self.distance)}"
            )

    def _ensure_payload_indexes(self):
        """为常用过滤字段创建payload索引"""
        try:
            index_fields = [
                ("memory_type", models.PayloadSchemaType.KEYWORD),
                ("user_id", models.PayloadSchemaType.KEYWORD),
                ("memory_id", models.PayloadSchemaType.KEYWORD),
                ("timestamp", models.PayloadSchemaType.INTEGER),
                ("modality", models.PayloadSchemaType.KEYWORD),  # 感知记忆模态筛选
                ("source", models.PayloadSchemaType.KEYWORD),
                ("external", models.PayloadSchemaType.BOOL),
                ("namespace", models.PayloadSchemaType.KEYWORD),
                # RAG相关字段索引
                ("is_rag_data", models.PayloadSchemaType.BOOL),
                ("rag_namespace", models.PayloadSchemaType.KEYWORD),
                ("data_source", models.PayloadSchemaType.KEYWORD),
                ("doc_id", models.PayloadSchemaType.KEYWORD),
            ]
            for field_name, schema_type in index_fields:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=schema_type,
                    )
                except Exception as ie:
                    # 索引已存在会报错，忽略
                    logger.debug(f"索引 {field_name} 已存在或创建失败: {ie}")
        except Exception as e:
            logger.debug(f"创建payload索引时出错: {e}")

    def add_vectors(
            self,
            vectors: List[List[float]],
            metadata: List[Dict[str, Any]],
            ids: Optional[List[str]] = None
    ) -> bool:
        """
        添加向量到Qdrant

        Args:
            vectors: 向量列表
            metadata: 元数据列表
            ids: 可选的ID列表

        Returns:
            bool: 是否成功
        """
        if not vectors:
            logger.warning("⚠️ 向量列表为空")
            return False
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in vectors]
        if not (len(vectors) == len(metadata) == len(ids)):
            raise ValueError(
                f"vectors/metadata/ids 长度必须一致: {len(vectors)}/{len(metadata)}/{len(ids)}"
            )

        points = []
        for index, (vector, meta, point_id) in enumerate(zip(vectors, metadata, ids)):
            if not isinstance(meta, dict):
                raise ValueError(f"metadata[{index}] 必须是字典")
            try:
                normalized_vector = [float(value) for value in vector]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"vector[{index}] 不是有效数值向量") from exc
            if len(normalized_vector) != self.vector_size:
                raise ValueError(
                    f"vector[{index}] 维度不匹配: 期望{self.vector_size}, 实际{len(normalized_vector)}"
                )
            if not all(math.isfinite(value) for value in normalized_vector):
                raise ValueError(f"vector[{index}] 包含非有限值")

            now = int(datetime.now().timestamp())
            meta_with_timestamp = meta.copy()
            meta_with_timestamp.setdefault("timestamp", now)
            meta_with_timestamp["added_at"] = now
            if "external" in meta_with_timestamp and not isinstance(meta_with_timestamp["external"], bool):
                value = meta_with_timestamp["external"]
                meta_with_timestamp["external"] = str(value).lower() in ("1", "true", "yes")
            points.append(PointStruct(
                id=self._normalize_point_id(point_id),
                vector=normalized_vector,
                payload=meta_with_timestamp,
            ))

        try:
            logger.info \
                (f"[Qdrant] add_vectors start: n_vectors={len(vectors)} n_meta={len(metadata)} collection={self.collection_name}")
            # 批量插入
            logger.info(f"[Qdrant] upsert begin: points={len(points)}")
            operation_info = self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )
            logger.info("[Qdrant] upsert done")

            logger.info(f"✅ 成功添加 {len(points)} 个向量到Qdrant")
            return True

        except Exception as e:
            logger.error(f"❌ 添加向量失败: {e}")
            return False

    def _normalize_point_id(self, point_id: Any) -> Any:
        if isinstance(point_id, int) and not isinstance(point_id, bool) and point_id >= 0:
            return point_id
        if isinstance(point_id, str):
            if not point_id.strip():
                raise ValueError("Qdrant point id 不能为空")
            try:
                return str(uuid.UUID(point_id))
            except ValueError:
                return str(uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"hello-agents:qdrant:{self.collection_name}:{point_id}",
                ))
        raise ValueError(f"不支持的 Qdrant point id: {point_id!r}")

    def _build_filter(self, where: Optional[Dict[str, Any]]) -> Optional[Filter]:
        if not where:
            return None
        conditions = []
        for key, value in where.items():
            if not isinstance(key, str) or not key:
                raise ValueError("Qdrant filter key 必须是非空字符串")
            # MatchValue supports keyword/integer/boolean equality. Floats need
            # an explicit Range condition and must not be accepted silently.
            if not isinstance(value, (str, int, bool)) or value is None:
                raise ValueError(f"Qdrant filter 不支持 {key}={value!r}")
            conditions.append(FieldCondition(key=key, match=MatchValue(value=value)))
        return Filter(must=conditions)

    def search_similar(
            self,
            query_vector: List[float],
            limit: int = 10,
            score_threshold: Optional[float] = None,
            where: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        搜索相似向量

        Args:
            query_vector: 查询向量
            limit: 返回结果数量限制
            score_threshold: 相似度阈值
            where: 过滤条件

        Returns:
            List[Dict]: 搜索结果
        """
        try:
            limit = int(limit)
            if limit <= 0:
                return []
            limit = min(limit, 1000)
            normalized_query = [float(value) for value in query_vector]
            if len(normalized_query) != self.vector_size:
                raise ValueError(f"查询向量维度错误: 期望{self.vector_size}, 实际{len(query_vector)}")
            if not all(math.isfinite(value) for value in normalized_query):
                raise ValueError("查询向量包含非有限值")
            if score_threshold is not None and not math.isfinite(float(score_threshold)):
                raise ValueError("score_threshold 必须是有限数值")

            # 构建过滤器
            query_filter = self._build_filter(where)

            # 执行搜索
            # 搜索参数
            search_params = None
            try:
                search_params = models.SearchParams(hnsw_ef=self.search_ef, exact=self.search_exact)
            except Exception:
                search_params = None
            if hasattr(self.client, "query_points"):
                search_response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=normalized_query,
                    query_filter=query_filter,
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                    with_vectors=False,
                    search_params=search_params
                )
                search_result = getattr(search_response, "points", search_response)
            else:
                search_result = self.client.search(
                    collection_name=self.collection_name,
                    query_vector=normalized_query,
                    query_filter=query_filter,
                    limit=limit,
                    score_threshold=score_threshold,
                    with_payload=True,
                    with_vectors=False,
                    search_params=search_params
                )

            # 转换结果格式
            results = []
            for hit in search_result:
                result = {
                    "id": hit.id,
                    "score": hit.score,
                    "metadata": hit.payload or {}
                }
                results.append(result)

            logger.debug(f"🔍 Qdrant搜索返回 {len(results)} 个结果")
            return results

        except Exception as e:
            logger.error(f"❌ 向量搜索失败: {e}")
            raise

    def delete_vectors(self, ids: List[str]) -> bool:
        """
        删除向量

        Args:
            ids: 要删除的向量ID列表

        Returns:
            bool: 是否成功
        """
        try:
            if not ids:
                return True

            operation_info = self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=[self._normalize_point_id(point_id) for point_id in ids]
                ),
                wait=True
            )

            logger.info(f"✅ 成功删除 {len(ids)} 个向量")
            return True

        except Exception as e:
            logger.error(f"❌ 删除向量失败: {e}")
            return False

    def delete_by_filter(self, where: Dict[str, Any]) -> bool:
        """Delete only points matching all payload conditions."""
        query_filter = self._build_filter(where)
        if query_filter is None:
            raise ValueError("拒绝无过滤条件的删除")
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=query_filter),
                wait=True,
            )
            return True
        except Exception as exc:
            logger.error(f"❌ 按过滤条件删除向量失败: {exc}")
            return False

    def count(self, where: Optional[Dict[str, Any]] = None) -> int:
        """Count points, optionally within a strict payload filter."""
        response = self.client.count(
            collection_name=self.collection_name,
            count_filter=self._build_filter(where),
            exact=True,
        )
        return int(getattr(response, "count", 0))

    def get_by_filter(self, where: Dict[str, Any], limit: int = 10) -> List[Dict[str, Any]]:
        """Read payloads matching a strict filter without vector similarity."""
        limit = int(limit)
        if limit <= 0:
            return []
        remaining = min(limit, 100000)
        offset = None
        results: List[Dict[str, Any]] = []
        query_filter = self._build_filter(where)
        while remaining > 0:
            records, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=min(remaining, 1000),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            results.extend(
                {"id": record.id, "metadata": record.payload or {}}
                for record in records
            )
            remaining -= len(records)
            if not records or next_offset is None:
                break
            offset = next_offset
        return results

    def clear_collection(self, confirm: bool = False) -> bool:
        """
        清空集合

        Returns:
            bool: 是否成功
        """
        if confirm is not True:
            logger.warning("⚠️ 拒绝未明确确认的集合清空操作")
            return False
        try:
            # 删除并重新创建集合
            self.client.delete_collection(collection_name=self.collection_name)
            self._ensure_collection()

            logger.info(f"✅ 成功清空Qdrant集合: {self.collection_name}")
            return True

        except Exception as e:
            logger.error(f"❌ 清空集合失败: {e}")
            return False

    def delete_memories(self, memory_ids: List[str]):
        """
        删除指定记忆（通过payload中的 memory_id 过滤删除）

        注意：由于写入时可能将非UUID的点ID转换为UUID，这里不再依赖点ID，
        而是通过payload中的memory_id来匹配删除，确保一致性。
        """
        try:
            if not memory_ids:
                return
            # 构建 should 过滤条件：memory_id 等于任一给定值
            conditions = [
                FieldCondition(key="memory_id", match=MatchValue(value=mid))
                for mid in memory_ids
            ]
            query_filter = Filter(should=conditions)
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=query_filter),
                wait=True,
            )
            logger.info(f"✅ 成功按memory_id删除 {len(memory_ids)} 个Qdrant向量")
        except Exception as e:
            logger.error(f"❌ 删除记忆失败: {e}")
            raise

    def get_collection_info(self) -> Dict[str, Any]:
        """
        获取集合信息

        Returns:
            Dict: 集合信息
        """
        try:
            collection_info = self.client.get_collection(self.collection_name)
            actual_size, actual_distance = self._extract_collection_vector_config(collection_info)

            points_count = getattr(collection_info, "points_count", 0) or 0
            vectors_count = getattr(collection_info, "vectors_count", None)
            info = {
                "name": self.collection_name,
                "vectors_count": points_count if vectors_count is None else vectors_count,
                "indexed_vectors_count": getattr(collection_info, "indexed_vectors_count", 0) or 0,
                "points_count": points_count,
                "segments_count": getattr(collection_info, "segments_count", 0) or 0,
                "config": {
                    "vector_size": actual_size,
                    "distance": getattr(actual_distance, "value", actual_distance),
                }
            }

            return info

        except Exception as e:
            logger.error(f"❌ 获取集合信息失败: {e}")
            return {}

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        获取集合统计信息（兼容抽象接口）
        """
        info = self.get_collection_info()
        if not info:
            return {"store_type": "qdrant", "name": self.collection_name}
        info["store_type"] = "qdrant"
        return info

    def health_check(self) -> bool:
        """
        健康检查

        Returns:
            bool: 服务是否健康
        """
        try:
            # 尝试获取集合列表
            collections = self.client.get_collections()
            return True
        except Exception as e:
            logger.error(f"❌ Qdrant健康检查失败: {e}")
            return False

    def __del__(self):
        """析构函数，清理资源"""
        self.close()

    def close(self) -> None:
        """Close the underlying client."""
        if hasattr(self, 'client') and self.client:
            try:
                self.client.close()
            except Exception:
                pass
