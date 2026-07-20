from datetime import datetime, timedelta, timezone
import sys
from types import ModuleType, SimpleNamespace

import pytest
from pydantic import ValidationError

from hello_agents.core.database_config import DatabaseConfig
from hello_agents.memory.embedding import (
    LocalTransformerEmbedding,
    TFIDFEmbedding,
    _normalize_embedding_inputs,
)
from hello_agents.memory.manager import MemoryManager
from hello_agents.memory.memory_base import MemoryConfig, MemoryItem
from hello_agents.memory.storage.document_store import SQLiteDocumentStore
from hello_agents.memory.storage import neo4j_store as neo4j_store_module, qdrant_store as qdrant_store_module
from hello_agents.memory.storage.qdrant_store import QdrantConnectionManager
from hello_agents.memory.types import episodic as episodic_module, semantic as semantic_module
from hello_agents.memory.storage.neo4j_store import Neo4jGraphStore
from hello_agents.memory.types.episodic import EpisodicMemory
from hello_agents.memory.types.perceptual import PerceptualMemory
from hello_agents.memory.types.semantic import SemanticMemory
from hello_agents.memory.types.working import WorkingMemory
from hello_agents.tools.builtin.memory_tool import MemoryTool


def memory_item(
    item_id="id",
    user_id="user",
    content="important content",
    timestamp=None,
    importance=0.8,
    metadata=None,
):
    return MemoryItem(
        id=item_id,
        content=content,
        memory_type="working",
        user_id=user_id,
        timestamp=timestamp or datetime.now(),
        importance=importance,
        metadata=metadata or {},
    )


def test_memory_config_parses_environment_defaults_and_validates_ranges(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORY_STORE_PATH", str(tmp_path))
    monkeypatch.setenv("WORKING_MEMORY_CAPACITY", "7")
    monkeypatch.setenv("WORKING_MEMORY_TTL", "9")
    monkeypatch.setenv("WORKING_MEMORY_TOKENS", "123")
    monkeypatch.setenv("MEMORY_DECAY_FACTOR", "0.8")
    config = MemoryConfig()
    assert config.working_memory_capacity == 7
    assert config.working_memory_ttl == 9
    assert config.working_memory_tokens == 123
    assert config.decay_factor == 0.8
    with pytest.raises(ValidationError):
        MemoryConfig(working_memory_capacity=0)
    with pytest.raises(ValidationError):
        MemoryConfig(decay_factor=1.1)


def test_memory_item_and_working_memory_normalize_aware_timestamp():
    aware = datetime.now(timezone.utc)
    item = memory_item(timestamp=aware)
    assert item.timestamp.tzinfo is None
    working = WorkingMemory(MemoryConfig(working_memory_capacity=3, working_memory_tokens=100))
    assert working.add(item) == item.id
    assert working.retrieve("important", user_id="user") == [item]
    assert working.get_stats()["count"] == 1


def test_working_memory_ttl_capacity_and_user_scoped_clear():
    config = MemoryConfig(working_memory_capacity=2, working_memory_tokens=100, working_memory_ttl=5)
    working = WorkingMemory(config)
    expired = memory_item("old", "one", timestamp=datetime.now() - timedelta(minutes=10))
    working.add(expired)
    assert not working.has_memory("old")

    working.add(memory_item("one", "one", importance=0.1))
    working.add(memory_item("two", "two", importance=0.9))
    working.add(memory_item("three", "two", importance=0.8))
    assert len(working.get_all()) == 2
    assert not working.has_memory("one")
    working.clear(user_id="two")
    assert working.get_all() == []


def test_working_only_manager_falls_back_from_unavailable_auto_classification(tmp_path):
    manager = MemoryManager(
        MemoryConfig(storage_path=str(tmp_path)),
        user_id="tenant-a",
        enable_working=True,
        enable_episodic=False,
        enable_semantic=False,
        enable_perceptual=False,
    )
    memory_id = manager.add_memory("这是一个重要规则和知识", auto_classify=True)
    stored = manager.memory_types["working"].get_all("tenant-a")
    assert [item.id for item in stored] == [memory_id]
    assert stored[0].memory_type == "working"
    with pytest.raises(ValueError, match="非空字符串"):
        manager.add_memory(" ")

    with pytest.raises(TypeError, match="query"):
        manager.retrieve_memories(None)
    with pytest.raises(ValueError, match="未启用"):
        manager.retrieve_memories("query", memory_types=["semantic"])
    with pytest.raises(ValueError, match="min_importance"):
        manager.retrieve_memories("query", min_importance=float("nan"))
    with pytest.raises(ValueError, match="content"):
        manager.update_memory(memory_id, content=" ")
    with pytest.raises(ValueError, match="importance"):
        manager.update_memory(memory_id, importance=2)
    with pytest.raises(ValueError, match="memory_id"):
        manager.remove_memory(" ")


def test_memory_manager_retrieval_and_clear_are_user_scoped(tmp_path):
    manager = MemoryManager(
        MemoryConfig(storage_path=str(tmp_path)),
        user_id="current",
        enable_working=True,
        enable_episodic=False,
        enable_semantic=False,
        enable_perceptual=False,
    )
    working = manager.memory_types["working"]
    working.add(memory_item("own", "current", content="python rule", importance=0.9))
    working.add(memory_item("foreign", "other", content="python secret", importance=1.0))
    results = manager.retrieve_memories("python", min_importance=0.5)
    assert [item.id for item in results] == ["own"]
    assert not manager.update_memory("foreign", content="stolen")
    assert not manager.remove_memory("foreign")
    assert working.has_memory("foreign", user_id="other")
    assert working.get_all("other")[0].content == "python secret"
    manager.clear_all_memories()
    assert [item.id for item in working.get_all()] == ["foreign"]


def test_consolidation_writes_before_delete_and_rolls_back_on_failure(tmp_path):
    manager = MemoryManager(
        MemoryConfig(storage_path=str(tmp_path)),
        user_id="user",
        enable_working=True,
        enable_episodic=False,
        enable_semantic=False,
        enable_perceptual=False,
    )
    source = manager.memory_types["working"]
    source.add(memory_item("keep", "user", importance=0.9))

    class FailingTarget:
        def add(self, item):
            raise RuntimeError("target unavailable")

        def remove(self, item_id):
            return True

    manager.memory_types["target"] = FailingTarget()
    assert manager.consolidate_memories("working", "target", 0.7) == 0
    assert source.has_memory("keep")
    with pytest.raises(ValueError, match="不能相同"):
        manager.consolidate_memories("working", "working")


def test_consolidation_uses_a_new_id_with_shared_storage(tmp_path):
    manager = MemoryManager(
        MemoryConfig(storage_path=str(tmp_path)),
        user_id="user",
        enable_working=False,
        enable_episodic=False,
        enable_semantic=False,
        enable_perceptual=False,
    )
    shared = {"source-id": memory_item("source-id", "user", importance=0.9)}

    class SharedMemory:
        def __init__(self, memory_type):
            self.memory_type = memory_type

        def get_all(self, user_id=None):
            return [
                item for item in shared.values()
                if item.memory_type == self.memory_type
                and (user_id is None or item.user_id == user_id)
            ]

        def add(self, item):
            shared[item.id] = item.model_copy(deep=True)
            return item.id

        def remove(self, item_id, user_id=None):
            item = shared.get(item_id)
            if item is None or (user_id is not None and item.user_id != user_id):
                return False
            del shared[item_id]
            return True

    manager.memory_types = {
        "working": SharedMemory("working"),
        "episodic": SharedMemory("episodic"),
    }

    assert manager.consolidate_memories("working", "episodic", 0.7) == 1
    assert "source-id" not in shared
    assert len(shared) == 1
    moved = next(iter(shared.values()))
    assert moved.id != "source-id"
    assert moved.memory_type == "episodic"
    assert moved.metadata["consolidated_from_id"] == "source-id"


def test_consolidation_rolls_back_target_when_source_delete_raises(tmp_path):
    manager = MemoryManager(
        MemoryConfig(storage_path=str(tmp_path)),
        user_id="user",
        enable_working=False,
        enable_episodic=False,
        enable_semantic=False,
        enable_perceptual=False,
    )
    source_item = memory_item("source-id", "user", importance=0.9)
    target_items = {}

    class RaisingSource:
        def get_all(self, user_id=None):
            return [source_item]

        def remove(self, item_id, user_id=None):
            raise RuntimeError("source unavailable")

    class Target:
        def add(self, item):
            target_items[item.id] = item
            return item.id

        def remove(self, item_id, user_id=None):
            return target_items.pop(item_id, None) is not None

    manager.memory_types = {"working": RaisingSource(), "episodic": Target()}
    assert manager.consolidate_memories("working", "episodic") == 0
    assert target_items == {}


def test_memory_tool_working_only_contract_and_explicit_clear(tmp_path):
    tool = MemoryTool(
        user_id="user",
        memory_config=MemoryConfig(storage_path=str(tmp_path)),
        memory_types=["working"],
    )
    assert "参数必须是字典" in tool.run(None)
    assert "action" in tool.run({})
    assert "缺少参数" in tool.run({"action": "search"})
    assert "已添加" in tool.run({"action": "add", "content": "remember this"})
    assert "remember this" in tool.run({"action": "search", "query": "remember"})
    assert "confirm=true" in tool.run({"action": "clear_all", "confirm": "false"})
    assert tool.memory_manager.get_memory_stats()["total_memories"] == 1
    assert "已清空" in tool.run({"action": "clear_all", "confirm": True})
    assert tool.memory_manager.get_memory_stats()["total_memories"] == 0


def test_memory_tool_default_does_not_connect_to_external_backends(tmp_path):
    tool = MemoryTool(
        user_id="user",
        memory_config=MemoryConfig(storage_path=str(tmp_path)),
    )
    assert tool.memory_types == ["working"]
    assert list(tool.memory_manager.memory_types) == ["working"]


def test_sqlite_store_upsert_merge_search_and_scoped_delete(tmp_path):
    store = SQLiteDocumentStore(str(tmp_path / "memory.db"))
    store.add_memory("one", "alice", "first", "episodic", 10, 0.5, {"a": 1})
    store.add_memory("two", "bob", "second", "episodic", 20, 0.9, {"b": 2})
    store.add_memory("one", "alice", "updated", "episodic", 30, 0.8, {"c": 3})
    assert store.get_memory("one")["content"] == "updated"
    assert [item["memory_id"] for item in store.search_memories(user_id="alice")] == ["one"]
    assert store.update_memory("one", properties={"extra": True})
    assert store.get_memory("one")["properties"] == {"c": 3, "extra": True}
    with pytest.raises(PermissionError):
        store.add_memory("one", "bob", "stolen", "episodic", 40, 1.0, {})
    assert store.get_memory("one")["user_id"] == "alice"
    assert store.get_memory("one", user_id="bob") is None
    assert not store.update_memory("one", content="stolen", user_id="bob")
    assert not store.delete_memory("one", user_id="bob")
    assert store.get_memory("one", user_id="alice")["content"] == "updated"
    assert store.search_memories(limit=0) == []
    with pytest.raises(ValueError, match="拒绝无"):
        store.delete_memories()
    assert store.delete_memories(user_id="alice", memory_type="episodic") == ["one"]
    assert store.get_memory("two") is not None
    store.close()


def test_episodic_pattern_cache_uses_total_elapsed_seconds():
    episodic = EpisodicMemory.__new__(EpisodicMemory)
    expected = [{"pattern": "cached"}]
    episodic.patterns_cache = {"user_2": expected}
    episodic.last_pattern_analysis = datetime.now() - timedelta(minutes=30)
    episodic.episodes = []
    assert episodic.find_patterns("user", 2) is expected


def test_episodic_restart_stats_and_forget_use_persistent_store(tmp_path):
    store = SQLiteDocumentStore(str(tmp_path / "restart.db"))
    store.add_memory("persisted", "alice", "old", "episodic", 1, 0.01, {"session_id": "s"})

    class VectorStore:
        def __init__(self):
            self.deleted = []

        def get_collection_stats(self):
            return {"store_type": "qdrant", "points_count": 1}

        def count(self, where):
            return 1

        def delete_memories(self, ids):
            self.deleted.extend(ids)

    episodic = EpisodicMemory.__new__(EpisodicMemory)
    episodic.config = MemoryConfig(storage_path=str(tmp_path))
    episodic.doc_store = store
    episodic.vector_store = VectorStore()
    episodic.episodes = []
    episodic.sessions = {}
    episodic.patterns_cache = {}
    episodic.last_pattern_analysis = None

    assert episodic.get_stats(user_id="alice")["count"] == 1
    assert episodic.forget("importance_based", threshold=0.1, user_id="alice") == 1
    assert store.get_memory("persisted", user_id="alice") is None
    assert episodic.vector_store.deleted == ["persisted"]


def test_memory_clear_propagates_vector_backend_failure(tmp_path):
    store = SQLiteDocumentStore(str(tmp_path / "clear.db"))
    store.add_memory("memory", "alice", "value", "episodic", 1, 0.5, {})

    class BrokenVectorStore:
        def delete_memories(self, ids):
            raise RuntimeError("qdrant unavailable")

    episodic = EpisodicMemory.__new__(EpisodicMemory)
    episodic.doc_store = store
    episodic.vector_store = BrokenVectorStore()
    episodic.episodes = []
    episodic.sessions = {}
    episodic.patterns_cache = {}
    with pytest.raises(RuntimeError, match="qdrant unavailable"):
        episodic.clear("alice")


def test_memory_types_receive_explicit_database_config(monkeypatch, tmp_path):
    qdrant_calls = []

    class FakeVectorStore:
        def health_check(self):
            return True

    monkeypatch.setattr(episodic_module, "get_text_embedder", lambda: type("E", (), {"dimension": 7})())
    monkeypatch.setattr(episodic_module, "get_dimension", lambda default=384: default)
    monkeypatch.setattr(semantic_module, "get_text_embedder", lambda: type("E", (), {"dimension": 7})())
    monkeypatch.setattr(
        QdrantConnectionManager,
        "get_instance",
        classmethod(lambda cls, **kwargs: qdrant_calls.append(kwargs) or FakeVectorStore()),
    )
    config = MemoryConfig(
        storage_path=str(tmp_path),
        qdrant_url="http://explicit-qdrant",
        qdrant_api_key="secret",
        qdrant_collection="explicit-collection",
        qdrant_distance="dot",
        qdrant_timeout=17,
        neo4j_url="bolt://explicit-neo4j:7687",
        neo4j_username="neo-user",
        neo4j_password="neo-pass",
        neo4j_database="tenant-db",
        neo4j_max_connection_lifetime=11,
        neo4j_max_connection_pool_size=12,
        neo4j_connection_timeout=13,
    )
    EpisodicMemory(config)
    assert qdrant_calls[-1] == {
        "url": "http://explicit-qdrant",
        "api_key": "secret",
        "collection_name": "explicit-collection",
        "vector_size": 7,
        "distance": "dot",
        "timeout": 17,
    }

    neo4j_calls = []

    class FakeGraphStore:
        def __init__(self, **kwargs):
            neo4j_calls.append(kwargs)

        def health_check(self):
            return True

    monkeypatch.setattr(semantic_module, "Neo4jGraphStore", FakeGraphStore)
    semantic = SemanticMemory.__new__(SemanticMemory)
    semantic.config = config
    semantic._init_databases()
    assert qdrant_calls[-1]["collection_name"] == "explicit-collection"
    assert neo4j_calls[-1] == {
        "uri": "bolt://explicit-neo4j:7687",
        "username": "neo-user",
        "password": "neo-pass",
        "database": "tenant-db",
        "max_connection_lifetime": 11,
        "max_connection_pool_size": 12,
        "connection_acquisition_timeout": 13,
    }


def test_manager_raises_when_every_selected_memory_backend_fails(tmp_path):
    manager = MemoryManager(
        MemoryConfig(storage_path=str(tmp_path)),
        user_id="user",
        enable_working=False,
        enable_episodic=False,
        enable_semantic=False,
        enable_perceptual=False,
    )

    class BrokenMemory:
        def retrieve(self, **kwargs):
            raise RuntimeError("backend unavailable")

    manager.memory_types = {"broken": BrokenMemory()}
    with pytest.raises(RuntimeError, match="所有记忆后端检索失败"):
        manager.retrieve_memories("query")


def test_working_memory_future_timestamp_does_not_amplify_priority():
    working = WorkingMemory(MemoryConfig(decay_factor=0.5))
    future = datetime.now() + timedelta(days=1)
    assert working._calculate_time_decay(future) == 1.0


def test_local_transformer_reads_dimensions_without_probe_inference(monkeypatch):
    fake_sentence_transformers = ModuleType("sentence_transformers")

    class FakeSentenceTransformer:
        def __init__(self, model_name):
            self.model_name = model_name

        def get_sentence_embedding_dimension(self):
            return 13

        def encode(self, texts):
            raise AssertionError("初始化不应执行推理")

    fake_sentence_transformers.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_sentence_transformers)
    embedding = LocalTransformerEmbedding("fake-st")
    assert embedding.dimension == 13
    assert embedding._backend == "st"

    class FailingSentenceTransformer:
        def __init__(self, model_name):
            raise RuntimeError("force hf fallback")

    fake_sentence_transformers.SentenceTransformer = FailingSentenceTransformer
    fake_transformers = ModuleType("transformers")

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_name):
            return cls()

        def __call__(self, *args, **kwargs):
            raise AssertionError("初始化不应执行推理")

    class FakeModel:
        config = SimpleNamespace(hidden_size=17)

        @classmethod
        def from_pretrained(cls, model_name):
            return cls()

    fake_transformers.AutoTokenizer = FakeTokenizer
    fake_transformers.AutoModel = FakeModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    embedding = LocalTransformerEmbedding("fake-hf")
    assert embedding.dimension == 17
    assert embedding._backend == "hf"


def test_local_transformer_hf_pooling_ignores_padding():
    torch = pytest.importorskip("torch")
    hidden = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [100.0, 200.0]], [[5.0, 7.0], [90.0, 90.0], [80.0, 80.0]]]
    )
    attention_mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    pooled = LocalTransformerEmbedding._masked_mean_pool(hidden, attention_mask)
    assert torch.allclose(pooled, torch.tensor([[2.0, 3.0], [5.0, 7.0]]))


def test_embedding_inputs_are_typed_and_empty_batches_do_not_call_backends():
    assert _normalize_embedding_inputs("text") == (["text"], True)
    assert _normalize_embedding_inputs(("a", "b")) == (["a", "b"], False)
    with pytest.raises(TypeError):
        _normalize_embedding_inputs(None)
    with pytest.raises(TypeError):
        _normalize_embedding_inputs(["valid", 1])
    assert TFIDFEmbedding(max_features=16).encode([]) == []


def test_perceptual_clear_retains_other_users_perception_index():
    perceptual = PerceptualMemory.__new__(PerceptualMemory)
    first = memory_item("memory-a", "alice", metadata={"perception_id": "perception-a", "modality": "text"})
    second = memory_item("memory-b", "bob", metadata={"perception_id": "perception-b", "modality": "image"})
    perceptual.perceptual_memories = [first, second]
    perceptual.perceptions = {"perception-a": object(), "perception-b": object()}
    perceptual.modality_index = {"text": ["perception-a"], "image": ["perception-b"]}

    class FakeDocStore:
        def delete_memories(self, **kwargs):
            assert kwargs == {"user_id": "alice", "memory_type": "perceptual"}
            return ["memory-a"]

    class FakeStore:
        def __init__(self):
            self.deleted = []

        def delete_memories(self, ids):
            self.deleted.extend(ids)

    vector_store = FakeStore()
    perceptual.doc_store = FakeDocStore()
    perceptual.vector_stores = {"text": vector_store}
    perceptual.clear("alice")
    assert perceptual.perceptual_memories == [second]
    assert set(perceptual.perceptions) == {"perception-b"}
    assert perceptual.modality_index == {"image": ["perception-b"]}
    assert vector_store.deleted == ["memory-a"]


def test_semantic_ids_and_neo4j_relationship_identifiers_are_stable_and_strict():
    assert SemanticMemory._stable_id("entity", " OpenAI ") == SemanticMemory._stable_id(
        "entity", "openai"
    )
    assert Neo4jGraphStore._relationship_identifier("related_to") == "RELATED_TO"
    for malicious in ("REL] DELETE n", "REL TYPE", "REL:TYPE", ""):
        with pytest.raises(ValueError):
            Neo4jGraphStore._relationship_identifier(malicious)


def test_neo4j_clear_all_requires_literal_true_confirmation():
    class Counters:
        nodes_deleted = 2
        relationships_deleted = 1

    class Result:
        def consume(self):
            return type("Summary", (), {"counters": Counters()})()

    class Session:
        def __init__(self):
            self.queries = []

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def run(self, query):
            self.queries.append(query)
            return Result()

    class Driver:
        def __init__(self, session):
            self.fake_session = session

        def session(self, database):
            assert database == "neo4j"
            return self.fake_session

    session = Session()
    store = Neo4jGraphStore.__new__(Neo4jGraphStore)
    store.database = "neo4j"
    store.driver = Driver(session)

    assert store.clear_all() is False
    assert store.clear_all(confirm="true") is False
    assert session.queries == []
    assert store.clear_all(confirm=True) is True
    assert session.queries == ["MATCH (n) DETACH DELETE n"]


def test_database_connection_validation_closes_temporary_clients(monkeypatch):
    instances = []

    class FakeStore:
        def __init__(self, **kwargs):
            self.closed = False
            instances.append(self)

        def health_check(self):
            return True

        def close(self):
            self.closed = True

    monkeypatch.setattr(qdrant_store_module, "QdrantVectorStore", FakeStore)
    monkeypatch.setattr(neo4j_store_module, "Neo4jGraphStore", FakeStore)
    assert DatabaseConfig().validate_connections() == {"qdrant": True, "neo4j": True}
    assert len(instances) == 2
    assert all(instance.closed for instance in instances)
