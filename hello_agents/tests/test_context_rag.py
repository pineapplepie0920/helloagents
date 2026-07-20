import math
from datetime import datetime, timezone
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from hello_agents.context.builder import ContextBuilder, ContextConfig, ContextPacket
from hello_agents.memory.rag.document import Document, DocumentChunk, DocumentProcessor
from hello_agents.memory.rag import pipeline as rag_pipeline
from hello_agents.memory.storage.qdrant_store import QdrantVectorStore
from hello_agents.tools.builtin.rag_tool import RAGTool


class FakeMemoryTool:
    def __init__(self):
        self.calls = []

    def execute(self, action, **kwargs):
        self.calls.append((action, kwargs))
        return "记忆证据：项目使用 Python"


class FakeRAGTool:
    def run(self, parameters):
        assert parameters["action"] == "search"
        return "知识库证据：Pandas 可使用 category 降低内存"


def test_context_builder_includes_memory_rag_and_aware_timestamps():
    builder = ContextBuilder(
        memory_tool=FakeMemoryTool(),
        rag_tool=FakeRAGTool(),
        config=ContextConfig(max_tokens=800, reserve_ratio=0.1, min_relevance=0),
    )
    aware = ContextPacket(
        content="补充证据",
        timestamp=datetime.now(timezone.utc),
        relevance_score=1,
        metadata={"type": "knowledge"},
    )
    context = builder.build(
        "如何优化 Python Pandas 内存",
        system_instructions="只基于证据回答",
        additional_packets=[aware],
    )
    assert "[Role & Policies]" in context
    assert "[Evidence]" in context
    assert "Pandas 可使用 category" in context
    assert "补充证据" in context
    assert "记忆证据" in context


def test_context_selection_skips_oversized_packet_and_uses_remaining_budget():
    builder = ContextBuilder(config=ContextConfig(max_tokens=100, min_relevance=0))
    too_large = ContextPacket("large", token_count=20, relevance_score=1)
    fitting = ContextPacket("small", token_count=3, relevance_score=0.9)
    selected = builder._select([too_large, fitting], "query", available_tokes=10)
    assert fitting in selected
    assert too_large not in selected


def test_context_compression_never_exceeds_budget_and_has_fallback_tokenizer():
    builder = ContextBuilder(config=ContextConfig(max_tokens=100, min_relevance=0))
    compressed = builder._compress("section\n\n" + "value " * 200, 25)
    assert builder._count_tokens(compressed) <= 25

    builder._encoding = None
    assert builder._count_tokens("abcde") == 2
    assert len(builder._truncate_text("x" * 100, 3)) == 12


def test_document_processor_validates_and_reindexes_merged_chunks_per_document():
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=0)
    with pytest.raises(ValueError):
        DocumentProcessor(chunk_size=10, chunk_overlap=10)

    processor = DocumentProcessor(chunk_size=5, chunk_overlap=1)
    chunks = processor.process_document(Document("abcdefghijk", {"source": "a"}, "doc-a"))
    assert len(chunks) >= 2
    assert all(chunk.metadata["total_chunks"] == len(chunks) for chunk in chunks)

    mixed = [
        DocumentChunk("a", {}, doc_id="one", chunk_index=0),
        DocumentChunk("b", {}, doc_id="one", chunk_index=1),
        DocumentChunk("c", {}, doc_id="two", chunk_index=0),
        DocumentChunk("d", {}, doc_id="two", chunk_index=1),
    ]
    merged = processor.merge_chunks(mixed, max_length=3)
    assert [(item.doc_id, item.chunk_index) for item in merged] == [("one", 0), ("two", 0)]
    assert [item.metadata["total_chunks"] for item in merged] == [1, 1]


def test_embedding_batch_validation_is_atomic():
    vectors = [[9.0, 9.0]]
    with pytest.raises(ValueError, match="维度异常"):
        rag_pipeline._append_embedding_vectors(
            [[1.0, 2.0], [3.0]], vectors, dimension=2, expected_count=2, context="test"
        )
    assert vectors == [[9.0, 9.0]]
    with pytest.raises(ValueError, match="非有限"):
        rag_pipeline._append_embedding_vectors(
            [[math.nan, 1.0]], [], dimension=2, expected_count=1, context="test"
        )


def test_loader_uses_stable_document_ids_and_keeps_cross_document_provenance(tmp_path, monkeypatch):
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("same paragraph", encoding="utf-8")
    second.write_text("same paragraph", encoding="utf-8")
    monkeypatch.setattr(rag_pipeline, "_convert_to_markdown", lambda _: "same paragraph")
    monkeypatch.setattr(rag_pipeline, "_detect_lang", lambda _: "en")

    chunks = rag_pipeline.load_and_chunk_texts(
        [str(first), str(second)],
        namespace="tenant",
        document_ids=["logical-a", "logical-b"],
        source_names=["A", "B"],
    )
    assert len(chunks) == 2
    assert {item["metadata"]["source_path"] for item in chunks} == {"A", "B"}
    assert len({item["metadata"]["doc_id"] for item in chunks}) == 2

    repeated = rag_pipeline.load_and_chunk_texts(
        [str(first)], namespace="tenant", document_ids=["logical-a"], source_names=["A"]
    )
    assert repeated[0]["id"] == chunks[0]["id"]


def test_chunker_splits_a_single_oversized_paragraph():
    chunks = rag_pipeline._chunk_paragraphs(
        [{"content": "中" * 200, "start": 0, "end": 200, "heading_path": "H"}],
        chunk_tokens=10,
        overlap_tokens=2,
    )
    assert len(chunks) == 20
    assert all(rag_pipeline._approx_token_len(item["content"]) <= 10 for item in chunks)
    assert chunks[0]["start"] == 0
    assert chunks[-1]["end"] == 200

    unbroken = rag_pipeline._chunk_paragraphs(
        [{"content": "x" * 1000, "start": 0, "end": 1000, "heading_path": None}],
        chunk_tokens=10,
        overlap_tokens=0,
    )
    assert len(unbroken) > 1
    assert max(len(item["content"]) for item in unbroken) <= 80


class FakeEmbedder:
    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return [[float(index), 1.0] for index, _ in enumerate(texts)]


class FakeVectorStore:
    def __init__(self, add_success=True):
        self.add_success = add_success
        self.add_calls = []
        self.deleted = []
        self.filters = []

    def get_by_filter(self, where, limit=10):
        self.filters.append(where)
        return [
            {"id": "old-point", "metadata": {"memory_id": "old-chunk"}},
            {"id": "current-point", "metadata": {"memory_id": "new-chunk"}},
        ]

    def add_vectors(self, vectors, metadata, ids):
        self.add_calls.append((vectors, metadata, ids))
        return self.add_success

    def delete_vectors(self, ids):
        self.deleted.append(ids)
        return True


def test_index_chunks_strictly_embeds_then_removes_stale_document_points(monkeypatch):
    monkeypatch.setattr(rag_pipeline, "get_text_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(rag_pipeline, "get_dimension", lambda default=384: 2)
    store = FakeVectorStore()
    chunks = [{
        "id": "new-chunk",
        "content": "content",
        "metadata": {"doc_id": "doc", "namespace": "tenant"},
    }]
    rag_pipeline.index_chunks(store=store, chunks=chunks, rag_namespace="tenant")
    assert store.add_calls[0][2] == ["new-chunk"]
    assert store.filters[0]["doc_id"] == "doc"
    assert store.deleted == [["old-point"]]


def test_index_chunks_never_writes_when_embedding_is_invalid(monkeypatch):
    class BrokenEmbedder:
        def encode(self, texts):
            return [[1.0]] * len(texts)

    monkeypatch.setattr(rag_pipeline, "get_text_embedder", lambda: BrokenEmbedder())
    monkeypatch.setattr(rag_pipeline, "get_dimension", lambda default=384: 2)
    store = FakeVectorStore()
    with pytest.raises(RuntimeError, match="embedding 失败"):
        rag_pipeline.index_chunks(
            store=store,
            chunks=[{"id": "bad", "content": "content", "metadata": {"doc_id": "doc"}}],
        )
    assert store.add_calls == []


def test_qdrant_validation_and_stable_point_id_without_a_server():
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.collection_name = "collection"
    store.vector_size = 2
    first = store._normalize_point_id("logical-id")
    assert first == store._normalize_point_id("logical-id")
    with pytest.raises(ValueError, match="filter 不支持"):
        store._build_filter({"score": 0.5})
    with pytest.raises(ValueError, match="不支持"):
        store._build_filter({"tags": ["a"]})


def test_qdrant_rejects_existing_distance_mismatch_and_reports_actual_config():
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="distance-check",
        vectors_config=VectorParams(size=2, distance=Distance.COSINE),
    )
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.client = client
    store.collection_name = "distance-check"
    store.vector_size = 2
    store.distance = Distance.DOT
    store.hnsw_m = 16
    store.hnsw_ef_construct = 64

    with pytest.raises(ValueError, match="距离度量不匹配"):
        store._ensure_collection()

    info = store.get_collection_info()
    assert info["config"] == {"vector_size": 2, "distance": "Cosine"}
    client.close()


class ClearStore:
    def __init__(self):
        self.filters = []

    def delete_by_filter(self, where):
        self.filters.append(where)
        return True


def build_rag_tool_without_external_services(tmp_path):
    tool = RAGTool.__new__(RAGTool)
    ToolBase = __import__("hello_agents.tools.base", fromlist=["Tool"]).Tool
    ToolBase.__init__(tool, "rag", "test")
    tool.knowledge_base_path = str(tmp_path)
    tool.max_document_size = 1024 * 1024
    tool.rag_namespace = "tenant"
    tool.allowed_namespaces = {"tenant"}
    tool.allowed_document_roots = [Path(tmp_path).resolve()]
    tool.qdrant_url = None
    tool.qdrant_api_key = None
    tool.collection_name = "collection"
    tool.initialized = True
    tool.llm = None
    tool._pipelines = {}
    return tool


def test_rag_clear_requires_real_boolean_and_is_namespace_scoped(tmp_path):
    tool = build_rag_tool_without_external_services(tmp_path)
    store = ClearStore()
    tool._pipelines["tenant"] = {"store": store, "namespace": "tenant"}
    assert "请使用 confirm=true" in tool.run({"action": "clear", "confirm": "false"})
    assert store.filters == []
    assert "成功清空" in tool.run({"action": "clear", "confirm": True})
    assert store.filters == [{
        "rag_namespace": "tenant",
        "is_rag_data": True,
        "data_source": "rag_pipeline",
    }]


def test_rag_namespace_is_stably_mapped_and_requires_explicit_authorization(tmp_path):
    tool = build_rag_tool_without_external_services(tmp_path)
    user_namespace = "用户@example.com"
    storage_key = tool._namespace_storage_key(user_namespace)
    assert storage_key.startswith("ns_")
    assert storage_key == tool._namespace_storage_key(user_namespace)

    with pytest.raises(PermissionError, match="未授权"):
        tool._normalize_namespace(user_namespace)

    other_store = ClearStore()
    tool._pipelines[storage_key] = {"store": other_store, "namespace": storage_key}
    denied = tool.run({"action": "clear", "namespace": user_namespace, "confirm": True})
    assert "未授权" in denied
    assert other_store.filters == []

    tool.allowed_namespaces.add(storage_key)
    assert tool._normalize_namespace(user_namespace) == storage_key
    allowed = tool.run({"action": "clear", "namespace": user_namespace, "confirm": True})
    assert "成功清空" in allowed
    assert other_store.filters == [{
        "rag_namespace": storage_key,
        "is_rag_data": True,
        "data_source": "rag_pipeline",
    }]


def test_rag_add_text_uses_stable_id_and_removes_temp_file(tmp_path):
    tool = build_rag_tool_without_external_services(tmp_path)
    captured = {}

    def add_documents(**kwargs):
        captured.update(kwargs)
        assert Path(kwargs["file_paths"][0]).exists()
        return 1

    tool._pipelines["tenant"] = {
        "namespace": "tenant",
        "add_documents": add_documents,
    }
    result = tool.run({
        "action": "add_text",
        "text": "stable content",
        "document_id": "doc-1",
    })
    assert "文本已添加" in result
    assert captured["document_ids"] == ["doc-1"]
    assert captured["source_names"] == ["doc-1"]
    assert not Path(captured["file_paths"][0]).exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "namespace",
    ["../escape", "bad/name", ".hidden", "~user", "C:relative", "", " space"],
)
def test_rag_rejects_unsafe_namespaces(tmp_path, namespace):
    tool = build_rag_tool_without_external_services(tmp_path)
    with pytest.raises(ValueError):
        tool._normalize_namespace(namespace)
