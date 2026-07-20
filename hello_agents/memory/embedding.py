import os
import threading
from typing import Optional, Union, List

import numpy as np
from loguru import logger

class EmbeddingModel:
    """嵌入模型基类（最小接口）"""

    def encode(self, texts: Union[str, List[str]]):
        raise NotImplementedError

    @property
    def dimension(self) -> int:
        raise NotImplementedError


def _normalize_embedding_inputs(texts: Union[str, List[str]]) -> tuple[List[str], bool]:
    """Normalize the embedding contract and reject accidental bytes/None input."""
    if isinstance(texts, str):
        inputs = [texts]
        single = True
    elif isinstance(texts, (list, tuple)):
        inputs = list(texts)
        single = False
    else:
        raise TypeError("embedding input 必须是字符串或字符串列表")
    if not all(isinstance(text, str) for text in inputs):
        raise TypeError("embedding input 列表只能包含字符串")
    return inputs, single


class LocalTransformerEmbedding(EmbeddingModel):
    """本地Transformer嵌入（优先 sentence-transformers，缺失回退 transformers+torch）"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._backend = None  # "st" 或 "hf"
        self._st_model = None
        self._hf_tokenizer = None
        self._hf_model = None
        self._dimension = None
        self._load_backend()

    def _load_backend(self):
        # 优先 sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer
            self._st_model = SentenceTransformer(self.model_name)
            dimension_getter = getattr(self._st_model, "get_embedding_dimension", None)
            if dimension_getter is None:
                dimension_getter = self._st_model.get_sentence_embedding_dimension
            self._dimension = int(dimension_getter())
            if self._dimension <= 0:
                raise ValueError("sentence-transformers 模型未提供有效的嵌入维度")
            self._backend = "st"
            return
        except Exception:
            self._st_model = None

        # 回退 transformers
        try:
            from transformers import AutoTokenizer, AutoModel
            self._hf_tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._hf_model = AutoModel.from_pretrained(self.model_name)
            eval_method = getattr(self._hf_model, "eval", None)
            if callable(eval_method):
                eval_method()
            self._dimension = self._get_hf_dimension(self._hf_model.config)
            self._backend = "hf"
            return
        except Exception:
            self._hf_tokenizer = None
            self._hf_model = None

        raise ImportError("未找到可用的本地嵌入后端，请安装 sentence-transformers 或 transformers+torch")

    @staticmethod
    def _get_hf_dimension(config) -> int:
        """从 Hugging Face 模型配置读取输出维度，避免初始化时额外推理。"""
        candidate_configs = [config, getattr(config, "text_config", None)]
        for candidate in candidate_configs:
            if candidate is None:
                continue
            for attribute in ("hidden_size", "d_model", "dim"):
                value = getattr(candidate, attribute, None)
                if value is not None and int(value) > 0:
                    return int(value)
        raise ValueError("Hugging Face 模型配置未提供有效的嵌入维度")

    @staticmethod
    def _masked_mean_pool(last_hidden_state, attention_mask):
        """只对有效 token 求平均，避免 padding 改变嵌入结果。"""
        if attention_mask is None:
            return last_hidden_state.mean(dim=1)
        mask = attention_mask.unsqueeze(-1).to(dtype=last_hidden_state.dtype)
        summed = (last_hidden_state * mask).sum(dim=1)
        denominator = mask.sum(dim=1).clamp(min=1e-9)
        return summed / denominator

    def encode(self, texts: Union[str, List[str]]):
        inputs, single = _normalize_embedding_inputs(texts)
        if not inputs:
            return []

        if self._backend == "st":
            vecs = self._st_model.encode(inputs)
            if hasattr(vecs, "tolist"):
                vecs = [v for v in vecs]
        else:
            import torch
            tokenized = self._hf_tokenizer(inputs, return_tensors="pt", padding=True, truncation=True, max_length=512)
            with torch.no_grad():
                outputs = self._hf_model(**tokenized)
                embeddings = self._masked_mean_pool(
                    outputs.last_hidden_state,
                    tokenized.get("attention_mask"),
                ).cpu().numpy()
            vecs = [v for v in embeddings]

        if single:
            return vecs[0]
        return vecs

    @property
    def dimension(self) -> int:
        return int(self._dimension or 0)


class TFIDFEmbedding(EmbeddingModel):
    """Stateless hashing fallback with a stable, immediately usable dimension.

    The historical class name is kept for API compatibility. A fitted TF-IDF
    vocabulary cannot safely serve as a fallback because queries and indexed
    documents may be encoded in different processes.
    """

    def __init__(self, max_features: int = 1000):
        if max_features <= 0:
            raise ValueError("max_features 必须大于 0")
        self.max_features = max_features
        self._vectorizer = None
        self._dimension = max_features
        self._init_vectorizer()

    def _init_vectorizer(self):
        try:
            from sklearn.feature_extraction.text import HashingVectorizer
            self._vectorizer = HashingVectorizer(
                n_features=self.max_features,
                alternate_sign=False,
                norm="l2",
                analyzer="char_wb",
                ngram_range=(2, 5),
            )
        except ImportError:
            raise ImportError("请安装 scikit-learn: pip install scikit-learn")

    def fit(self, texts: List[str]):
        """Compatibility no-op; hashing embeddings require no training."""
        return self

    def encode(self, texts: Union[str, List[str]]):
        inputs, single = _normalize_embedding_inputs(texts)
        if not inputs:
            return []
        tfidf_matrix = self._vectorizer.transform(inputs)
        embeddings = tfidf_matrix.toarray()
        if single:
            return embeddings[0]
        return [e for e in embeddings]

    @property
    def dimension(self) -> int:
        return self._dimension


class DashScopeEmbedding(EmbeddingModel):
    """阿里云 DashScope（通义千问）Embedding / OpenAI兼容REST 模式

    行为：
    - 如提供 base_url，则优先使用 OpenAI 兼容的 REST 接口（POST {base_url}/embeddings）。
    - 否则使用官方 dashscope SDK 的 TextEmbedding.call。
    """

    def __init__(
            self,
            model_name: str = "text-embedding-async-v2",
            api_key: Optional[str] = None,
            base_url: Optional[str] = None,
            dimension: Optional[int] = None,
    ):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url
        if dimension is None:
            raise ValueError(
                "DashScope 嵌入维度必须通过 EMBED_DIMENSION 或 QDRANT_VECTOR_SIZE 显式配置"
            )
        if isinstance(dimension, bool) or int(dimension) <= 0:
            raise ValueError("embedding dimension 必须大于 0")
        self._dimension = int(dimension)
        # 仅在非REST情况下初始化SDK
        if not self.base_url:
            self._init_client()

    def _init_client(self):
        try:
            import dashscope  # noqa: F401
        except ImportError:
            raise ImportError("请安装 dashscope: pip install dashscope")

    def encode(self, texts: Union[str, List[str]]):
        inputs, single = _normalize_embedding_inputs(texts)
        if not inputs:
            return []

        # REST 模式（OpenAI兼容）
        if self.base_url:
            import requests
            url = self.base_url.rstrip("/") + "/embeddings"
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {"model": self.model_name, "input": inputs}
            resp = requests.post(url, headers=headers, json=payload, timeout=30)
            if resp.status_code >= 400:
                raise RuntimeError(f"Embedding REST 调用失败: {resp.status_code} {resp.text}")
            data = resp.json()
            # 期望结构：{"data": [{"embedding": [...]}]}
            items = data.get("data") or []
            if not items:
                raise RuntimeError(f"Embedding REST 返回为空或格式不匹配: {data}")
            if len(items) != len(inputs):
                raise RuntimeError(
                    f"Embedding REST 返回数量错误: 期望 {len(inputs)}, 实际 {len(items)}"
                )
            if all(isinstance(item, dict) and isinstance(item.get("index"), int) for item in items):
                items = sorted(items, key=lambda item: item["index"])
            vecs = []
            for idx, item in enumerate(items):
                if isinstance(item, dict):
                    vector = item.get("embedding") or item.get("vector")
                else:
                    vector = getattr(item, "embedding", None) or getattr(item, "vector", None)
                if vector is None:
                    raise RuntimeError(f"Embedding REST 第{idx}个向量为空: {data}")
                vecs.append(self._validated_vector(vector, idx))
            if single:
                return vecs[0]
            return vecs

        # SDK 模式
        from dashscope import TextEmbedding
        call_kwargs = {"model": self.model_name, "input": inputs}
        if self.api_key:
            call_kwargs["api_key"] = self.api_key
        rsp = TextEmbedding.call(**call_kwargs)
        embeddings_obj = None
        status_code = None
        code = None
        message = None
        if isinstance(rsp, dict):
            status_code = rsp.get("status_code")
            code = rsp.get("code")
            message = rsp.get("message")
            embeddings_obj = (rsp.get("output") or {}).get("embeddings")
        else:
            status_code = getattr(rsp, "status_code", None)
            code = getattr(rsp, "code", None)
            message = getattr(rsp, "message", None)
            embeddings_obj = getattr(getattr(rsp, "output", None), "embeddings", None)
        try:
            status_int = int(status_code) if status_code is not None else 200
        except Exception:
            status_int = 200
        if status_int >= 400:
            raise RuntimeError(
                f"DashScope 调用失败: status_code={status_code}, code={code}, message={message}"
            )
        if not embeddings_obj:
            raise RuntimeError(
                f"DashScope 返回为空或格式不匹配: status_code={status_code}, code={code}, message={message}"
            )
        if len(embeddings_obj) != len(inputs):
            raise RuntimeError(
                f"DashScope 返回数量错误: 期望 {len(inputs)}, 实际 {len(embeddings_obj)}"
            )
        vecs = []
        for idx, item in enumerate(embeddings_obj):
            if isinstance(item, dict):
                vector = item.get("embedding") or item.get("vector")
            else:
                vector = getattr(item, "embedding", None) or getattr(item, "vector", None)
            if vector is None:
                raise RuntimeError(
                    f"DashScope 第{idx}个向量为空: status_code={status_code}, code={code}, message={message}"
                )
            vecs.append(self._validated_vector(vector, idx))
        if single:
            return vecs[0]
        return vecs

    @property
    def dimension(self) -> int:
        return int(self._dimension or 0)

    def _validated_vector(self, vector, index: int) -> np.ndarray:
        try:
            converted = np.asarray(vector, dtype=float)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"Embedding 第{index}个向量包含非数值") from exc
        if converted.ndim != 1 or len(converted) != self._dimension:
            actual = len(converted) if converted.ndim == 1 else tuple(converted.shape)
            raise RuntimeError(
                f"Embedding 第{index}个向量维度错误: 期望 {self._dimension}, 实际 {actual}"
            )
        if not np.isfinite(converted).all():
            raise RuntimeError(f"Embedding 第{index}个向量包含非有限数值")
        return converted


# ==============
# 工厂与回退
# ==============

def create_embedding_model(model_type: str = "local", **kwargs) -> EmbeddingModel:
    """创建嵌入模型实例

    model_type: "dashscope" | "local" | "tfidf"
    kwargs: model_name, api_key
    """
    if model_type in ("local", "sentence_transformer", "huggingface"):
        local_kwargs = {key: kwargs[key] for key in ("model_name",) if key in kwargs}
        return LocalTransformerEmbedding(**local_kwargs)
    elif model_type == "dashscope":
        dashscope_kwargs = {
            key: kwargs[key]
            for key in ("model_name", "api_key", "base_url", "dimension")
            if key in kwargs
        }
        return DashScopeEmbedding(**dashscope_kwargs)
    elif model_type == "tfidf":
        tfidf_kwargs = {key: kwargs[key] for key in ("max_features",) if key in kwargs}
        return TFIDFEmbedding(**tfidf_kwargs)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")


def create_embedding_model_with_fallback(preferred_type: str = "dashscope", **kwargs) -> EmbeddingModel:
    """带回退的创建：dashscope -> local -> tfidf"""
    if preferred_type in ("sentence_transformer", "huggingface"):
        preferred_type = "local"
    fallback = ["dashscope", "local", "tfidf"]
    # 将首选放最前
    if preferred_type in fallback:
        fallback.remove(preferred_type)
        fallback.insert(0, preferred_type)
    for t in fallback:
        try:
            provider_kwargs = dict(kwargs)
            requested_model = kwargs.get("model_name")
            if t == "dashscope":
                provider_kwargs["model_name"] = (
                    requested_model if preferred_type == "dashscope" and requested_model
                    else kwargs.get("dashscope_model_name", "text-embedding-async-v2")
                )
            elif t == "local":
                provider_kwargs["model_name"] = (
                    requested_model if preferred_type == "local" and requested_model
                    else kwargs.get("local_model_name", "sentence-transformers/all-MiniLM-L6-v2")
                )
            return create_embedding_model(t, **provider_kwargs)
        except Exception as e:
            logger.error(str(e), exc_info=True)
            continue
    raise RuntimeError("所有嵌入模型都不可用，请安装依赖或检查配置")


# ==================
# Provider（单例）
# ==================

_lock = threading.RLock()
_embedder: Optional[EmbeddingModel] = None


def _build_embedder() -> EmbeddingModel:
    preferred = os.getenv("EMBED_MODEL_TYPE", "dashscope").strip()
    # 根据提供商选择默认模型
    default_model = "text-embedding-async-v2" if preferred == "dashscope" else "sentence-transformers/all-MiniLM-L6-v2"
    model_name = os.getenv("EMBED_MODEL_NAME", default_model).strip()
    kwargs = {}
    if model_name:
        kwargs["model_name"] = model_name
    # 仅使用统一命名
    api_key = os.getenv("EMBED_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    base_url = os.getenv("EMBED_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    configured_dimension = os.getenv("EMBED_DIMENSION") or os.getenv("QDRANT_VECTOR_SIZE")
    if configured_dimension:
        kwargs["dimension"] = int(configured_dimension)
    kwargs["dashscope_model_name"] = os.getenv(
        "EMBED_DASHSCOPE_MODEL_NAME", "text-embedding-async-v2"
    )
    kwargs["local_model_name"] = os.getenv(
        "EMBED_LOCAL_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    kwargs["max_features"] = int(os.getenv("EMBED_HASH_DIMENSION", "1000"))
    return create_embedding_model_with_fallback(preferred_type=preferred, **kwargs)


def get_text_embedder() -> EmbeddingModel:
    """获取全局共享的文本嵌入实例（线程安全单例）"""
    global _embedder
    if _embedder is not None:
        return _embedder
    with _lock:
        if _embedder is None:
            _embedder = _build_embedder()
        return _embedder


def get_dimension(default: int = 384) -> int:
    """获取统一向量维度（失败回退默认值）"""
    try:
        dimension = int(getattr(get_text_embedder(), "dimension", default))
        return dimension if dimension > 0 else int(default)
    except Exception:
        return int(default)


def refresh_embedder() -> EmbeddingModel:
    """强制重建嵌入实例（可用于动态切换环境变量）"""
    global _embedder
    with _lock:
        _embedder = _build_embedder()
        return _embedder
