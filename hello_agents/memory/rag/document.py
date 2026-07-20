import copy
import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import List, Any, Dict, Optional


@dataclass
class Document:
    """文档类"""
    content: str
    metadata: Dict[str, Any]
    doc_id: Optional[str] = None

    def __post_init__(self):
        if not isinstance(self.content, str):
            raise TypeError("Document.content 必须是字符串")
        if self.metadata is None:
            self.metadata = {}
        elif not isinstance(self.metadata, dict):
            raise TypeError("Document.metadata 必须是字典")
        if self.doc_id is None:
            # 基于内容生成ID
            self.doc_id = hashlib.sha256(self.content.encode()).hexdigest()
        elif not isinstance(self.doc_id, str) or not self.doc_id:
            raise ValueError("Document.doc_id 必须是非空字符串")


@dataclass
class DocumentChunk:
    """文档块类"""
    content: str
    metadata: Dict[str, Any]
    chunk_id: Optional[str] = None
    doc_id: Optional[str] = None
    chunk_index: int = 0

    def __post_init__(self):
        if not isinstance(self.content, str):
            raise TypeError("DocumentChunk.content 必须是字符串")
        if not isinstance(self.metadata, dict):
            raise TypeError("DocumentChunk.metadata 必须是字典")
        if self.chunk_index < 0:
            raise ValueError("DocumentChunk.chunk_index 不能为负数")
        if self.chunk_id is None:
            # 基于文档ID和块索引生成ID
            chunk_content = f"{self.doc_id}_{self.chunk_index}_{self.content[:50]}"
            self.chunk_id = hashlib.sha256(chunk_content.encode()).hexdigest()


class DocumentProcessor:
    """文档处理器"""

    def __init__(
            self,
            chunk_size: int = 1000,
            chunk_overlap: int = 200,
            separators: Optional[List[str]] = None
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须满足 0 <= overlap < chunk_size")
        if separators is not None and any(not separator for separator in separators):
            raise ValueError("separators 不能包含空字符串")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", "。", ".", " "]

    def process_document(self, document: Document) -> List[DocumentChunk]:
        """
        处理文档，分割成块

        Args:
            document: 输入文档

        Returns:
            文档块列表
        """
        chunks = self._split_text(document.content)

        document_chunks = []
        for i, chunk_content in enumerate(chunks):
            # 创建块的元数据
            chunk_metadata = document.metadata.copy()
            chunk_metadata.update({
                "doc_id": document.doc_id,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "processed_at": datetime.now().isoformat()
            })

            chunk = DocumentChunk(
                content=chunk_content,
                metadata=chunk_metadata,
                doc_id=document.doc_id,
                chunk_index=i
            )
            document_chunks.append(chunk)

        return document_chunks

    def process_documents(self, documents: List[Document]) -> List[DocumentChunk]:
        """
        批量处理文档

        Args:
            documents: 文档列表

        Returns:
            所有文档块列表
        """
        all_chunks = []
        for document in documents:
            chunks = self.process_document(document)
            all_chunks.extend(chunks)

        return all_chunks

    def _split_text(self, text: str) -> List[str]:
        """
        分割文本为块

        Args:
            text: 输入文本

        Returns:
            文本块列表
        """
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            # 确定块的结束位置
            end = start + self.chunk_size

            if end >= len(text):
                # 最后一块
                chunks.append(text[start:])
                break

            # 寻找合适的分割点
            split_point = self._find_split_point(text, start, end)

            if split_point == -1:
                # 没找到合适的分割点，强制分割
                split_point = end

            chunks.append(text[start:split_point])

            # 计算下一块的开始位置（考虑重叠）
            start = max(start + 1, split_point - self.chunk_overlap)

        return chunks

    def _find_split_point(self, text: str, start: int, end: int) -> int:
        """
        在指定范围内寻找最佳分割点

        Args:
            text: 文本
            start: 开始位置
            end: 结束位置

        Returns:
            分割点位置，-1表示未找到
        """
        # 从后往前寻找分隔符
        for separator in self.separators:
            # 在end附近寻找分隔符
            search_start = max(start, end - 100)  # 在最后100个字符中寻找

            for i in range(end - len(separator), search_start - 1, -1):
                if text[i:i + len(separator)] == separator:
                    return i + len(separator)

        return -1

    def merge_chunks(self, chunks: List[DocumentChunk], max_length: int = 2000) -> List[DocumentChunk]:
        """
        合并小的文档块

        Args:
            chunks: 文档块列表
            max_length: 合并后的最大长度

        Returns:
            合并后的文档块列表
        """
        if not chunks:
            return []
        if max_length <= 0:
            raise ValueError("max_length 必须大于 0")

        merged_chunks = []
        current_chunk = copy.deepcopy(chunks[0])

        for next_chunk in chunks[1:]:
            # 检查是否可以合并
            combined_length = len(current_chunk.content) + 1 + len(next_chunk.content)

            if (combined_length <= max_length and
                    current_chunk.doc_id == next_chunk.doc_id):
                # 合并块
                current_chunk.content += "\n" + next_chunk.content
            else:
                # 不能合并，保存当前块
                merged_chunks.append(current_chunk)
                current_chunk = copy.deepcopy(next_chunk)

        # 添加最后一个块
        merged_chunks.append(current_chunk)

        totals_by_doc: Dict[Optional[str], int] = {}
        for chunk in merged_chunks:
            totals_by_doc[chunk.doc_id] = totals_by_doc.get(chunk.doc_id, 0) + 1

        next_index_by_doc: Dict[Optional[str], int] = {}
        for chunk in merged_chunks:
            index = next_index_by_doc.get(chunk.doc_id, 0)
            next_index_by_doc[chunk.doc_id] = index + 1
            chunk.chunk_index = index
            chunk.metadata["chunk_index"] = index
            chunk.metadata["total_chunks"] = totals_by_doc[chunk.doc_id]
            chunk.chunk_id = hashlib.sha256(
                f"{chunk.doc_id}_{index}_{chunk.content[:50]}".encode()
            ).hexdigest()

        return merged_chunks

    def filter_chunks(self, chunks: List[DocumentChunk], min_length: int = 50) -> List[DocumentChunk]:
        """
        过滤太短的文档块

        Args:
            chunks: 文档块列表
            min_length: 最小长度

        Returns:
            过滤后的文档块列表
        """
        if min_length < 0:
            raise ValueError("min_length 不能为负数")
        return [chunk for chunk in chunks if len(chunk.content.strip()) >= min_length]

    def add_chunk_metadata(self, chunks: List[DocumentChunk], metadata: Dict[str, Any]) -> List[DocumentChunk]:
        """
        为文档块添加额外元数据

        Args:
            chunks: 文档块列表
            metadata: 要添加的元数据

        Returns:
            更新后的文档块列表
        """
        for chunk in chunks:
            chunk.metadata.update(metadata)

        return chunks


def load_text_file(file_path: str, encoding: str = "utf-8") -> Document:
    """
    加载文本文件为文档

    Args:
        file_path: 文件路径
        encoding: 文件编码

    Returns:
        文档对象
    """
    with open(file_path, 'r', encoding=encoding) as f:
        content = f.read()

    metadata = {
        "source": file_path,
        "type": "text_file",
        "loaded_at": datetime.now().isoformat()
    }

    return Document(content=content, metadata=metadata)


def create_document(content: str, **metadata) -> Document:
    """
    创建文档的便捷函数

    Args:
        content: 文档内容
        **metadata: 元数据

    Returns:
        文档对象
    """
    return Document(content=content, metadata=metadata)
