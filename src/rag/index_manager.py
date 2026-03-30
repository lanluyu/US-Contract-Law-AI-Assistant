# coding: utf-8
"""
法律知识库索引管理器

核心职责：
  1. 管理 ChromaDB 持久化客户端和 6 个 collection
  2. 初始化 BGE-M3 嵌入模型（本地离线加载，GPU 加速）
  3. 提供离线索引构建接口（双 GPU 并行向量化 + ChromaDB 写入）
  4. 提供在线检索接口（VectorStoreIndex → VectorIndexRetriever）

依赖关系：
  - data_loader.py 提供 TextNode 列表
  - config.py 提供路径、阈值等配置
  - result_formatter.py 负责将 NodeWithScore 格式化为法律引用

索引构建流程（离线，scripts/build_index.* 调用）：
  load_all_*() → TextNode[] → embed_and_store() → ChromaDB 持久化

在线检索流程（FastAPI 启动后，law_tools.py 调用）：
  query str → retrieve() → NodeWithScore[] → result_formatter
"""
import logging
import math
import os
import threading
import time
from typing import Optional

import chromadb
import numpy as np
import torch
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from chromadb.config import Settings as ChromaSettings

from src.config.config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_CASES_COMMERCIAL,
    COLLECTION_CASES_CONTRACT,
    COLLECTION_CASES_REGULATORY,
    COLLECTION_STATUTES_CA_GENERAL,
    COLLECTION_STATUTES_CONTRACT,
    COLLECTION_STATUTES_FEDERAL,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICES,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_PATH,
    EMBEDDING_QUERY_INSTRUCTION_STATUTE,
    EMBEDDING_QUERY_INSTRUCTION_CASE,
    EMBEDDING_TEXT_INSTRUCTION,
    RETRIEVAL_INITIAL_TOP_K,
    RETRIEVAL_RERANK_TOP_N,
    RETRIEVAL_SIMILARITY_THRESHOLD,
    RETRIEVAL_THRESHOLD_CASE,
    RETRIEVAL_THRESHOLD_STATUTE,
    RETRIEVAL_TOP_K,
    RETRIEVAL_THRESHOLD_CASES_CONTRACT,
    RETRIEVAL_THRESHOLD_CASES_COMMERCIAL,
    RETRIEVAL_THRESHOLD_CASES_REGULATORY,
    RETRIEVAL_THRESHOLD_STATUTES_CONTRACT,
    RETRIEVAL_THRESHOLD_STATUTES_CA_GENERAL,
    RETRIEVAL_THRESHOLD_STATUTES_FEDERAL,
    RERANKER_MIN_SCORE_CASE,
    RERANKER_MIN_SCORE_STATUTE,
)
from src.rag.reranker import get_reranker

logger = logging.getLogger(__name__)

# 所有 collection 名称列表
ALL_COLLECTIONS = [
    COLLECTION_CASES_CONTRACT,
    COLLECTION_CASES_COMMERCIAL,
    COLLECTION_CASES_REGULATORY,
    COLLECTION_STATUTES_CONTRACT,
    COLLECTION_STATUTES_CA_GENERAL,
    COLLECTION_STATUTES_FEDERAL,
]

# 判例类 collection 集合（用于区分查询指令前缀和阈值）
_CASE_COLLECTIONS = {
    COLLECTION_CASES_CONTRACT,
    COLLECTION_CASES_COMMERCIAL,
    COLLECTION_CASES_REGULATORY,
}

# 条文类 collection 集合
_STATUTE_COLLECTIONS = {
    COLLECTION_STATUTES_CONTRACT,
    COLLECTION_STATUTES_CA_GENERAL,
    COLLECTION_STATUTES_FEDERAL,
}

# 各 collection 独立相似度阈值（优先级高于通用类型阈值）
_COLLECTION_THRESHOLDS: dict[str, float] = {
    COLLECTION_CASES_CONTRACT:        RETRIEVAL_THRESHOLD_CASES_CONTRACT,
    COLLECTION_CASES_COMMERCIAL:      RETRIEVAL_THRESHOLD_CASES_COMMERCIAL,
    COLLECTION_CASES_REGULATORY:      RETRIEVAL_THRESHOLD_CASES_REGULATORY,
    COLLECTION_STATUTES_CONTRACT:     RETRIEVAL_THRESHOLD_STATUTES_CONTRACT,
    COLLECTION_STATUTES_CA_GENERAL:   RETRIEVAL_THRESHOLD_STATUTES_CA_GENERAL,
    COLLECTION_STATUTES_FEDERAL:      RETRIEVAL_THRESHOLD_STATUTES_FEDERAL,
}


class LawIndexManager:
    """
    法律知识库索引管理器（单例模式）。

    对外暴露两类接口：
      - build_collection(): 离线构建某个 collection 的向量索引
      - search(): 在线检索某个 collection，返回带分数的节点列表

    内部维护：
      - ChromaDB PersistentClient（6 个 collection 共享一个客户端）
      - HuggingFaceEmbedding（BGE-M3，llama-index 封装层，在线检索使用）
      - 底层 SentenceTransformer 实例（离线构建时直接调用双卡并行编码）
    """

    def __init__(self) -> None:
        """初始化嵌入模型和 ChromaDB 客户端。"""
        t0 = time.perf_counter()
        logger.info("[LawIndexManager] 初始化中...")

        # 确保 ChromaDB 存储目录存在
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)

        # 禁止 transformers 联网下载模型
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

        # ── 初始化嵌入模型 ──
        # 检测 GPU 是否可用，优先使用 GPU 加速
        # 注意：不再传 torch_dtype=bfloat16，新版 sentence-transformers 已弃用该参数，
        # 会导致 meta tensor 错误。模型默认以 float32 加载，在线检索单条查询无性能瓶颈。
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # query_instruction 不在封装层设置：search() 中按 collection 类型
        # 动态拼接指令（判例/条文使用不同前缀），直接调用 _st_model.encode()。
        # 若此处设置 query_instruction，Settings.embed_model 会对所有查询使用
        # 同一指令，一旦引入 llama-index 高层检索 API 将导致判例查询精度下降。
        self._embed_model = HuggingFaceEmbedding(
            model_name=EMBEDDING_MODEL_PATH,
            device=device,
            embed_batch_size=EMBEDDING_BATCH_SIZE,
            query_instruction="",
            text_instruction=EMBEDDING_TEXT_INSTRUCTION,
            model_kwargs={"local_files_only": True},
            local_files_only=True,
        )
        # 注册为 llama-index 全局嵌入模型
        Settings.embed_model = self._embed_model

        # 获取底层 SentenceTransformer 实例（用于按 collection 类型切换查询指令）
        self._st_model = self._embed_model._model

        # ── 初始化 ChromaDB 客户端 ──
        self._chroma_client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # ── 预缓存 collection 对象（避免每次检索重复获取）──
        self._collections: dict = {}
        for name in ALL_COLLECTIONS:
            try:
                self._collections[name] = self._chroma_client.get_collection(
                    name=name,
                )
            except Exception:
                logger.warning("[LawIndexManager] collection 不存在，跳过缓存: %s", name)

        logger.info(
            "[LawIndexManager] 初始化完成 | device=%s | chroma=%s | cached_collections=%d | elapsed=%.2fs",
            device, CHROMA_PERSIST_DIR, len(self._collections), time.perf_counter() - t0,
        )

    # ─── 离线索引构建 ─────────────────────────────────────────────────────────

    def build_collection(
        self,
        collection_name: str,
        nodes: list[TextNode],
        use_multi_gpu: bool = True,
    ) -> int:
        """
        为指定 collection 构建向量索引并写入 ChromaDB。

        流程：
          1. 获取或创建 ChromaDB collection
          2. 使用 BGE-M3 对所有节点文本进行向量化（双卡并行或单卡）
          3. 将节点 + 向量批量写入 ChromaDB

        Args:
            collection_name: ChromaDB collection 名称
            nodes: 已切块的 TextNode 列表（含 metadata）
            use_multi_gpu: 是否使用双 GPU 并行编码（默认 True）

        Returns:
            写入的节点数量
        """
        if not nodes:
            logger.warning("[build] %s: 无节点可写入", collection_name)
            return 0

        t0 = time.perf_counter()
        logger.info(
            "[build] %s: 开始构建 | nodes=%d",
            collection_name, len(nodes),
        )

        # 提取文本列表
        texts = [node.text for node in nodes]

        # ── Step 1: 向量化（耗时操作，约占全部构建时间的 95%）──
        # 故意在删除旧 collection 之前完成编码：
        #   旧方式：delete → encode(40min) → write  → 服务不可用窗口 = 40 分钟
        #   新方式：encode(40min) → delete → write  → 服务不可用窗口 = 秒级
        if use_multi_gpu and torch.cuda.is_available() and len(EMBEDDING_DEVICES) > 1:
            embeddings = self._encode_multi_gpu(texts)
        else:
            embeddings = self._encode_single(texts)

        # ── Step 2: 编码完成后再删除旧 collection（最小化不可用窗口）──
        self.delete_collection(collection_name)

        # ── Step 3: 重建 collection 并批量写入 ChromaDB ──
        collection = self._chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # ── 批量写入 ChromaDB ──
        # ChromaDB 单次 add 限制约 41666 条，分批写入
        batch_size = 5000
        for start in range(0, len(nodes), batch_size):
            end = min(start + batch_size, len(nodes))
            batch_ids = [
                nodes[i].id_ or f"{collection_name}-{i}" for i in range(start, end)
            ]
            batch_embeddings = embeddings[start:end]
            batch_documents = texts[start:end]
            # ChromaDB metadata 值只支持 str/int/float/bool，需过滤
            batch_metadatas = [
                self._sanitize_metadata(nodes[i].metadata)
                for i in range(start, end)
            ]
            collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_documents,
                metadatas=batch_metadatas,
            )
            logger.info(
                "[build] %s: 写入批次 %d-%d / %d",
                collection_name, start, end, len(nodes),
            )

        elapsed = time.perf_counter() - t0
        logger.info(
            "[build] %s: 构建完成 | nodes=%d | elapsed=%.1fs (%.0f nodes/s)",
            collection_name, len(nodes), elapsed, len(nodes) / elapsed if elapsed > 0 else 0,
        )
        return len(nodes)

    def _encode_multi_gpu(self, texts: list[str]) -> list[list[float]]:
        """
        双 GPU 并行向量化（绕过 llama-index 封装，直接调用 SentenceTransformer）。

        使用 encode(device=list) 在两张 5060 Ti 上并行编码，
        全量文本一次性处理。encode() 内部自动创建和销毁进程池。
        """
        st_model = self._embed_model._model  # 底层 SentenceTransformer 实例
        logger.info(
            "[encode] 双卡并行 | devices=%s | texts=%d | batch_size=%d",
            EMBEDDING_DEVICES, len(texts), EMBEDDING_BATCH_SIZE,
        )

        raw = st_model.encode(
            texts,
            device=EMBEDDING_DEVICES,
            batch_size=EMBEDDING_BATCH_SIZE,
            prompt_name="text",  # 文档端不加指令前缀
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        return raw.tolist()

    def _encode_single(self, texts: list[str]) -> list[list[float]]:
        """单 GPU / CPU 向量化（通过 llama-index 封装层）。"""
        logger.info("[encode] 单设备编码 | texts=%d", len(texts))
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start:start + EMBEDDING_BATCH_SIZE]
            batch_emb = self._embed_model.get_text_embedding_batch(batch)
            embeddings.extend(batch_emb)
        return embeddings

    @staticmethod
    def _sanitize_metadata(meta: dict) -> dict:
        """
        清理 metadata，确保所有值为 ChromaDB 支持的类型（str/int/float/bool）。
        不支持的类型转为字符串。
        """
        clean: dict = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)):
                clean[k] = v
            elif v is None:
                clean[k] = ""
            else:
                clean[k] = str(v)
        return clean

    # ─── 在线检索 ─────────────────────────────────────────────────────────────

    def search(
        self,
        collection_name: str,
        query: str,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        skip_rerank: bool = False,
    ) -> list[dict]:
        """
        两阶段检索：ChromaDB 向量召回 → Cross-Encoder 精排。

        流程：
          1. 根据 collection 类型选择查询指令前缀和相似度阈值
          2. 用 BGE-M3 对 query 进行向量化
          3. 在 ChromaDB 中召回初检候选集（RETRIEVAL_INITIAL_TOP_K）
          4. 过滤低于阈值的结果
          5. 若 reranker 可用，对候选集精排并截取 top_n
          6. 返回结果列表

        Args:
            collection_name: 要检索的 collection 名称
            query: 英文查询文本
            top_k: 初检数量覆盖（默认按 reranker 可用性自动选择）
            similarity_threshold: 相似度阈值覆盖（默认按 collection 类型选择）
            skip_rerank: 跳过本次 reranker 精排（多查询调用时由调用方统一精排）

        Returns:
            排序后的结果列表: [{"text": str, "metadata": dict, "score": float}, ...]
        """
        t0 = time.perf_counter()

        # 按 collection 类型选择阈值（per-collection 优先，回退到类型级别阈值）
        is_case = collection_name in _CASE_COLLECTIONS
        if similarity_threshold is not None:
            threshold = similarity_threshold
        else:
            threshold = _COLLECTION_THRESHOLDS.get(
                collection_name,
                RETRIEVAL_THRESHOLD_CASE if is_case else RETRIEVAL_THRESHOLD_STATUTE,
            )

        # 按 reranker 可用性决定初检数量
        reranker = get_reranker()
        if top_k is not None:
            fetch_k = top_k
        elif reranker.is_available:
            fetch_k = RETRIEVAL_INITIAL_TOP_K
        else:
            fetch_k = RETRIEVAL_TOP_K

        # 从缓存获取 collection，未命中则尝试实时获取
        collection = self._collections.get(collection_name)
        if collection is None:
            try:
                collection = self._chroma_client.get_collection(name=collection_name)
                self._collections[collection_name] = collection
            except Exception:
                logger.error("[search] collection 不存在: %s", collection_name)
                return []

        # 按 collection 类型选择查询指令前缀并编码
        instruction = EMBEDDING_QUERY_INSTRUCTION_CASE if is_case else EMBEDDING_QUERY_INSTRUCTION_STATUTE
        query_text = instruction + query
        embedding = self._st_model.encode(
            query_text, normalize_embeddings=True,
        )
        query_embedding = embedding.tolist()

        # ChromaDB 召回
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            include=["documents", "metadatas", "distances"],
        )

        # 解析结果，过滤低于阈值
        raw_results: list[dict] = []
        if results and results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                distance = results["distances"][0][i]
                score = 1.0 - distance
                raw_results.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": round(score, 4),
                })

        output = [r for r in raw_results if r["score"] >= threshold]

        # 阈值降级重试：若过滤后为空且存在候选结果，降低阈值 0.08 重试一次。
        # 目的：避免"真正有价值但略低于阈值"的结果被全部丢弃，
        #       导致 LLM 退化为使用通用知识回答。
        if not output and raw_results and threshold > 0.15:
            fallback_threshold = threshold - 0.08
            output = [r for r in raw_results if r["score"] >= fallback_threshold]
            if output:
                logger.info(
                    "[search] %s | 阈值降级重试: %.2f → %.2f | fallback_results=%d",
                    collection_name, threshold, fallback_threshold, len(output),
                )

        after_threshold_count = len(output)

        # Reranker 精排（可用时，且未被调用方要求跳过）
        # 按 collection 类型选择不同的 min_score：条文 chunk 短且措辞精确，
        # Cross-Encoder 打分普遍低于判例，需要更宽松的阈值
        did_rerank = False
        if not skip_rerank and reranker.is_available and len(output) > 1:
            rerank_min = RERANKER_MIN_SCORE_CASE if is_case else RERANKER_MIN_SCORE_STATUTE
            output = reranker.rerank(
                query, output, top_n=RETRIEVAL_RERANK_TOP_N, min_score=rerank_min,
            )
            did_rerank = True

        # cite_count 权威度加权（仅判例 collection，精排后应用）
        # 公式：final_score = 0.85 * rerank_score + 0.15 * log(cite_count+1) / log(max_cite+1)
        # 目的：在语义相关度接近时，引用数量更多的判例获得轻微优势
        if is_case and did_rerank and output:
            max_cite = max(r["metadata"].get("cite_count", 0) for r in output) or 1
            for r in output:
                cite = r["metadata"].get("cite_count", 0)
                base = r.get("rerank_score", r["score"])
                r["final_score"] = round(
                    0.85 * base + 0.15 * math.log1p(cite) / math.log1p(max_cite), 4
                )
            output = sorted(output, key=lambda x: x["final_score"], reverse=True)

        elapsed = time.perf_counter() - t0
        logger.info(
            "[search] %s | query=%s | fetched=%d | after_threshold=%d | "
            "reranked=%s | cite_weighted=%s | final=%d | elapsed=%.3fs",
            collection_name,
            query[:80] if len(query) > 80 else query,
            fetch_k, after_threshold_count,
            did_rerank, is_case and did_rerank, len(output), elapsed,
        )
        return output

    # ─── 工具方法 ─────────────────────────────────────────────────────────────

    def collection_stats(self) -> dict[str, int]:
        """返回所有 collection 的记录数统计。"""
        stats: dict[str, int] = {}
        for name in ALL_COLLECTIONS:
            col = self._collections.get(name)
            if col is not None:
                stats[name] = col.count()
            else:
                stats[name] = 0
        return stats

    def delete_collection(self, collection_name: str) -> None:
        """删除指定 collection（用于重建索引前清理），同时清除缓存。"""
        try:
            self._chroma_client.delete_collection(name=collection_name)
            self._collections.pop(collection_name, None)
            logger.info("[delete] 已删除 collection: %s", collection_name)
        except Exception as exc:
            logger.warning("[delete] 删除失败: %s | %s", collection_name, exc)


# ─── 模块级单例 ───────────────────────────────────────────────────────────────
# 在 FastAPI 启动时由 chat_service 预加载；此处加锁防御并行检索时的意外重入

_manager: Optional[LawIndexManager] = None
_manager_lock = threading.Lock()


def get_index_manager() -> LawIndexManager:
    """
    获取 LawIndexManager 全局单例（线程安全，惰性初始化）。
    首次调用时加载嵌入模型和 ChromaDB 客户端。
    """
    global _manager
    if _manager is None:
        with _manager_lock:
            if _manager is None:
                _manager = LawIndexManager()
    return _manager
