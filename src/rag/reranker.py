# coding: utf-8
"""
Cross-Encoder 精排模块

使用 BGE-Reranker-v2-m3 对向量检索的初检结果进行二次精排，
显著提升检索精度（尤其是法律术语的细粒度语义区分）。

工作原理：
  - Bi-Encoder（BGE-M3）：将 query 和 document 分别编码为向量，
    通过余弦相似度快速召回候选集（速度快，精度有限）
  - Cross-Encoder（本模块）：将 (query, document) 拼接后联合编码，
    输出精确的相关性分数（速度慢，精度高）

两阶段检索管线：
  ChromaDB top_k=20 → Cross-Encoder 精排 → 取 top_n=6 → 格式化 → LLM

降级策略：
  模型路径不存在或加载失败时，自动降级为无 reranker 模式，
  直接返回 ChromaDB 的原始结果，不影响服务可用性。
"""
import logging
import os
import threading
import time
from typing import Optional

from src.config.config import RERANKER_ENABLED, RERANKER_MODEL_PATH, RERANKER_DEVICE, RERANKER_MIN_SCORE

logger = logging.getLogger(__name__)


class LawReranker:
    """
    法律检索精排器（单例模式）。

    对外接口：
      - rerank(): 对检索结果列表按 (query, text) 精排并截取 top_n
      - is_available: 模型是否成功加载
    """

    def __init__(self) -> None:
        self._model = None
        self._available = False

        if not RERANKER_ENABLED:
            logger.info("[Reranker] 已禁用（RERANKER_ENABLED=false）")
            return

        if not os.path.exists(RERANKER_MODEL_PATH):
            logger.warning(
                "[Reranker] 模型路径不存在，降级为无 reranker 模式: %s",
                RERANKER_MODEL_PATH,
            )
            return

        try:
            t0 = time.perf_counter()
            # 禁止联网下载
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"

            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                RERANKER_MODEL_PATH,
                device=RERANKER_DEVICE,
                local_files_only=True,
            )
            self._available = True
            logger.info(
                "[Reranker] 加载完成 | model=%s | elapsed=%.2fs",
                RERANKER_MODEL_PATH, time.perf_counter() - t0,
            )
        except Exception as exc:
            logger.warning("[Reranker] 加载失败，降级为无 reranker 模式: %s", exc)
            self._model = None
            self._available = False

    @property
    def is_available(self) -> bool:
        return self._available

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_n: int = 6,
        min_score: Optional[float] = None,
    ) -> list[dict]:
        """
        对检索结果精排并截取 top_n。

        Args:
            query: 原始查询文本
            results: ChromaDB 返回的结果列表，每项含 text / metadata / score
            top_n: 精排后保留的结果数量
            min_score: 最低分阈值，低于此分数的结果被过滤；
                       None 时使用全局默认值 RERANKER_MIN_SCORE

        Returns:
            按 reranker 分数降序排列的 top_n 结果列表，
            每项新增 rerank_score 字段
        """
        if not self._available or not results:
            return results[:top_n]

        threshold = min_score if min_score is not None else RERANKER_MIN_SCORE
        t0 = time.perf_counter()

        # 构建 (query, document) 对
        pairs = [(query, item["text"]) for item in results]

        try:
            scores = self._model.predict(pairs)
        except Exception as exc:
            logger.warning("[Reranker] 预测失败，返回原始结果: %s", exc)
            return results[:top_n]

        # 将 reranker 分数写入结果并排序
        for i, item in enumerate(results):
            item["rerank_score"] = float(scores[i])

        reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)

        # 过滤低于最低分阈值的结果（避免不相关内容进入 LLM context）
        filtered = [r for r in reranked if r["rerank_score"] >= threshold]
        if not filtered:
            # 全部低于阈值时保留最高分的 1 条，确保工具不返回空
            filtered = reranked[:1]
            logger.info(
                "[Reranker] 所有结果低于最低分阈值 %.3f，保留最高分 1 条（score=%.3f）",
                threshold, reranked[0]["rerank_score"] if reranked else 0.0,
            )

        elapsed = time.perf_counter() - t0
        logger.info(
            "[Reranker] 精排完成 | pairs=%d | after_filter=%d | top_n=%d | min_score=%.3f | elapsed=%.3fs",
            len(pairs), len(filtered), top_n, threshold, elapsed,
        )

        return filtered[:top_n]


# ─── 模块级单例 ───────────────────────────────────────────────────────────────

_reranker: Optional[LawReranker] = None
_reranker_lock = threading.Lock()


def get_reranker() -> LawReranker:
    """获取 LawReranker 全局单例（线程安全，惰性初始化）。"""
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                _reranker = LawReranker()
    return _reranker
