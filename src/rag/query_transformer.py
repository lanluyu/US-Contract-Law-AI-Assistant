# coding: utf-8
"""
查询变换模块

在向量检索前对用户查询进行语义增强，提升召回率和精准度。
通过一次 LLM 调用同时完成方法选择和查询生成，延迟固定（约 0.5-1s）。

支持四种变换方法（自动选择）：
  rewrite     — 查询重写：将查询规范化为精确的法律检索关键词
  multi_query — 多重查询：生成 2-3 个覆盖不同角度的查询变体，取并集扩大召回
  hyde        — 假设性文档嵌入（HyDE）：生成一段假设性法律文本（条文摘录或判决摘
                要），其语义向量通常比原始问句向量更接近目标文档的分布
  sub_query   — 子查询拆解：将复合问题拆解为 2-3 个独立子查询，分别检索后 RRF 融合

降级策略：
  LLM 调用失败 / JSON 解析失败 → 返回 NONE 方法（原查询直通，无任何额外开销）
"""
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from langchain_core.messages import HumanMessage

from src.config.config import QUERY_TRANSFORM_ENABLED, QUERY_TRANSFORM_MAX_QUERIES
from src.core.llm import build_llm
from src.prompts.law_prompts import QUERY_TRANSFORM_PROMPT

logger = logging.getLogger(__name__)


class QueryTransformMethod(str, Enum):
    """查询变换方法枚举。"""
    NONE = "none"             # 直通，不变换
    REWRITE = "rewrite"       # 查询重写
    MULTI_QUERY = "multi_query"  # 多重查询
    HYDE = "hyde"             # 假设性文档嵌入
    SUB_QUERY = "sub_query"   # 子查询拆解


@dataclass
class TransformResult:
    """查询变换结果。"""
    method: QueryTransformMethod
    queries: list[str]         # 变换后的查询列表（1-3 条）
    original: str              # 原始查询，用于最终 rerank 评估


class QueryTransformer:
    """
    法律查询变换器（单例模式）。

    对外接口：
      - transform(query): 自动选择方法并返回 TransformResult
      - is_enabled: 是否启用（由配置控制）
    """

    def __init__(self) -> None:
        self._enabled = QUERY_TRANSFORM_ENABLED
        if not self._enabled:
            logger.info("[QueryTransformer] 已禁用（QUERY_TRANSFORM_ENABLED=false）")

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    def transform(self, query: str) -> TransformResult:
        """
        对查询进行自动变换。

        Args:
            query: 原始英文查询字符串

        Returns:
            TransformResult，包含方法类型和变换后的查询列表。
            任何失败情况均降级返回 NONE（原查询直通）。
        """
        if not self._enabled or not query.strip():
            return TransformResult(
                method=QueryTransformMethod.NONE,
                queries=[query],
                original=query,
            )

        t0 = time.perf_counter()
        try:
            result = self._call_llm(query)
        except Exception as exc:
            logger.warning("[QueryTransformer] LLM 调用失败，降级为直通: %s", exc)
            return TransformResult(
                method=QueryTransformMethod.NONE,
                queries=[query],
                original=query,
            )

        logger.info(
            "[QueryTransformer] method=%s | queries=%d | elapsed=%.2fs",
            result.method, len(result.queries), time.perf_counter() - t0,
        )
        return result

    def _call_llm(self, query: str) -> TransformResult:
        """
        调用 LLM 完成方法分类 + 查询生成，解析 JSON 返回值。
        使用 build_llm() 封装层，低温度、小 max_tokens，不使用流式。
        """
        prompt = QUERY_TRANSFORM_PROMPT.format(query=query)
        llm = build_llm(temperature=0.0, max_tokens=400, streaming=False)
        response = llm.invoke([HumanMessage(content=prompt)])
        raw = response.content.strip()

        # 去除可能的 markdown 代码块包裹
        if raw.startswith("```"):
            lines = raw.splitlines()
            raw = "\n".join(
                line for line in lines
                if not line.startswith("```")
            ).strip()

        data = json.loads(raw)
        method_str = data.get("method", "rewrite").lower()
        queries: list[str] = data.get("queries", [])

        # 映射到枚举，未知方法降级为 REWRITE
        try:
            method = QueryTransformMethod(method_str)
        except ValueError:
            logger.warning("[QueryTransformer] 未知方法 %r，降级为 rewrite", method_str)
            method = QueryTransformMethod.REWRITE

        # 过滤空字符串，截断超出上限的条数
        queries = [q.strip() for q in queries if q.strip()]
        queries = queries[:QUERY_TRANSFORM_MAX_QUERIES]

        # 兜底：确保至少有 1 条查询
        if not queries:
            logger.warning("[QueryTransformer] LLM 返回空查询列表，使用原始查询")
            return TransformResult(
                method=QueryTransformMethod.NONE,
                queries=[query],
                original=query,
            )

        return TransformResult(method=method, queries=queries, original=query)


# ─── 模块级单例 ───────────────────────────────────────────────────────────────

_transformer: Optional[QueryTransformer] = None
_transformer_lock = threading.Lock()


def get_query_transformer() -> QueryTransformer:
    """获取 QueryTransformer 全局单例（线程安全，惰性初始化）。"""
    global _transformer
    if _transformer is None:
        with _transformer_lock:
            if _transformer is None:
                _transformer = QueryTransformer()
    return _transformer
