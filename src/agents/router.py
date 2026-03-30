# coding: utf-8
"""
查询路由模块（QueryRouter）

职责：
  接收用户的中文问题，通过一次轻量 LLM 调用（低温度、小 max_tokens）
  产出结构化路由计划（RoutePlan），决定需要检索哪些 collection。

与当前 ReAct 模式的区别：
  - ReAct 模式：LLM 边推理边决定调用哪些工具，可能反复调用同一 collection
  - 路由模式：路由器提前规划，每个 collection 至多检索一次，后续并行执行

降级策略：
  LLM 调用失败 / JSON 解析失败 → 返回默认路由（合同法条文 + 合同法判例）
"""
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

from langchain_core.messages import HumanMessage

from src.config.config import (
    COLLECTION_CASES_CONTRACT,
    COLLECTION_CASES_COMMERCIAL,
    COLLECTION_CASES_REGULATORY,
    COLLECTION_STATUTES_CONTRACT,
    COLLECTION_STATUTES_CA_GENERAL,
    COLLECTION_STATUTES_FEDERAL,
)
from src.core.llm import build_llm
from src.prompts.law_prompts import ROUTER_PROMPT

logger = logging.getLogger(__name__)

# 路由键 → (ChromaDB collection 名称, 前端展示标签)
_COLLECTION_META: dict[str, tuple[str, str]] = {
    "statutes_contract":   (COLLECTION_STATUTES_CONTRACT,   "合同法条文库"),
    "statutes_ca_general": (COLLECTION_STATUTES_CA_GENERAL, "加州法规条文库"),
    "statutes_federal":    (COLLECTION_STATUTES_FEDERAL,    "联邦法规/宪法条文库"),
    "cases_contract":      (COLLECTION_CASES_CONTRACT,      "合同法判例库"),
    "cases_commercial":    (COLLECTION_CASES_COMMERCIAL,    "商法/破产判例库"),
    "cases_regulatory":    (COLLECTION_CASES_REGULATORY,    "消费者保护/宪法判例库"),
}

# 路由失败时的兜底 collection（覆盖合同法最常见场景）
_DEFAULT_ROUTE_KEYS = ["statutes_contract", "cases_contract"]


@dataclass
class RoutePlan:
    """路由计划：Router 输出的结构化决策。"""
    scope: Literal["legal", "out_of_scope"]
    # collection 实际名称（对应 config 常量），按优先级排序
    collections: list[str] = field(default_factory=list)
    # collection 展示标签，与 collections 一一对应
    labels: list[str] = field(default_factory=list)
    # 英文检索词（由路由器从中文问题翻译而来）
    query: str = ""
    # Router LLM 调用消耗的 token（输入 + 输出），供编排器统计
    router_tokens_in: int = 0
    router_tokens_out: int = 0


class QueryRouter:
    """
    法律查询路由器。

    通过一次轻量 LLM 调用分析用户问题，输出需要检索的 collection 列表和英文查询词。
    使用低温度（0.0）和小 max_tokens（200），确保 JSON 输出稳定。
    """

    def __init__(self) -> None:
        # 使用 build_llm 工厂，低温度 + 小 token 上限，禁用流式（同步调用）
        self._llm = build_llm(temperature=0.0, max_tokens=200, streaming=False)
        logger.info("[路由器] 初始化完成")

    def route(self, question: str) -> RoutePlan:
        """
        对用户中文问题进行路由分析。

        Args:
            question: 用户输入的中文问题

        Returns:
            RoutePlan，包含 scope、collection 列表和英文查询词。
            任何失败情况均降级返回默认路由（合同法条文 + 判例）。
        """
        t0 = time.perf_counter()
        prompt = ROUTER_PROMPT.format(question=question)

        try:
            response = self._llm.invoke([HumanMessage(content=prompt)])
            raw = response.content.strip()

            # 去除可能的 markdown 代码块包裹
            if raw.startswith("```"):
                lines = raw.splitlines()
                raw = "\n".join(l for l in lines if not l.startswith("```")).strip()

            data = json.loads(raw)
        except Exception as exc:
            logger.warning("[路由器] LLM 调用或 JSON 解析失败，使用默认路由: %s", exc)
            return self._default_plan(question)

        # 提取本次 LLM 调用的 token 用量
        tok_in, tok_out = self._extract_tokens(response)

        scope = data.get("scope", "legal")
        if scope == "out_of_scope":
            logger.info(
                "[路由器] 域外问题 | 问题预览=%s | 耗时=%.2fs",
                question[:50], time.perf_counter() - t0,
            )
            return RoutePlan(
                scope="out_of_scope",
                router_tokens_in=tok_in,
                router_tokens_out=tok_out,
            )

        # 解析 collection 列表，过滤无效键，最多 3 个
        raw_keys: list[str] = data.get("collections", _DEFAULT_ROUTE_KEYS)
        valid_keys = [k for k in raw_keys if k in _COLLECTION_META][:3]
        if not valid_keys:
            logger.warning("[路由器] 未识别到有效 collection，使用默认路由")
            plan = self._default_plan(question)
            plan.router_tokens_in = tok_in
            plan.router_tokens_out = tok_out
            return plan

        collections = [_COLLECTION_META[k][0] for k in valid_keys]
        labels = [_COLLECTION_META[k][1] for k in valid_keys]
        query = data.get("query", question).strip() or question

        logger.info(
            "[路由器] 路由完成 | collections=%s | 查询=%s | 输入token=%d | 输出token=%d | 耗时=%.2fs",
            labels, query, tok_in, tok_out, time.perf_counter() - t0,
        )
        return RoutePlan(
            scope="legal",
            collections=collections,
            labels=labels,
            query=query,
            router_tokens_in=tok_in,
            router_tokens_out=tok_out,
        )

    @staticmethod
    def _extract_tokens(response) -> tuple[int, int]:
        """
        从 LLM invoke 响应中提取 token 用量。

        优先读取 usage_metadata（LangChain 0.3+），
        失败后回退到 response_metadata.token_usage（OpenAI 兼容格式）。

        Returns:
            (input_tokens, output_tokens)
        """
        um = getattr(response, "usage_metadata", None)
        if um:
            return um.get("input_tokens", 0), um.get("output_tokens", 0)
        rm = getattr(response, "response_metadata", {}) or {}
        tu = rm.get("token_usage") or rm.get("usage", {})
        if tu:
            return tu.get("prompt_tokens", 0), tu.get("completion_tokens", 0)
        return 0, 0

    def _default_plan(self, question: str) -> RoutePlan:
        """返回兜底路由计划（合同法条文 + 合同法判例）。"""
        collections = [_COLLECTION_META[k][0] for k in _DEFAULT_ROUTE_KEYS]
        labels = [_COLLECTION_META[k][1] for k in _DEFAULT_ROUTE_KEYS]
        return RoutePlan(scope="legal", collections=collections, labels=labels, query=question)


# ─── 模块级单例 ───────────────────────────────────────────────────────────────

_router: Optional[QueryRouter] = None


def get_router() -> QueryRouter:
    """获取 QueryRouter 全局单例（惰性初始化）。"""
    global _router
    if _router is None:
        _router = QueryRouter()
    return _router
