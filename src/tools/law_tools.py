# coding: utf-8
"""
法律工具接口模块（RAG 检索实现）

基于 6 个 ChromaDB collection 提供 6 个检索工具，由 ReAct Agent 根据用户意图选择调用。
每个工具对应一个独立的法律知识领域和数据来源：

  判例检索类（3 个）：
    1. search_contract_case_law    — 合同法判例（CIV_STATE + CIV）
    2. search_commercial_case_law  — 商法/破产判例（COM + BANKRUPT）
    3. search_regulatory_case_law  — 消费者保护/宪法判例（BPC + CONST）

  条文检索类（3 个）：
    4. search_contract_statutes    — 合同法条文（Civil Code + Commercial Code）
    5. search_ca_statutes          — 加州通用法规条文（BPC / CCP / Corp / Labor / Family / CA Const）
    6. search_federal_statutes     — 联邦法规条文（USC Title 11 + US Constitution）

设计原则：
  - 工具描述（docstring）使用英文，LLM 依赖描述内容来决定调用哪个工具
  - 工具入参为英文查询词，由 Agent 自动将用户中文意图转换为英文检索词
  - 每个工具返回带出处的格式化文本，LLM 直接引用出处生成回答
"""
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from langchain_core.tools import tool

from src.config.config import (
    COLLECTION_CASES_COMMERCIAL,
    COLLECTION_CASES_CONTRACT,
    COLLECTION_CASES_REGULATORY,
    COLLECTION_STATUTES_CA_GENERAL,
    COLLECTION_STATUTES_CONTRACT,
    COLLECTION_STATUTES_FEDERAL,
    RERANKER_MIN_SCORE_CASE,
    RERANKER_MIN_SCORE_STATUTE,
    RETRIEVAL_RERANK_TOP_N,
)
from src.rag.index_manager import get_index_manager, _CASE_COLLECTIONS
from src.rag.query_transformer import QueryTransformMethod, get_query_transformer
from src.rag.reranker import get_reranker
from src.rag.result_formatter import format_search_results

logger = logging.getLogger(__name__)

_RRF_K = 60  # RRF 公式中的平滑常数（经典值，防止高排名主导）


def _rrf_merge(result_lists: list[list[dict]]) -> list[dict]:
    """
    Reciprocal Rank Fusion：合并多个检索结果列表，按倒数排名分数去重排序。

    公式：rrf_score(doc) = sum(1 / (k + rank_i))

    Args:
        result_lists: 多个 search() 返回的结果列表（每个子查询一个）

    Returns:
        去重后按 rrf_score 降序排列的结果列表
    """
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for results in result_lists:
        for rank, r in enumerate(results, start=1):
            key = r["text"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank)
            if key not in items:
                items[key] = r
    return sorted(items.values(), key=lambda x: scores[x["text"]], reverse=True)


def _apply_cite_count_weight(output: list[dict]) -> list[dict]:
    """
    cite_count 权威度加权（multi_query/sub_query 路径下精排后调用）。

    公式：final_score = 0.85 * rerank_score + 0.15 * log(cite_count+1) / log(max_cite+1)
    与 index_manager.search() 内部的单查询路径保持一致。
    """
    if not output:
        return output
    max_cite = max(r["metadata"].get("cite_count", 0) for r in output) or 1
    for r in output:
        cite = r["metadata"].get("cite_count", 0)
        base = r.get("rerank_score", r["score"])
        r["final_score"] = round(
            0.85 * base + 0.15 * math.log1p(cite) / math.log1p(max_cite), 4
        )
    return sorted(output, key=lambda x: x["final_score"], reverse=True)


def _search_and_format(
    collection_name: str,
    collection_label: str,
    query: str,
) -> str:
    """
    通用检索 + 格式化流程，集成查询变换。

    路由逻辑：
      - NONE / REWRITE / HYDE → 使用变换后查询直接调用 search()（含 reranker + cite_count）
      - MULTI_QUERY / SUB_QUERY → 逐条 search(skip_rerank=True) → RRF 合并 → 统一精排 → cite_count 加权

    Args:
        collection_name: ChromaDB collection 名称
        collection_label: 中文显示名称（用于结果标题和日志）
        query: 英文检索词（原始 query，由 Agent 传入）

    Returns:
        格式化后的检索结果文本（含法律出处引用）
    """
    logger.info("[工具] %s | 查询=%s", collection_label, query)
    mgr = get_index_manager()
    transformer = get_query_transformer()
    reranker = get_reranker()
    is_case = collection_name in _CASE_COLLECTIONS

    transform_result = transformer.transform(query)
    method = transform_result.method
    logger.info(
        "[工具] %s | 变换方法=%s | 查询数=%d",
        collection_label, method.value, len(transform_result.queries),
    )

    if method in (
        QueryTransformMethod.NONE,
        QueryTransformMethod.REWRITE,
        QueryTransformMethod.HYDE,
    ):
        # 单查询路径：变换后查询直通，search() 内部完成 reranker + cite_count
        results = mgr.search(collection_name, transform_result.queries[0])
    else:
        # 多查询路径（MULTI_QUERY / SUB_QUERY）：
        #   1. 每条子查询并行独立召回（ThreadPoolExecutor，跳过单条 reranker）
        #   2. RRF 融合去重
        #   3. 对合并池统一精排（以原始 query 作为相关度基准）
        #   4. 判例 collection 追加 cite_count 权威度加权
        with ThreadPoolExecutor(max_workers=len(transform_result.queries)) as executor:
            raw_lists = list(executor.map(
                lambda q: mgr.search(collection_name, q, skip_rerank=True),
                transform_result.queries,
            ))
        merged = _rrf_merge(raw_lists)

        if reranker.is_available and len(merged) > 1:
            rerank_min = RERANKER_MIN_SCORE_CASE if is_case else RERANKER_MIN_SCORE_STATUTE
            results = reranker.rerank(
                transform_result.original, merged,
                top_n=RETRIEVAL_RERANK_TOP_N, min_score=rerank_min,
            )
            if is_case:
                results = _apply_cite_count_weight(results)
        else:
            results = merged[:RETRIEVAL_RERANK_TOP_N]

    return format_search_results(results, collection_label)


# ─── 判例检索工具 ─────────────────────────────────────────────────────────────

@tool
def search_contract_case_law(query: str) -> str:
    """
    Search California Contract Law case opinions database.

    Data sources:
    - CIV_STATE: California state court opinions on contract disputes
      (California Supreme Court + California Court of Appeal)
    - CIV: Opinions citing California Civil Code provisions
      (9th Circuit, N.D. Cal., C.D. Cal., and CA state courts)

    Topics covered: breach of contract, implied covenant of good faith,
    statute of frauds, unconscionability, liquidated damages, specific
    performance, rescission, parol evidence, promissory estoppel,
    unjust enrichment, frustration of purpose, impossibility, real
    property contracts, employment contracts, construction contracts.

    Landmark cases available: Guz v. Bechtel (2000), Armendariz v.
    Foundation Health (2000), Waller v. Truck Insurance (1995).

    Args:
        query: English search query about California contract law disputes

    Returns:
        Formatted case excerpts with full citations (court, date, citation count)
    """
    return _search_and_format(
        COLLECTION_CASES_CONTRACT,
        "合同法判例库 (Contract Case Law)",
        query,
    )


@tool
def search_commercial_case_law(query: str) -> str:
    """
    Search Commercial and Bankruptcy case opinions database.

    Data sources:
    - COM: Opinions on Uniform Commercial Code (UCC) matters
      (multi-jurisdictional: 9th Circuit, CA state, Texas, SDNY, etc.)
    - BANKRUPT: Bankruptcy opinions involving contract issues
      (9th Circuit, BAP9, CA federal bankruptcy courts)

    Topics covered: UCC Article 2 (sales of goods), UCC Article 9
    (secured transactions), financing statements, letters of credit,
    executory contracts in bankruptcy (11 U.S.C. Section 365), debtor
    obligations, security interest priority, warranty claims, commercial
    arbitration.

    Args:
        query: English search query about commercial or bankruptcy law

    Returns:
        Formatted case excerpts with full citations
    """
    return _search_and_format(
        COLLECTION_CASES_COMMERCIAL,
        "商法/破产判例库 (Commercial & Bankruptcy Case Law)",
        query,
    )


@tool
def search_regulatory_case_law(query: str) -> str:
    """
    Search Consumer Protection, Unfair Competition, and Constitutional
    case opinions database.

    Data sources:
    - BPC: Opinions on Business & Professions Code matters
      (especially Section 17200 UCL unfair competition, Section 17500
      false advertising, Section 16600 non-compete agreements)
    - CONST: Opinions involving California Constitution provisions
      (primarily California Supreme Court decisions)

    Topics covered: unfair competition law (UCL), consumer protection
    (CLRA), non-compete clause enforceability under BPC Section 16600,
    false advertising, due process, equal protection, contract clause
    (Cal. Const. art. I), licensing requirements affecting contracts.

    Args:
        query: English search query about consumer protection, unfair
               competition, or constitutional law

    Returns:
        Formatted case excerpts with full citations
    """
    return _search_and_format(
        COLLECTION_CASES_REGULATORY,
        "消费者保护/宪法判例库 (Regulatory & Constitutional Case Law)",
        query,
    )


# ─── 条文检索工具 ─────────────────────────────────────────────────────────────

@tool
def search_contract_statutes(query: str) -> str:
    """
    Search California contract and commercial statute text database.

    Data sources:
    - California Civil Code (CIV): statutory sections on contract law
      Core contract law: Part 2 Contracts (Sections 1549-1701), including
      formation, parties, consent, consideration, object, interpretation,
      modification, rescission, damages (Section 3300), punitive damages
      (Section 3294), agency (Sections 2295-2400), indemnity (Sections
      2772-2784), liens, suretyship
    - California Commercial Code (COM): statutory sections on commercial law
      UCC Division 2 Sales (Sections 2101-2801), Division 9 Secured
      Transactions (Sections 9101-9907), Negotiable Instruments, Letters
      of Credit, Bulk Sales

    Args:
        query: English search query about contract or commercial statutes

    Returns:
        Exact statutory text with legal citations (e.g. Cal. Civ. Code Section 1550)
    """
    return _search_and_format(
        COLLECTION_STATUTES_CONTRACT,
        "合同法条文库 (Contract & Commercial Statutes)",
        query,
    )


@tool
def search_ca_statutes(query: str) -> str:
    """
    Search California general statute text database (non-contract codes).

    Data sources:
    - Business & Professions Code (BPC): sections on licensing and consumer protection
      Section 16600 (non-compete), Section 17200 (UCL), consumer protection,
      real estate, licensing, dispute resolution
    - Code of Civil Procedure (CCP): sections on civil procedure
      Sections 1281-1294 (California Arbitration Act), statutes of
      limitations (Sections 337-343), enforcement of judgments, unlawful
      detainer, settlement enforcement (Section 664.6)
    - Corporations Code (CORP): sections on business entities
      Shareholder agreements, LLC operating agreements (Sections 17701-17713),
      partnership agreements (Sections 15800-16962)
    - Labor Code (LAB): sections on employment law
      At-will employment (Section 2922), employee/contractor classification,
      IP assignment limits (Sections 2870-2872), wage agreements
    - Family Code (FAM): sections on family and marital law
      Premarital agreements (Sections 1600-1620), spousal fiduciary duties
    - California Constitution: Articles and provisions

    Args:
        query: English search query about California non-contract statutes

    Returns:
        Exact statutory text with legal citations
    """
    return _search_and_format(
        COLLECTION_STATUTES_CA_GENERAL,
        "加州法规条文库 (California General Statutes)",
        query,
    )


@tool
def search_federal_statutes(query: str) -> str:
    """
    Search Federal statute text database.

    Data sources:
    - USC Title 11 (Bankruptcy Code): chapters covering the full Bankruptcy Code
      Section 365 (executory contracts), Section 541 (property of estate),
      Chapter 7 liquidation, Chapter 11 reorganization, Chapter 13
      individual debts, automatic stay, discharge, proof of claims
    - U.S. Constitution: All articles and 27 amendments
      Article I Section 10 (Contract Clause), Amendment I (speech/religion),
      Amendment V (due process / takings), Amendment XIV (equal protection
      / due process), Commerce Clause, Supremacy Clause

    Args:
        query: English search query about federal statutes or U.S. Constitution

    Returns:
        Exact statutory/constitutional text with legal citations
    """
    return _search_and_format(
        COLLECTION_STATUTES_FEDERAL,
        "联邦法规/宪法条文库 (Federal Statutes & U.S. Constitution)",
        query,
    )


# ─── Agent 工具注册表 ─────────────────────────────────────────────────────────
# 在 LawAgent 初始化时传入 create_agent()，Agent 根据工具描述自动选择调用

ALL_TOOLS = [
    # 判例检索（3 个）
    search_contract_case_law,       # 合同法判例
    search_commercial_case_law,     # 商法/破产判例
    search_regulatory_case_law,     # 消费者保护/宪法判例
    # 条文检索（3 个）
    search_contract_statutes,       # 合同法条文（Civil Code + Commercial Code）
    search_ca_statutes,             # 加州通用法规条文
    search_federal_statutes,        # 联邦法规 + 美国宪法
]
