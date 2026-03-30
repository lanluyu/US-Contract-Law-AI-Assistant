# coding: utf-8
"""
检索结果格式化模块

将 LawIndexManager.search() 返回的原始结果列表转换为
LLM 可读的结构化法律引用文本，包含完整出处信息。

格式区分两类来源：
  - 【法律条文】条文原文（含法典名称、章节编号）
  - 【判例引用】判例摘要（含案例名、法院、日期、引用数）

设计原则：
  - 每条引用均携带出处标识，LLM 回答时可直接引用
  - 截断在句子边界处进行（句号 / 分号），避免法条被截断到不完整状态
  - 去重维度细化：按 (case_name, chunk_index) 或 (file_name, section_range)，
    同源最多保留 2 条不同 chunk，保留不同法律观点
"""
import logging
import re

logger = logging.getLogger(__name__)

# 条文引用文本最大长度（字符，从 800 降至 600）
_STATUTE_TEXT_LIMIT = 600
# 判例引用文本最大长度（字符，从 1200 降至 800）
_CASE_TEXT_LIMIT = 800

# 相似度阈值参照（与 config.py 保持一致）
_THRESHOLD_STATUTE = 0.48
_THRESHOLD_CASE = 0.38


def _relevance_label(score: float, source_type: str) -> str:
    """
    将向量相似度分数转换为语义相关度标签，避免 LLM 将浮点数值
    误读为百分比置信度（如将 0.574 误解为"57.4% 相关"）。

    分级依据：以各类型相似度阈值为基准，高于阈值 0.15 为高度相关，
    高于阈值 0.05 为较为相关，其余为一般相关。
    """
    threshold = _THRESHOLD_STATUTE if source_type == "statute" else _THRESHOLD_CASE
    if score >= threshold + 0.15:
        return "[高度相关]"
    elif score >= threshold + 0.05:
        return "[较为相关]"
    else:
        return "[一般相关]"


def format_search_results(
    results: list[dict],
    collection_label: str = "",
) -> str:
    """
    将检索结果格式化为 LLM 可读的法律引用文本。

    Args:
        results: LawIndexManager.search() 返回的结果列表
                 每项: {"text": str, "metadata": dict, "score": float}
        collection_label: 集合显示名称（用于结果标题）

    Returns:
        格式化后的多段文本，若无结果则返回提示信息
    """
    if not results:
        return f"[{collection_label}] 未检索到相关内容。"

    # 去重：同一来源只保留最高分结果
    results = _deduplicate(results)

    parts: list[str] = []
    if collection_label:
        parts.append(f"=== {collection_label} (共 {len(results)} 条) ===\n")

    for i, item in enumerate(results, 1):
        meta = item.get("metadata", {})
        score = item.get("score", 0.0)
        source_type = meta.get("source_type", "")

        if source_type == "statute":
            parts.append(_format_statute(i, item, meta, score))
        elif source_type == "case":
            parts.append(_format_case(i, item, meta, score))
        else:
            # 未知类型，退化为纯文本
            text = _truncate(item.get("text", ""), _CASE_TEXT_LIMIT)
            label = _relevance_label(score, "case")
            parts.append(f"【{i}】{label}\n{text}\n")

    return "\n".join(parts)


def _format_statute(
    index: int,
    item: dict,
    meta: dict,
    score: float,
) -> str:
    """
    格式化单条条文检索结果。

    输出示例：
      【法律条文 1】(相似度: 0.723)
      出处: Cal. Civ. Code §§1549-1615 | Civil Code - CIV | DIVISION 3. OBLIGATIONS
      ---
      条文原文...
    """
    source_code = meta.get("source_code", "")
    section = meta.get("section_range", "")
    division = meta.get("division", "")
    file_name = meta.get("file_name", "")

    # 构建出处行
    citation_parts: list[str] = []
    if source_code and section:
        # 尝试生成标准引用格式
        citation_parts.append(_make_citation(source_code, section))
    elif source_code:
        citation_parts.append(source_code)
    if division:
        citation_parts.append(division)
    citation = " | ".join(citation_parts) if citation_parts else file_name

    text = _truncate(item.get("text", ""), _STATUTE_TEXT_LIMIT)
    label = _relevance_label(score, "statute")

    return (
        f"【法律条文 {index}】{label}\n"
        f"出处: {citation}\n"
        f"---\n"
        f"{text}\n"
    )


def _format_case(
    index: int,
    item: dict,
    meta: dict,
    score: float,
) -> str:
    """
    格式化单条判例检索结果。

    输出示例：
      【判例引用 1】(相似度: 0.681)
      案例: Guz v. Bechtel National, Inc.
      法院: California Supreme Court | 日期: 2000-10-05 | 引用数: 1634
      来源: https://www.courtlistener.com/opinion/...
      ---
      判例摘要文本...
    """
    case_name = meta.get("case_name", "Unknown")
    court_name = meta.get("court_name", meta.get("court_id", ""))
    date_filed = meta.get("date_filed", "")
    cite_count = meta.get("cite_count", 0)
    case_url = meta.get("case_url", "")

    text = _truncate(item.get("text", ""), _CASE_TEXT_LIMIT)
    label = _relevance_label(score, "case")

    lines = [
        f"【判例引用 {index}】{label}",
        f"案例: {case_name}",
        f"法院: {court_name} | 日期: {date_filed} | 引用数: {cite_count}",
    ]
    if case_url:
        lines.append(f"来源: {case_url}")
    lines.append("---")
    lines.append(text)

    return "\n".join(lines) + "\n"


def _make_citation(source_code: str, section: str) -> str:
    """
    根据法典名称和章节号生成标准法律引用格式。

    映射规则：
      Civil Code - CIV       → Cal. Civ. Code §§{section}
      Commercial Code - COM  → Cal. Com. Code §§{section}
      Business and Professions Code - BPC → Cal. Bus. & Prof. Code §§{section}
      Code of Civil Procedure - CCP → Cal. Civ. Proc. Code §§{section}
      Corporations Code - CORP → Cal. Corp. Code §§{section}
      Family Code - FAM       → Cal. Fam. Code §§{section}
      Labor Code - LAB        → Cal. Lab. Code §§{section}
      USC Title 11 - Bankruptcy → 11 U.S.C. §§{section}
      U.S. Constitution       → U.S. Const. {section}
      California Constitution → Cal. Const. {section}
    """
    _CITATION_MAP = {
        "Civil Code - CIV": "Cal. Civ. Code",
        "Commercial Code - COM": "Cal. Com. Code",
        "Business and Professions Code - BPC": "Cal. Bus. & Prof. Code",
        "Code of Civil Procedure - CCP": "Cal. Civ. Proc. Code",
        "Corporations Code - CORP": "Cal. Corp. Code",
        "Family Code - FAM": "Cal. Fam. Code",
        "Labor Code - LAB": "Cal. Lab. Code",
        "USC Title 11 - Bankruptcy": "11 U.S.C.",
        "U.S. Constitution": "U.S. Const.",
        "California Constitution": "Cal. Const.",
    }
    prefix = _CITATION_MAP.get(source_code, source_code)
    if "Const" in prefix:
        return f"{prefix} {section}"
    return f"{prefix} \u00a7\u00a7{section}"


# 同源最多保留的 chunk 数量
_MAX_SAME_SOURCE = 2


def _deduplicate(results: list[dict]) -> list[dict]:
    """
    细粒度去重：同源允许保留最多 _MAX_SAME_SOURCE 条不同 chunk。

    去重 key：
      - 判例：(case_name, chunk_index) — 同案例不同 chunk 可能包含不同法律观点
      - 条文：(file_name, section_range) — 同文件不同 section 可以共存
    同源超过 _MAX_SAME_SOURCE 条时，保留分数最高的。
    """
    source_count: dict[str, int] = {}
    deduped: list[dict] = []

    for item in results:
        meta = item.get("metadata", {})
        source_type = meta.get("source_type", "")

        if source_type == "case":
            source_key = meta.get("case_name", "")
        elif source_type == "statute":
            source_key = meta.get("file_name", "")
        else:
            source_key = item.get("text", "")[:80]

        if not source_key:
            deduped.append(item)
            continue

        count = source_count.get(source_key, 0)
        if count >= _MAX_SAME_SOURCE:
            continue

        source_count[source_key] = count + 1
        deduped.append(item)

    return deduped


def _truncate(text: str, limit: int) -> str:
    """
    在句子边界处截断文本，避免法条或判决在句子中间被截断。

    优先在 limit 范围内寻找最后一个句子结束符（. ; 。；），
    如果找不到（如整段无句号），则在最近的空格处截断。
    """
    if len(text) <= limit:
        return text

    # 在 limit 范围内寻找最后一个句子边界
    search_region = text[:limit]
    # 匹配句号/分号后跟空格或换行的位置（英文法律文本常见模式）
    boundary = None
    for match in re.finditer(r'[.;。；]\s', search_region):
        boundary = match.end()

    if boundary and boundary > limit * 0.5:
        # 找到了合理的句子边界（至少在 50% 位置之后，避免截断太短）
        return text[:boundary].rstrip()

    # 未找到句子边界，在最近的空格处截断
    last_space = search_region.rfind(" ")
    if last_space > limit * 0.5:
        return text[:last_space].rstrip() + "..."

    # 最后兜底：硬截断
    return text[:limit] + "..."
