# coding: utf-8
"""
法律数据加载与预处理模块

职责：
  1. 从 TXT 文件加载加州法律条文，按自然段落 / 条款结构切块
  2. 从 JSONL 文件加载判例全文，按固定 token 窗口切块
  3. 每个 chunk 携带完整 source metadata，供检索结果格式化时生成法律出处引用

设计原则：
  - 条文小文件（≤ STATUTE_SMALL_FILE_THRESHOLD）整文件作 1 个 Document，不再切分
  - 条文大文件按段落感知方式切分，保持法条结构完整
  - 判例按固定 token 窗口切分（CASE_CHUNK_SIZE / CASE_CHUNK_OVERLAP）
  - 判例第 0 号 chunk 额外携带案例头摘要（case_name + court + date + 首段文本），
    提升 "某案讲了什么" 类查询的召回率
"""
import html
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

from llama_index.core.schema import Document, TextNode

from src.config.config import (
    CASE_CHUNK_OVERLAP,
    CASE_CHUNK_SIZE,
    EMBEDDING_MODEL_PATH,
    LAW_DATA_DIR,
    STATUTE_CHUNK_OVERLAP,
    STATUTE_CHUNK_SIZE,
    STATUTE_SMALL_FILE_THRESHOLD,
)

logger = logging.getLogger(__name__)

# 一个 token 约等于 4 个英文字符（粗略换算，仅用于初始分割窗口估算）
# 注意：实际 token 数由 _validate_chunks() 用真实 tokenizer 校验，此处仅作上界估算。
# 法律文本中编号、Latin 短语等可能使实际 chars/token 低至 2-3，4 是保守值。
_CHARS_PER_TOKEN = 4

# ─── 实际 Token 计数工具 ───────────────────────────────────────────────────────

_tokenizer = None


def _get_tokenizer():
    """
    惰性加载 BGE-M3 对应的 tokenizer（用于准确计算 chunk token 数）。
    仅在首次调用时初始化，后续复用。离线构建时调用，不影响在线检索路径。
    加载失败时返回 None，降级为字符估算模式。
    """
    global _tokenizer
    if _tokenizer is not None:
        return _tokenizer
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(
            EMBEDDING_MODEL_PATH, local_files_only=True
        )
        logger.info("[DataLoader] tokenizer 加载成功: %s", EMBEDDING_MODEL_PATH)
    except Exception as exc:
        logger.warning("[DataLoader] tokenizer 加载失败，降级为字符估算: %s", exc)
        _tokenizer = None
    return _tokenizer


def _validate_chunks(chunks: list[str], max_tokens: int) -> list[str]:
    """
    对分块结果进行 token 数校验，裁剪超出 max_tokens 的 chunk。

    若 tokenizer 不可用则原样返回（降级为字符估算分割的结果）。
    裁剪时优先在句子边界截断，确保法条/判决不在句子中间断开。
    """
    tokenizer = _get_tokenizer()
    if tokenizer is None:
        return chunks

    validated: list[str] = []
    for chunk in chunks:
        token_ids = tokenizer.encode(chunk, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            validated.append(chunk)
            continue

        # 超出限制：截断 token 序列后解码，再尝试在句子边界收尾
        trimmed = tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True)
        for sep in (". ", ".\n", "; ", ";\n", "。", "；"):
            last = trimmed.rfind(sep)
            if last > len(trimmed) * 0.7:
                trimmed = trimmed[:last + len(sep)].rstrip()
                break
        validated.append(trimmed)
        logger.debug(
            "[DataLoader] chunk 裁剪: %d tokens → %d tokens (max=%d)",
            len(token_ids), len(tokenizer.encode(trimmed, add_special_tokens=False)),
            max_tokens,
        )

    return validated


# ─── 文本清洗工具 ─────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """
    通用文本清洗：
      - 去除控制字符（保留换行和空格）
      - 解码 HTML 实体（&amp; &apos; &lt; &gt; 等）
      - 去除 CourtListener 页码标记（*NNN 格式，纯噪声）
      - 合并连续空行为单个空行
      - 去除首尾空白
    """
    # 去控制字符（\x00-\x08, \x0b-\x0c, \x0e-\x1f, \x7f-\x9f），保留 \n \r \t
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)
    # 解码 HTML 实体（判例来自 CourtListener 原始 HTML 转换，含 &amp; 等未解码实体）
    text = html.unescape(text)
    # 去除页码标记 *NNN（CourtListener 的 pagination artifact，语义无意义）
    text = re.sub(r"\*\d+", "", text)
    # 连续 3 个以上换行合并为 2 个
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_section_range(file_name: str) -> str:
    """
    从条文文件名中提取章节编号范围。
    例：'CHAPTER 5. Consideration 1605-1615  .txt' → '1605-1615'
    """
    match = re.search(r"(\d[\d.]*\s*-\s*[\d.]+)", file_name)
    return match.group(1).strip() if match else ""


def _extract_division(file_path: str) -> str:
    """
    从文件路径中提取 DIVISION 名称。
    例：'.../DIVISION 3. OBLIGATIONS [1427 - 3273.91]/...' → 'DIVISION 3. OBLIGATIONS'
    """
    match = re.search(r"(DIVISION\s+\d+[\w.]*\.\s*[^/\\\[]+)", file_path)
    return match.group(1).strip() if match else ""


def _strip_statute_header(text: str) -> str:
    """
    剥离条文文件开头的结构性头部（法典名、Division、Part、Chapter 等），
    只保留第一个法条编号及之后的实质内容。

    头部信息已存储在 metadata 中，嵌入到 chunk 文本中会浪费向量语义容量
    并降低不同法条间的区分度（因共享相同头部）。

    支持三种 section 起始模式：
      - 加州法条："56.\\n" / "1550.\\n"
      - 关键词式："Section 1550."
      - USC 格式："§101."
    """
    # 查找第一个 section 编号的位置
    m = re.search(
        r'\n(\d+[\d.]*[a-z]?\.\s*\n'        # "56.\n" / "1550.\n"
        r'|(?:Section|SEC\.?)\s+\d'          # "Section NNN"
        r'|\s*\xa7\d+[a-z]?\.\s)',           # " §101." (USC, leading spaces)
        text,
        flags=re.IGNORECASE,
    )
    if m and m.start() > 50:
        # 从 section 编号处开始（保留该行的 \n 前缀的下一行）
        return text[m.start():].lstrip("\n")
    return text


# ─── USC 破产法专用清洗 ────────────────────────────────────────────────────────

def _clean_usc_bankruptcy_text(text: str) -> str:
    """
    清除 USC 破产法文件中每个 section 前重复出现的样板 header 和分隔线。

    每个 section 之前有如下固定样板（约 8 行）：
      U.S.C. Title 11 - BANKRUPTCY
       11 U.S.C.
      United States Code, 2023 Edition
      ...
      From the U.S. Government Publishing Office, www.gpo.gov

    这些样板在单个文件内重复出现（Chapter_1.txt 实测出现 15 次），
    每个 chunk 尾部携带下一 section 的完整样板，浪费约 50-100 tokens。
    """
    # 删除 "----..." 分隔线
    text = re.sub(r"\n-{4,}\n", "\n", text)
    # 删除重复 header 块（从 "U.S.C. Title 11" 到 "From the U.S. Government Publishing Office"）
    text = re.sub(
        r"\n[ \t]*U\.S\.C\. Title 11.*?"
        r"From the U\.S\. Government Publishing Office[^\n]*\n",
        "\n",
        text,
        flags=re.DOTALL,
    )
    # 合并多余空行
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


# ─── 加州宪法文件名解析 ────────────────────────────────────────────────────────

def _extract_ca_const_article(file_name: str) -> str:
    """
    从加州宪法 .text 文件名中提取 Article 标识。

    文件名格式（无分隔符的全大写拼接）：
      ARTICLEIDECLARATIONOFRIGHTSSECTION1-SEC.32.text → Art. I
      ARTICLEIIVOTING...SECTION1-SEC.20.text          → Art. II
      ARTICLEIVLEGISLATIVESEC.1-SEC.28.text            → Art. IV
      ARTICLEXIIIC[VOTER...]SECTION1-SEC.3.text        → Art. XIIIC

    使用从长到短的罗马数字优先匹配，避免 "II" 被误识别为 "I"。
    加州宪法共 35 条（I–XXXV），仅使用 I/V/X/L 四个字符。
    """
    upper = file_name.upper()
    if not upper.startswith("ARTICLE"):
        return ""
    remaining = upper[7:]  # "ARTICLE" 之后的部分
    # 从长到短枚举，确保 IV 先于 I，VII 先于 VI 先于 V，依此类推
    numerals = [
        "XXXV", "XXXIV", "XXXIII", "XXXII", "XXXI", "XXX",
        "XXIX", "XXVIII", "XXVII", "XXVI", "XXV", "XXIV", "XXIII", "XXII", "XXI", "XX",
        "XIX", "XVIII", "XVII", "XVI", "XV", "XIV", "XIII", "XII", "XI", "X",
        "IX", "VIII", "VII", "VI", "V", "IV", "III", "II", "I",
    ]
    for numeral in numerals:
        if remaining.startswith(numeral):
            rest = remaining[len(numeral):]
            # 单字母子条款后缀（如 XIIIC、XA、XB）：后跟非字母或 "[" 时保留
            suffix = ""
            if rest and rest[0].isalpha() and (len(rest) < 2 or not rest[1].isalpha()):
                suffix = rest[0]
            return f"Art. {numeral}{suffix}"
    return ""


# ─── 条文加载器 ───────────────────────────────────────────────────────────────

class StatuteLoader:
    """
    加州法律条文加载器。

    从指定目录递归读取 .txt / .md 文件，每个文件生成一个或多个 TextNode。
    小文件整体作 1 个节点，大文件按段落感知方式切分。

    每个节点的 metadata 包含：
      - source_type: "statute"
      - source_code: 法典名称（如 "Civil Code - CIV"）
      - section_range: 章节编号（如 "1549-1615"）
      - division: 所属 Division
      - file_name: 原始文件名
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir or LAW_DATA_DIR)

    def load_statute_dir(
        self,
        relative_dir: str,
        source_code: str,
    ) -> list[TextNode]:
        """
        加载某个法典目录下的所有条文文件。

        Args:
            relative_dir: 相对于 data_dir 的目录路径（如 "law code/Civil Code - CIV"）
            source_code:  法典标识名（如 "Civil Code - CIV"）

        Returns:
            TextNode 列表，每个节点已携带 metadata
        """
        full_dir = self.data_dir / relative_dir
        if not full_dir.exists():
            logger.warning("[StatuteLoader] 目录不存在: %s", full_dir)
            return []

        nodes: list[TextNode] = []
        file_count = 0

        is_ca_const = source_code == "California Constitution"
        is_usc_bankruptcy = source_code == "USC Title 11 - Bankruptcy"

        for root, _dirs, files in os.walk(str(full_dir)):
            for fname in sorted(files):
                if not (fname.endswith(".txt") or fname.endswith(".md") or fname.endswith(".text")):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        raw = f.read()
                except Exception as exc:
                    logger.error("[StatuteLoader] 读取失败: %s | %s", fpath, exc)
                    continue

                text = _clean_text(raw)
                if not text or len(text) < 20:
                    continue

                # USC 破产法：清除每个 section 前重复出现的样板 header 和分隔线
                if is_usc_bankruptcy:
                    text = _clean_usc_bankruptcy_text(text)

                # 加州宪法：_strip_statute_header 无法识别其格式，由专用切块器内部处理
                # 其他法典：剥离结构性头部，只保留实质法条内容
                if not is_ca_const:
                    text = _strip_statute_header(text)

                file_count += 1
                # 构建 metadata（所有 chunk 共享相同的文件级元数据）
                # 加州宪法文件名无数字范围，使用专用解析器提取 Article 标识
                if is_ca_const:
                    section_range = _extract_ca_const_article(fname)
                else:
                    section_range = _extract_section_range(fname)

                meta = {
                    "source_type": "statute",
                    "source_code": source_code,
                    "section_range": section_range,
                    "division": _extract_division(fpath),
                    "file_name": fname,
                }

                # 小文件整体作 1 个 chunk
                if len(text) <= STATUTE_SMALL_FILE_THRESHOLD:
                    nodes.append(TextNode(
                        text=text,
                        metadata=meta,
                        excluded_embed_metadata_keys=list(meta.keys()),
                    ))
                else:
                    # 大文件按适合格式的策略切分
                    if is_ca_const:
                        # 加州宪法：各法条无换行分隔，使用专用切块器
                        chunks = self._split_ca_const_text(text)
                    else:
                        chunks = self._split_statute_text(text)
                    for i, chunk in enumerate(chunks):
                        chunk_meta = {**meta, "chunk_index": i}
                        nodes.append(TextNode(
                            text=chunk,
                            metadata=chunk_meta,
                            excluded_embed_metadata_keys=list(chunk_meta.keys()),
                        ))

        logger.info(
            "[StatuteLoader] %s | files=%d | nodes=%d",
            source_code, file_count, len(nodes),
        )
        return nodes

    def _split_ca_const_text(self, text: str) -> list[str]:
        """
        加州宪法 .text 文件专用切块器。

        文件格式特点：各 Section 之间无换行分隔，直接拼接：
          "...1974.)SECTION 1.  All people...(Sec. 1 added...)SEC. 1.1.  The state..."

        处理策略：
          1. 将 Unicode 不间断空格 (U+00A0) 规范化为普通空格
          2. 定位第一个真实 Section（形如 "SECTION N." 或 "SEC. N."，数字后跟点号），
             剥离文件头（"* California Constitution - CONS..." 等前缀）
          3. 在 ) 后、Section 起始前注入 \\n\\n，使通用段落分割器可感知边界
          4. 按 \\n\\n 切分为独立 Section 块
          5. 超长 Section 按段落感知方式二次切分
        """
        # Step 1: 规范化不间断空格
        text = text.replace("\xa0", " ")

        # Step 2: 剥离文件头，从第一个真实 Section 起始处开始
        # 真实 Section 格式为 "SECTION N." 或 "SEC. N."（数字后紧跟点号）
        # 区别于头部括号内的 "[SECTION 1 - SEC. 32]"（数字后跟空格和破折号）
        first_real = re.search(
            r"(?:SECTION|SEC\.)\s+\d[\d.]*\.",
            text,
            flags=re.IGNORECASE,
        )
        if first_real and first_real.start() > 0:
            text = text[first_real.start():]

        # Step 3: 在 ) 后、Section 起始前注入换行，建立段落边界
        text = re.sub(
            r"\)\s*(?=(?:SECTION|SEC\.)\s+\d[\d.]*\.)",
            ")\n\n",
            text,
            flags=re.IGNORECASE,
        )

        # Step 4: 按 \n\n 切分为独立 Section 块
        sections = [s.strip() for s in text.split("\n\n") if s.strip()]

        max_chars = STATUTE_CHUNK_SIZE * _CHARS_PER_TOKEN
        overlap_chars = STATUTE_CHUNK_OVERLAP * _CHARS_PER_TOKEN

        # Step 5: 超长 Section 二次切分
        chunks: list[str] = []
        for section in sections:
            if len(section) <= max_chars:
                chunks.append(section)
            else:
                sub = self._split_by_paragraphs(section, max_chars, overlap_chars)
                chunks.extend(sub)

        return _validate_chunks(chunks, STATUTE_CHUNK_SIZE)

    def _split_statute_text(self, text: str) -> list[str]:
        """
        按 Section 边界优先切分大型条文文本。

        策略（优先级从高到低）：
          1. 按 Section 边界切分（正则识别 "Section XXXX." / "XXXX." 模式）
          2. Section 内部如仍超长，按段落感知方式二次切分
          3. 单段落超长时强制截断

        这样确保每个 chunk 尽量对齐到完整的法条单元，
        避免 Section A 的后半段和 Section B 的前半段混入同一 chunk。
        """
        max_chars = STATUTE_CHUNK_SIZE * _CHARS_PER_TOKEN
        overlap_chars = STATUTE_CHUNK_OVERLAP * _CHARS_PER_TOKEN

        # 尝试按 Section 边界拆分
        # 匹配三类法条编号模式：
        #   1. 加州法条：独立行上的编号 "56.\n" / "56.10.\n" / "1550.\n"
        #   2. 关键词前缀："Section 1550." / "SEC. 1550."
        #   3. USC 格式："\xa7101." (Unicode § + 编号)
        sections = re.split(
            r'\n(?='
            r'(?:Section|SEC\.?|SECTION)\s+\d'  # "Section NNN" / "SEC. NNN"
            r'|\d+[\d.]*[a-z]?\.\s*\n'          # "56.\n" / "1550.\n" / "56.10.\n"
            r'|\s*\xa7\d+[a-z]?\.\s'            # " §101. " (USC format, leading spaces)
            r')',
            text,
            flags=re.IGNORECASE,
        )

        # 如果 Section 拆分没有实质效果（只有 1 段），回退到段落拆分
        if len(sections) <= 1:
            return self._split_by_paragraphs(text, max_chars, overlap_chars)

        # 将相邻的小 section 合并到一个 chunk 中（避免过于碎片化）
        chunks: list[str] = []
        current = ""

        for section in sections:
            section = section.strip()
            if not section:
                continue

            if len(current) + len(section) + 2 <= max_chars:
                current = f"{current}\n\n{section}" if current else section
            else:
                if current:
                    chunks.append(current)
                # 单个 section 超长：按段落二次切分
                if len(section) > max_chars:
                    sub_chunks = self._split_by_paragraphs(
                        section, max_chars, overlap_chars,
                    )
                    chunks.extend(sub_chunks)
                    current = ""
                else:
                    current = section

        if current:
            chunks.append(current)

        return _validate_chunks(chunks, STATUTE_CHUNK_SIZE)

    def _split_by_paragraphs(
        self,
        text: str,
        max_chars: int,
        overlap_chars: int,
    ) -> list[str]:
        """
        按段落感知方式切分文本（Section 切分的回退策略）。

        先按双换行拆为段落，再按 max_chars 窗口合并段落，
        确保每个 chunk 不跨段落截断（除非单段落超长则强制截断）。
        """
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        chunks: list[str] = []
        current = ""

        for para in paragraphs:
            if len(current) + len(para) + 2 <= max_chars:
                current = f"{current}\n\n{para}" if current else para
            else:
                if current:
                    chunks.append(current)
                if len(para) > max_chars:
                    for start in range(0, len(para), max_chars - overlap_chars):
                        chunks.append(para[start:start + max_chars])
                    current = ""
                else:
                    if chunks and overlap_chars > 0:
                        tail = chunks[-1][-overlap_chars:]
                        current = f"{tail}\n\n{para}"
                    else:
                        current = para

        if current:
            chunks.append(current)

        return chunks


# ─── 判例加载器 ───────────────────────────────────────────────────────────────

class CaseLoader:
    """
    判例数据加载器。

    从 JSONL 文件逐行读取判例记录，将 full_text 按固定 token 窗口切块。
    每个 chunk 携带案例级 metadata（case_name / court_id / date_filed / cite_count / case_url）。
    第 0 号 chunk 额外在文本开头注入"案例头"摘要，提升案例概述类查询的召回率。

    JSONL 字段规范：
      - id: 唯一标识
      - case_name: 案例名称
      - court_id: 法院标识（如 "cal" / "ca9" / "calctapp"）
      - date_filed: 判决日期（YYYY-MM-DD）
      - cite_count: 被引用次数
      - absolute_url: CourtListener 原文链接
      - full_text: 判决书全文
      - topic: 主题标识（CIV_STATE / CIV / COM / BANKRUPT / BPC / CONST）
    """

    # 法院 ID 到可读名称的映射（常见加州 + 联邦法院）
    COURT_NAMES: dict[str, str] = {
        "cal": "California Supreme Court",
        "calctapp": "California Court of Appeal",
        "calctapp5d": "CA Court of Appeal, 5th Dist.",
        "ca9": "U.S. Court of Appeals, 9th Circuit",
        "cand": "U.S. District Court, N.D. Cal.",
        "cacd": "U.S. District Court, C.D. Cal.",
        "caed": "U.S. District Court, E.D. Cal.",
        "casd": "U.S. District Court, S.D. Cal.",
        "bap9": "Bankruptcy Appellate Panel, 9th Circuit",
        "cacb": "U.S. Bankruptcy Court, C.D. Cal.",
        "canb": "U.S. Bankruptcy Court, N.D. Cal.",
        "casb": "U.S. Bankruptcy Court, S.D. Cal.",
        "caeb": "U.S. Bankruptcy Court, E.D. Cal.",
        "scotus": "U.S. Supreme Court",
        "tex": "Supreme Court of Texas",
        "nysd": "U.S. District Court, S.D.N.Y.",
    }

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = Path(data_dir or LAW_DATA_DIR)

    def load_case_file(self, relative_path: str) -> list[TextNode]:
        """
        加载单个 JSONL 判例文件，返回切块后的 TextNode 列表。

        Args:
            relative_path: 相对于 data_dir 的 JSONL 文件路径

        Returns:
            TextNode 列表，每个节点已携带判例 metadata
        """
        full_path = self.data_dir / relative_path
        if not full_path.exists():
            logger.warning("[CaseLoader] 文件不存在: %s", full_path)
            return []

        nodes: list[TextNode] = []
        case_count = 0

        with open(str(full_path), "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning(
                        "[CaseLoader] JSON 解析失败: %s L%d | %s",
                        relative_path, line_no, exc,
                    )
                    continue

                full_text = _clean_text(record.get("full_text", ""))
                if not full_text or len(full_text) < 100:
                    continue

                case_count += 1
                case_id = record.get("id", f"case-{line_no}")
                case_name = record.get("case_name", "Unknown")
                court_id = record.get("court_id", "")
                date_filed = record.get("date_filed", "")
                cite_count = record.get("cite_count", 0)
                case_url = record.get("absolute_url", "")
                topic = record.get("topic", "")

                # 案例级 metadata（所有 chunk 共享）
                meta = {
                    "source_type": "case",
                    "topic": topic,
                    "case_name": case_name,
                    "court_id": court_id,
                    "court_name": self.COURT_NAMES.get(court_id, court_id),
                    "date_filed": date_filed,
                    "cite_count": cite_count,
                    "case_url": case_url,
                    "case_id": case_id,
                }

                # 案例头摘要（完整版）：注入到第 0 号 chunk
                court_name = self.COURT_NAMES.get(court_id, court_id)
                full_header = (
                    f"Case: {case_name}\n"
                    f"Court: {court_name}\n"
                    f"Date: {date_filed}\n"
                    f"Citations: {cite_count}\n\n"
                )
                # 案例标识锚点（精简版）：注入到所有后续 chunk，
                # 作为语义锚点提升中后段 chunk 的检索召回率
                anchor = f"[{case_name} ({court_name}, {date_filed})] "

                # 按固定 token 窗口切块
                chunks = self._split_case_text(full_text)
                for i, chunk_text in enumerate(chunks):
                    if i == 0:
                        text = f"{full_header}{chunk_text}"
                    else:
                        text = f"{anchor}{chunk_text}"
                    chunk_meta = {**meta, "chunk_index": i}
                    nodes.append(TextNode(
                        text=text,
                        metadata=chunk_meta,
                        excluded_embed_metadata_keys=list(chunk_meta.keys()),
                    ))

        logger.info(
            "[CaseLoader] %s | cases=%d | nodes=%d",
            relative_path, case_count, len(nodes),
        )
        return nodes

    def _split_case_text(self, text: str) -> list[str]:
        """
        按段落边界优先切分判例全文，段落间距为 token 窗口。

        判决书使用 \\n\\n 分隔真实段落，\\n 仅为行内换行（类似印刷排版）。
        改用 \\n\\n 分割避免将连续行（同一段落的不同印刷行）识别为独立段落，
        减少无意义的碎片合并，保持段落语义完整性。

        对超长单段落（罕见）：先尝试按 \\n 行内二次分割，再回退到字符截断。
        """
        max_chars = CASE_CHUNK_SIZE * _CHARS_PER_TOKEN
        overlap_chars = CASE_CHUNK_OVERLAP * _CHARS_PER_TOKEN

        if len(text) <= max_chars:
            return [text]

        # 按真实段落（双换行）拆分
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: list[str] = []
        current = ""

        for para in paragraphs:
            candidate = f"{current}\n\n{para}" if current else para
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current.strip())
                # 单段落超长：先按行内换行二次分割，再回退到字符截断
                if len(para) > max_chars:
                    lines = para.split("\n")
                    sub_current = ""
                    for line in lines:
                        sub_cand = f"{sub_current}\n{line}" if sub_current else line
                        if len(sub_cand) <= max_chars:
                            sub_current = sub_cand
                        else:
                            if sub_current:
                                chunks.append(sub_current.strip())
                            if len(line) > max_chars:
                                pos = 0
                                while pos < len(line):
                                    chunks.append(line[pos:pos + max_chars].strip())
                                    pos += max_chars - overlap_chars
                                sub_current = ""
                            else:
                                sub_current = line
                    if sub_current.strip():
                        chunks.append(sub_current.strip())
                    current = ""
                else:
                    # overlap：取上一个 chunk 尾部作为上下文衔接
                    if chunks and overlap_chars > 0:
                        current = f"{chunks[-1][-overlap_chars:]}\n\n{para}"
                    else:
                        current = para

        if current.strip():
            chunks.append(current.strip())

        return _validate_chunks(chunks, CASE_CHUNK_SIZE)


# ─── 批量加载入口 ─────────────────────────────────────────────────────────────

# 条文目录 → (相对路径, source_code) 的映射
# 按 collection 分组：contract / ca_general / federal
STATUTE_SOURCES_CONTRACT: list[tuple[str, str]] = [
    ("law code/Civil Code - CIV", "Civil Code - CIV"),
    ("law code/Commercial Code - COM", "Commercial Code - COM"),
]

STATUTE_SOURCES_CA_GENERAL: list[tuple[str, str]] = [
    ("law code/Business and Professions Code - BPC", "Business and Professions Code - BPC"),
    ("law code/Code of Civil Procedure - CCP", "Code of Civil Procedure - CCP"),
    ("law code/Corporations Code - CORP", "Corporations Code - CORP"),
    ("law code/Family Code - FAM", "Family Code - FAM"),
    ("law code/Labor Code - LAB", "Labor Code - LAB"),
    ("law code/California Constitution", "California Constitution"),
]

STATUTE_SOURCES_FEDERAL: list[tuple[str, str]] = [
    ("law code/USC_Title_11_Bankruptcy", "USC Title 11 - Bankruptcy"),
    # US Constitution 作为单独 MD 文件处理
]

# 判例 JSONL 文件 → collection 的映射
CASE_SOURCES_CONTRACT: list[str] = [
    "case/civil_code/civ_state_opinions.jsonl",
    "case/civil_code/civ_opinions.jsonl",
]

CASE_SOURCES_COMMERCIAL: list[str] = [
    "case/ca_com_const/ca_com_opinions.jsonl",
    "case/bankruptcy_bpc/bankrupt_opinions.jsonl",
]

CASE_SOURCES_REGULATORY: list[str] = [
    "case/bankruptcy_bpc/bpc_opinions.jsonl",
    "case/ca_com_const/ca_const_opinions.jsonl",
]


def load_all_statutes_contract() -> list[TextNode]:
    """加载合同法条文集合所需的全部条文节点。"""
    loader = StatuteLoader()
    nodes: list[TextNode] = []
    for rel_dir, code in STATUTE_SOURCES_CONTRACT:
        nodes.extend(loader.load_statute_dir(rel_dir, code))
    return nodes


def load_all_statutes_ca_general() -> list[TextNode]:
    """加载加州通用法规集合所需的全部条文节点。"""
    loader = StatuteLoader()
    nodes: list[TextNode] = []
    for rel_dir, code in STATUTE_SOURCES_CA_GENERAL:
        nodes.extend(loader.load_statute_dir(rel_dir, code))
    return nodes


def load_all_statutes_federal() -> list[TextNode]:
    """加载联邦法规集合所需的全部节点（含 US Constitution MD）。"""
    loader = StatuteLoader()
    nodes: list[TextNode] = []
    for rel_dir, code in STATUTE_SOURCES_FEDERAL:
        nodes.extend(loader.load_statute_dir(rel_dir, code))

    # 单独加载 US Constitution MD 文件
    us_const_path = Path(LAW_DATA_DIR) / "law code" / "US_constitution.md"
    if us_const_path.exists():
        nodes.extend(_load_us_constitution(us_const_path))
    else:
        logger.warning("[StatuteLoader] US Constitution MD 未找到: %s", us_const_path)

    return nodes


def _load_us_constitution(md_path: Path) -> list[TextNode]:
    """
    按 Article / Amendment 自然分节加载美国宪法 MD 文件。
    以 Markdown 一级标题（# ARTICLE / # AMENDMENT）为分割边界。
    """
    with open(str(md_path), "r", encoding="utf-8") as f:
        content = _clean_text(f.read())

    # 按一级标题分割
    sections = re.split(r"\n(?=# )", content)
    nodes: list[TextNode] = []

    for section in sections:
        section = section.strip()
        if not section or len(section) < 20:
            continue

        # 提取标题作为 section_range
        first_line = section.split("\n")[0].strip("# ").strip()

        meta = {
            "source_type": "statute",
            "source_code": "U.S. Constitution",
            "section_range": first_line,
            "division": "",
            "file_name": "US_constitution.md",
        }
        nodes.append(TextNode(
            text=section,
            metadata=meta,
            excluded_embed_metadata_keys=list(meta.keys()),
        ))

    logger.info("[StatuteLoader] US Constitution | sections=%d", len(nodes))
    return nodes


def load_all_cases_contract() -> list[TextNode]:
    """加载合同法判例集合所需的全部判例节点。"""
    loader = CaseLoader()
    nodes: list[TextNode] = []
    for rel_path in CASE_SOURCES_CONTRACT:
        nodes.extend(loader.load_case_file(rel_path))
    return nodes


def load_all_cases_commercial() -> list[TextNode]:
    """加载商法/破产判例集合所需的全部判例节点。"""
    loader = CaseLoader()
    nodes: list[TextNode] = []
    for rel_path in CASE_SOURCES_COMMERCIAL:
        nodes.extend(loader.load_case_file(rel_path))
    return nodes


def load_all_cases_regulatory() -> list[TextNode]:
    """加载监管/宪法判例集合所需的全部判例节点。"""
    loader = CaseLoader()
    nodes: list[TextNode] = []
    for rel_path in CASE_SOURCES_REGULATORY:
        nodes.extend(loader.load_case_file(rel_path))
    return nodes
