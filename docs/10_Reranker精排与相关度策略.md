# Reranker 精排与相关度策略

> 模块位置：`src/rag/reranker.py`、`src/rag/index_manager.py`、`src/rag/result_formatter.py`、`src/config/config.py`

## 概述

本项目采用经典的**两阶段检索架构**：Bi-Encoder 快速召回 + Cross-Encoder 精确精排。Reranker 是第二阶段的核心组件，负责对向量检索的初检结果进行二次排序，显著提升法律检索的精度。

### 两阶段架构对比

| 阶段 | 模型 | 原理 | 速度 | 精度 |
|------|------|------|------|------|
| 第一阶段：召回 | BGE-M3（Bi-Encoder） | query 和 doc 分别编码为向量，余弦相似度排序 | 快（毫秒级） | 中 |
| 第二阶段：精排 | BGE-Reranker-v2-m3（Cross-Encoder） | (query, doc) 拼接后联合编码，输出相关性分数 | 慢（百毫秒级） | 高 |

### 为什么需要两阶段？

- **Bi-Encoder 的局限**：query 和 doc 的向量是独立编码的，无法建模两者之间的细粒度交互。对于法律术语（如 "consideration" 在合同法 vs 日常用语中的含义差异），Bi-Encoder 容易产生语义混淆
- **Cross-Encoder 的优势**：将 query 和 doc 拼接后通过 Transformer 全注意力机制联合编码，能捕捉到词级别的交互关系，对法律术语的歧义消解效果显著
- **速度与精度的平衡**：先用 Bi-Encoder 从 167k chunks 中召回 top_k=20，再用 Cross-Encoder 对 20 条候选精排取 top_n=6

### 在管线中的位置

```
ChromaDB 向量召回（BGE-M3, top_k=20）
  → 相似度阈值过滤
  → LawReranker.rerank()             ← 本模块
  → cite_count 权威度加权（判例）
  → result_formatter 格式化
  → LLM 合成回答
```

---

## 模型选型：BGE-Reranker-v2-m3

### 选型理由

| 考量维度 | 说明 |
|---------|------|
| 多语言支持 | 与 BGE-M3 同系列，对中英双语法律文本的跨语言相关性评估效果好 |
| 模型大小 | ~568M 参数，单 GPU 可运行，推理速度可控 |
| 离线部署 | 支持 `local_files_only=True`，无需联网 |
| 生态兼容 | 基于 `sentence-transformers.CrossEncoder`，API 简洁 |

### 模型配置

```python
# src/config/config.py:168-182
RERANKER_MODEL_PATH = "D:/Embeddings_Model/bge-reranker-v2-m3"
RERANKER_ENABLED = True
RERANKER_DEVICE = "cuda:0"
RERANKER_MIN_SCORE = 0.05              # 全局默认
RERANKER_MIN_SCORE_CASE = 0.05         # 判例专用
RERANKER_MIN_SCORE_STATUTE = -2.0      # 条文专用（宽松）
```

| 配置项 | 默认值 | 说明 |
|-------|-------|------|
| `RERANKER_MODEL_PATH` | `D:/Embeddings_Model/bge-reranker-v2-m3` | 本地模型目录 |
| `RERANKER_ENABLED` | `true` | 总开关，`false` 时跳过所有精排 |
| `RERANKER_DEVICE` | `cuda:0` | 推理设备，可设为 `cuda:1` 与 BGE-M3 分离 |
| `RERANKER_MIN_SCORE` | `0.05` | 全局默认精排最低分阈值（logit 值） |
| `RERANKER_MIN_SCORE_CASE` | `0.05` | 判例 collection 精排最低分阈值 |
| `RERANKER_MIN_SCORE_STATUTE` | `-2.0` | 条文 collection 精排最低分阈值（见下方说明） |

### 按 collection 类型区分 min_score

条文 chunk 通常较短且措辞精确，Cross-Encoder 对短文本的打分普遍低于长篇判例叙述。实测数据显示，同一查询下条文库 45 条候选中仅 3 条通过 `0.05` 阈值（93% 被过滤），而判例库同等候选中有 15 条通过。

因此将条文的 `RERANKER_MIN_SCORE_STATUTE` 设为 `-2.0`（几乎不过滤），条文的质量控制主要依赖前置的向量相似度阈值（`0.48`）和 `top_n=6` 截断。判例仍使用 `0.05` 的标准阈值。

### 设备分离策略

BGE-M3 和 Reranker 可以部署在不同 GPU 上以避免显存竞争：

```
cuda:0 → BGE-M3（Bi-Encoder，~2GB VRAM）
cuda:1 → BGE-Reranker-v2-m3（Cross-Encoder，~2GB VRAM）
```

当前配置两者共用 `cuda:0`，在单卡 16GB VRAM 的环境下不会产生 OOM。如需双卡分离，修改 `.env` 中的 `RERANKER_DEVICE=cuda:1` 即可。

---

## 精排流程

### LawReranker 核心逻辑

```python
# src/rag/reranker.py:83-137
def rerank(self, query: str, results: list[dict], top_n: int = 6,
           min_score: Optional[float] = None) -> list[dict]:
    # min_score 为 None 时回退到全局默认 RERANKER_MIN_SCORE
    threshold = min_score if min_score is not None else RERANKER_MIN_SCORE

    # 1. 构建 (query, document) 对
    pairs = [(query, item["text"]) for item in results]

    # 2. Cross-Encoder 推理
    scores = self._model.predict(pairs)

    # 3. 将 reranker 分数写入结果
    for i, item in enumerate(results):
        item["rerank_score"] = float(scores[i])

    # 4. 按分数降序排列
    reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)

    # 5. 过滤低于最低分阈值的结果
    filtered = [r for r in reranked if r["rerank_score"] >= threshold]

    # 6. 全部低于阈值时保留最高分 1 条
    if not filtered:
        filtered = reranked[:1]

    return filtered[:top_n]
```

调用方按 collection 类型传入不同的 `min_score`：

```python
# index_manager.py search() 内部
rerank_min = RERANKER_MIN_SCORE_CASE if is_case else RERANKER_MIN_SCORE_STATUTE
output = reranker.rerank(query, output, top_n=RETRIEVAL_RERANK_TOP_N, min_score=rerank_min)

# law_tools.py 多查询路径
rerank_min = RERANKER_MIN_SCORE_CASE if is_case else RERANKER_MIN_SCORE_STATUTE
results = reranker.rerank(original_query, merged, top_n=RETRIEVAL_RERANK_TOP_N, min_score=rerank_min)
```

### Reranker 分数含义

BGE-Reranker-v2-m3 输出的是 **logit 值**（sigmoid 激活前的原始分数），而非概率值：

| logit 值 | sigmoid 概率 | 语义解释 |
|----------|-------------|---------|
| > 2.0 | > 88% | 高度相关 |
| 0.5 ~ 2.0 | 62% ~ 88% | 较为相关 |
| 0.05 ~ 0.5 | 51% ~ 62% | 一般相关 |
| < 0.05 | < 51% | 不相关 |

`RERANKER_MIN_SCORE = 0.05` 对应约 51% 相关概率，即要求候选结果至少"可能相关"才进入 LLM context。

---

## 相似度阈值体系

项目在 Reranker 精排之前还有一层**向量相似度阈值过滤**，用于在 Bi-Encoder 阶段就剔除明显不相关的结果。

### 三级阈值优先级

```
per-collection 阈值（最高优先级）
  → 类型级阈值（case / statute）
    → 通用兜底阈值
```

### 各 Collection 独立阈值

```python
# src/config/config.py:157-163
RETRIEVAL_THRESHOLD_CASES_CONTRACT   = 0.43
RETRIEVAL_THRESHOLD_CASES_COMMERCIAL = 0.43
RETRIEVAL_THRESHOLD_CASES_REGULATORY = 0.43
RETRIEVAL_THRESHOLD_STATUTES_CONTRACT   = 0.48
RETRIEVAL_THRESHOLD_STATUTES_CA_GENERAL = 0.48
RETRIEVAL_THRESHOLD_STATUTES_FEDERAL    = 0.43
```

| Collection | 阈值 | 校准依据 |
|-----------|------|---------|
| 判例类（3 个） | 0.43 | 判例文本语义分散（不同法律观点），需要较低阈值以保证召回率 |
| 条文类（2 个） | 0.48 | 条文语义集中（同一法典同一主题），较高阈值减少噪声 |
| `statutes_federal` | 0.43 | 例外：联邦法规 chunk 数少（2514），语义覆盖稀疏，使用与判例相同的 0.43 |

### 阈值降级重试

当阈值过滤后结果为空但存在候选时，`index_manager.search()` 会降低阈值 0.08 重试一次（`src/rag/index_manager.py:407-418`）：

```python
if not output and raw_results and threshold > 0.15:
    fallback_threshold = threshold - 0.08
    output = [r for r in raw_results if r["score"] >= fallback_threshold]
```

目的：避免"真正有价值但略低于阈值"的结果被全部丢弃，导致 LLM 退化为使用通用知识回答。

---

## cite_count 权威度加权

在 Reranker 精排之后，判例类 collection 额外施加引用数量加权。

### 公式

$$\text{final\_score} = 0.85 \times \text{rerank\_score} + 0.15 \times \frac{\ln(\text{cite\_count} + 1)}{\ln(\text{max\_cite} + 1)}$$

### 设计意图

- **0.85 语义权重**：语义相关度仍然主导排名，避免高引用但不相关的判例"插队"
- **0.15 权威权重**：在语义相关度接近的候选中，给予高引用判例（如基石性判例 Guz v. Bechtel、Armendariz v. Foundation Health）轻微排名优势
- **对数压缩**：`log1p` 函数压缩了引用数量的极端值差异，避免超高引用判例（cite_count > 1000）过度主导。例如 cite_count=1634 vs cite_count=50 的对数比值仅为 7.4/3.9 ≈ 1.9 倍

### 权威度分级

权威度标签在 LLM 回答中展示，帮助用户评估引用的可靠性：

| cite_count 区间 | 权威度标签 | 说明 |
|----------------|----------|------|
| > 500 | 基石性判例 | 被广泛引用，具有里程碑意义 |
| 100-500 | 重要判例 | 在特定领域具有重要影响 |
| 50-100 | 有影响力 | 被一定数量的后续判例引用 |
| < 50 | 一般性 | 引用较少，参考价值有限 |

### 适用范围

cite_count 加权在两处实现（逻辑一致），覆盖不同检索路径：

| 代码位置 | 适用路径 |
|---------|---------|
| `src/rag/index_manager.py:428-438` | 单查询路径（NONE / REWRITE / HYDE） |
| `src/tools/law_tools.py:70-86` | 多查询路径（MULTI_QUERY / SUB_QUERY），RRF + Reranker 后 |

---

## 相关度标签系统

为避免 LLM 将浮点相似度分数误读为百分比置信度（如将 0.574 误解为"57.4% 相关"），模块将数值转换为语义标签。

### 标签分级规则

```python
# src/rag/result_formatter.py:33-47
def _relevance_label(score: float, source_type: str) -> str:
    threshold = _THRESHOLD_STATUTE if source_type == "statute" else _THRESHOLD_CASE
    if score >= threshold + 0.15:
        return "[高度相关]"
    elif score >= threshold + 0.05:
        return "[较为相关]"
    else:
        return "[一般相关]"
```

| 源类型 | 基准阈值 | 高度相关 | 较为相关 | 一般相关 |
|-------|---------|---------|---------|---------|
| 条文 | 0.48 | >= 0.63 | >= 0.53 | < 0.53 |
| 判例 | 0.38 | >= 0.53 | >= 0.43 | < 0.43 |

### 标签在 Prompt 中的使用

System Prompt 中明确指导 LLM 如何利用相关度标签（`src/prompts/law_prompts.py:157-161`）：

- **[高度相关]**：优先作为直接引用来源
- **[较为相关]**：作为补充论据引用
- **[一般相关]**：仅在无更高相关度结果时引用，并标注"（相关度一般，仅供参考）"

---

## 降级策略

Reranker 模块设计了多层降级兜底，确保模型不可用时服务不中断：

### 初始化降级

| 失败场景 | 降级行为 | 影响 |
|---------|---------|------|
| `RERANKER_ENABLED=false` | 跳过模型加载 | 直接使用 ChromaDB 原始排序 |
| 模型路径不存在 | `_available = False` | 同上 |
| 模型加载异常（CUDA OOM 等） | 捕获异常，`_available = False` | 同上 |

### 运行时降级

| 失败场景 | 降级行为 | 代码位置 |
|---------|---------|---------|
| `predict()` 异常 | 返回原始 `results[:top_n]` | `reranker.py:109-111` |
| 所有结果低于 `RERANKER_MIN_SCORE` | 保留最高分 1 条 | `reranker.py:123-128` |
| Reranker 不可用时的 `search()` | `RETRIEVAL_TOP_K=8` 直接返回 | `index_manager.py:362-366` |

### 有无 Reranker 时的检索参数差异

| 参数 | Reranker 可用 | Reranker 不可用 |
|------|-------------|----------------|
| 初检数量 | `RETRIEVAL_INITIAL_TOP_K = 20` | `RETRIEVAL_TOP_K = 8` |
| 最终返回 | `RETRIEVAL_RERANK_TOP_N = 6` | `RETRIEVAL_TOP_K = 8` |

---

## 查询指令前缀

BGE-M3 支持在查询端添加任务描述前缀（instruction prefix），提升特定任务的检索精度。本项目按 collection 类型使用不同前缀：

```python
# src/config/config.py:123-126
EMBEDDING_QUERY_INSTRUCTION_STATUTE = "Represent this sentence for searching relevant legal provisions: "
EMBEDDING_QUERY_INSTRUCTION_CASE = "Represent this sentence for searching relevant court opinions: "
EMBEDDING_TEXT_INSTRUCTION = ""  # 文档端不加前缀
```

在 `index_manager.search()` 中动态拼接（`src/rag/index_manager.py:379-381`）：

```python
instruction = EMBEDDING_QUERY_INSTRUCTION_CASE if is_case else EMBEDDING_QUERY_INSTRUCTION_STATUTE
query_text = instruction + query
embedding = self._st_model.encode(query_text, normalize_embeddings=True)
```

### 为什么不在 HuggingFaceEmbedding 初始化时设置 query_instruction？

如果在初始化时设置，llama-index 的 `Settings.embed_model` 会对所有查询使用同一指令前缀。但判例和条文需要不同的前缀，因此在 `search()` 中直接调用底层 `_st_model.encode()`，绕过 llama-index 封装层，按 collection 类型动态拼接。

---

## 端到端检索参数汇总

| 参数 | 值 | 作用域 | 说明 |
|------|---|-------|------|
| `RETRIEVAL_INITIAL_TOP_K` | 20 | ChromaDB 召回 | Reranker 可用时的初检数量 |
| `RETRIEVAL_TOP_K` | 8 | ChromaDB 召回 | Reranker 不可用时的回退数量 |
| `RETRIEVAL_RERANK_TOP_N` | 6 | Reranker 精排 | 精排后保留的结果数量 |
| `RERANKER_MIN_SCORE` | 0.05 | Reranker 过滤 | 全局默认 logit 最低分阈值（~51% 相关概率） |
| `RERANKER_MIN_SCORE_CASE` | 0.05 | Reranker 过滤 | 判例 collection 专用阈值 |
| `RERANKER_MIN_SCORE_STATUTE` | -2.0 | Reranker 过滤 | 条文 collection 专用阈值（宽松，质量由向量阈值保障） |
| `RETRIEVAL_THRESHOLD_CASE` | 0.43 | 向量阈值过滤 | 判例类型默认阈值 |
| `RETRIEVAL_THRESHOLD_STATUTE` | 0.48 | 向量阈值过滤 | 条文类型默认阈值 |
| `RETRIEVAL_SIMILARITY_THRESHOLD` | 0.45 | 向量阈值过滤 | 通用兜底阈值 |

---

## 单例模式（线程安全）

`LawReranker`、`QueryTransformer`、`LawIndexManager` 三个重量级组件均通过模块级函数 `get_*()` 惰性初始化为全局单例。首次调用时加载模型到 GPU，后续所有检索请求共享同一个实例。

由于 Workflow 模式下 `asyncio.gather` + `asyncio.to_thread` 会并行调用多个 collection 的检索函数，惰性初始化可能被多个线程同时触发。因此使用 **double-checked locking** 保证线程安全，避免模型被重复加载（浪费 ~5s 启动时间和 GPU 显存）：

```python
# src/rag/reranker.py:141-153
import threading

_reranker: Optional[LawReranker] = None
_reranker_lock = threading.Lock()

def get_reranker() -> LawReranker:
    global _reranker
    if _reranker is None:                # 快速路径：已初始化时无锁开销
        with _reranker_lock:
            if _reranker is None:        # 获得锁后再次检查
                _reranker = LawReranker()
    return _reranker
```

同样的模式应用于 `get_query_transformer()`（`query_transformer.py`）和 `get_index_manager()`（`index_manager.py`）。
