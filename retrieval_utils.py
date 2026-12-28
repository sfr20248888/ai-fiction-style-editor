"""检索融合与证据展示的纯函数：不依赖数据库、模型，方便单元测试。"""

import re

# 检索融合与参考片段长度：古典语料片段约 400 字，原来只取前 80 字会丢掉大部分证据；
# 这里放宽到 300 字（网文片段 90~135 字会完整保留），避免风格证据被腰斩。
RRF_K = 60
REFERENCE_EXCERPT_MAX_CHARS = 300
MEMORY_EXCERPT_MAX_CHARS = 300
SYSTEM_PANEL_RE = re.compile(r"^【[^】]{1,80}】$")
SYSTEM_PANEL_OPTION_RE = re.compile(
    r"^(?:选项|选择)[一二三四五六七八九十0-9A-Da-d]+[：:、.\s].{0,80}$"
)
SYSTEM_PANEL_FIELD_RE = re.compile(
    r"^(?:任务|奖励|惩罚|提示|系统提示|系统)[：:！!].{0,80}$"
)


def _is_panel_line(line: str) -> bool:
    return bool(
        SYSTEM_PANEL_RE.match(line)
        or SYSTEM_PANEL_OPTION_RE.match(line)
        or SYSTEM_PANEL_FIELD_RE.match(line)
    )


def is_system_panel(text) -> bool:
    """判断整段是否为系统提示/选项面板，这类段落应原样保留不参与润色。"""
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return False
    return all(_is_panel_line(line) for line in lines)


def system_panel_lines(text) -> list:
    """返回段落中属于系统提示/选项面板的行（用于混合段落保护与门禁核对）。"""
    return [
        line.strip()
        for line in str(text or "").splitlines()
        if line.strip() and _is_panel_line(line.strip())
    ]


def has_system_panel_line(text) -> bool:
    return bool(system_panel_lines(text))


def clip_excerpt(text, limit=REFERENCE_EXCERPT_MAX_CHARS):
    """去掉换行并限制展示长度，超出部分用省略号标记。"""
    cleaned = str(text or "").replace("\n", "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + "…"


def fuse_rrf_rows(dense_rows, sparse_rows, rrf_k=RRF_K):
    """按数据库主键融合稠密检索与全文检索，保留两路原始排名。

    - 同一个 styles.id 同时命中两路时合并成一条，RRF 分数相加；
    - 不同 id 即使文本完全相同也各自保留，不再按 excerpt 文本去重；
    - 排名从 1 开始，方便解释「为什么召回」。
    """
    merged = {}

    def ensure_item(row):
        chunk_id = f"style:{row['id']}"
        item = merged.get(chunk_id)
        if item is None:
            item = {
                "chunk_id": chunk_id,
                "id": row["id"],
                "text": str(row.get("excerpt") or ""),
                "rrf_score": 0.0,
                "dense_rank": None,
                "sparse_rank": None,
                "dense_distance": None,
                "sparse_score": None,
                "similarity": None,
            }
            merged[chunk_id] = item
        return item

    for rank, row in enumerate(dense_rows or [], start=1):
        item = ensure_item(row)
        item["rrf_score"] += 1.0 / (rrf_k + rank)
        item["dense_rank"] = rank
        if row.get("distance") is not None:
            item["dense_distance"] = float(row["distance"])

    for rank, row in enumerate(sparse_rows or [], start=1):
        item = ensure_item(row)
        item["rrf_score"] += 1.0 / (rrf_k + rank)
        item["sparse_rank"] = rank
        if row.get("rank") is not None:
            item["sparse_score"] = float(row["rank"])

    return sorted(
        merged.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["dense_rank"] if item["dense_rank"] is not None else 10**9,
            item["sparse_rank"] if item["sparse_rank"] is not None else 10**9,
            str(item["id"]),
        ),
    )
