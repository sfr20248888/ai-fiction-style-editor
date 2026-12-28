"""质量门禁的纯规则：不依赖模型与数据库，方便单元测试。"""

import re

# 「一字未改」兜底拦截。语义相似度对删虚词几乎没有感知（删掉三个字仍是 0.999），
# 靠它拦不住「把原文原样交回来」；这里额外算字符级相似度。
# 阈值 0.985 只拦真正的原样返回与仅删虚词，不影响正常改写（实测正常改写多在 0.5~0.95）。
UNCHANGED_SIMILARITY = 0.985
UNCHANGED_MIN_LENGTH = 30
_WHITESPACE_RE = re.compile(r"\s+")


def resolve_gate_thresholds(quality_gate, polish_mode, source_length):
    """返回质量门禁的 (语义相似度下限, 字数比上限)。

    扩写模式此前完全跳过门禁，短句被扩成十几倍也没人拦（实测出现过 16.8 倍）。
    这里把扩写纳入，并按「原文越短、允许倍数越大」设上限：短句基数小，倍数天然偏大；
    长段落若再放 2 倍就是跑题。

    注意：不再用分类器给风格打分做门禁——该信号留一书交叉验证只有约 40% 准确率，
    拿它当拦截条件只会把重试率推到 90% 以上，并逼迫模型少改动、退化成照抄。
    """
    is_short = source_length < 60
    if quality_gate == "high":
        similarity = {"normal": 0.85, "condense": 0.65, "expand": 0.75}.get(polish_mode, 0.85)
        if polish_mode == "condense":
            length = 0.9
        elif polish_mode == "expand":
            length = 4.0 if is_short else 1.8
        else:
            length = 1.7
    else:
        similarity = {"normal": 0.7, "condense": 0.5, "expand": 0.6}.get(polish_mode, 0.7)
        if polish_mode == "condense":
            length = 0.95
        elif polish_mode == "expand":
            length = 5.0 if is_short else 2.0
        else:
            length = 1.8
    return similarity, length


def evaluate_gate_reasons(source_text, quality_metrics, quality_gate, polish_mode):
    """按门禁档位检查质量指标，返回需要自动重试的原因列表（空列表表示通过）。

    low 档关闭自动重试；其余档位检查语义相似度、字数比，以及「几乎照抄原文」兜底。
    """
    reasons = []
    if quality_gate == "low":
        return reasons

    metrics = quality_metrics or {}
    similarity_threshold, length_threshold = resolve_gate_thresholds(
        quality_gate, polish_mode, len(str(source_text or ""))
    )

    if metrics.get("content_similarity", 0.0) < similarity_threshold:
        reasons.append(f"语义相似度低于 {similarity_threshold}，内容偏离原文")
    if metrics.get("length_ratio", 0.0) > length_threshold:
        if polish_mode == "condense":
            reasons.append(f"精简不足，字数超过原文的 {int(length_threshold * 100)}%")
        elif polish_mode == "expand":
            reasons.append(f"扩写失控，字数已超过原文的 {length_threshold} 倍")
        else:
            reasons.append(f"字数超过原文的 {length_threshold} 倍，扩写过度")
    # 兜底：源文本够长却几乎原样交回。语义相似度对这种情况完全不敏感，
    # 必须用字符相似度拦下，否则「什么都没做」会直接当成合格产出返回。
    compact_source_length = len(_WHITESPACE_RE.sub("", str(source_text or "")))
    if (
        compact_source_length >= UNCHANGED_MIN_LENGTH
        and metrics.get("char_similarity", 0.0) >= UNCHANGED_SIMILARITY
    ):
        reasons.append(
            f"几乎照抄原文（字符相似度 {metrics.get('char_similarity')}），"
            "必须逐句重组句子结构与用词，不能只删几个虚词或改标点"
        )
    return reasons
