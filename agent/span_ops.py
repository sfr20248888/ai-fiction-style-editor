"""句级对齐与局部补丁片段选择（纯规则，不调用大模型）。

对应 notes/单段真Agent闭环改造设计.md 第六节：
- 字数过多：找最该压缩/删除的句子；
- 字数过少：找最该扩写且安全的句子；
- 语义偏移 / 近乎照抄 / 实体问题：找最相关的句子做局部修补。

这里只负责「找片段、给建议」，真正改写由控制器或局部编辑模型完成。
"""

import math
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

SENTENCE_RE = re.compile(
    r'[^。！？!?…\n]+[。！？!?…]+[”」』"\']?|[^。！？!?…\n]+'
)
WHITESPACE_RE = re.compile(r"\s+")


def compact_len(text: Any) -> int:
    return len(WHITESPACE_RE.sub("", str(text or "")))


def _normalize(text: Any) -> str:
    return WHITESPACE_RE.sub("", str(text or ""))


def split_sentences(text: Any) -> List[Dict[str, Any]]:
    """按句号/问号/叹号/省略号/换行切句，保留可精确替换的原文片段。"""
    raw = str(text or "")
    result: List[Dict[str, Any]] = []
    for match in SENTENCE_RE.finditer(raw):
        piece = match.group(0)
        if not piece.strip():
            continue
        result.append({
            "index": len(result),
            "text": piece,
            "start": match.start(),
            "end": match.end(),
            "chars": compact_len(piece),
        })
    return result


def sentence_similarity(left: Any, right: Any) -> float:
    a, b = _normalize(left), _normalize(right)
    if not a or not b:
        return 0.0
    return round(SequenceMatcher(None, a, b).ratio(), 4)


def align_sentences(original: Any, output: Any) -> List[Dict[str, Any]]:
    """给每个输出句找最相近的原文句，给出对齐相似度。"""
    source_sentences = split_sentences(original)
    output_sentences = split_sentences(output)
    aligned: List[Dict[str, Any]] = []
    for sentence in output_sentences:
        best_index = None
        best_sim = 0.0
        best_source = ""
        for source in source_sentences:
            sim = sentence_similarity(sentence["text"], source["text"])
            if sim > best_sim:
                best_sim = sim
                best_index = source["index"]
                best_source = source["text"]
        item = dict(sentence)
        item["best_source_index"] = best_index
        item["best_similarity"] = best_sim
        item["best_source_text"] = best_source
        aligned.append(item)
    return aligned


def align_source_to_output(original: Any, output: Any) -> List[Dict[str, Any]]:
    """给每个原文句找最相近的输出句，用于判断哪些原文细节被漏掉。"""
    source_sentences = split_sentences(original)
    output_sentences = split_sentences(output)
    result: List[Dict[str, Any]] = []
    for source in source_sentences:
        best_index = None
        best_sim = 0.0
        best_output = ""
        for sentence in output_sentences:
            sim = sentence_similarity(source["text"], sentence["text"])
            if sim > best_sim:
                best_sim = sim
                best_index = sentence["index"]
                best_output = sentence["text"]
        item = dict(source)
        item["best_output_index"] = best_index
        item["best_similarity"] = best_sim
        item["best_output_text"] = best_output
        result.append(item)
    return result


def _contains_any(text: str, terms: List[str]) -> bool:
    normalized = _normalize(text)
    return any(_normalize(term) and _normalize(term) in normalized for term in terms or [])


def select_compression_spans(
    original: Any,
    draft: Any,
    max_chars: int,
    must_keep_entities: Optional[List[str]] = None,
    limit: int = 3,
) -> Dict[str, Any]:
    """字数超过上限时，挑最值得压缩/删除的句子。"""
    current = compact_len(draft)
    excess = max(0, current - int(max_chars))
    if excess <= 0:
        return {"excess": 0, "target_chars": 0, "spans": []}

    target = excess + max(1, math.ceil(excess * 0.05))
    aligned = align_sentences(original, draft)
    scored: List[Dict[str, Any]] = []
    for sentence in aligned:
        text = sentence["text"]
        chars = sentence["chars"]
        if chars <= 1:
            continue
        sim = sentence["best_similarity"]
        if sim < 0.35:
            score = 4.0  # 原文没有的额外描写，优先删/压
            reason = "原文没有对应来源的额外句子"
        elif sim < 0.6:
            score = 3.0
            reason = "与原文对应较弱，可能写了多余内容"
        elif chars > 45:
            score = 2.5
            reason = "过长复合句，修饰可能堆叠"
        else:
            score = 1.0
            reason = "普通句子，可压缩修饰"
        if chars >= 18:
            score += 0.5
        if "“" in text or '"' in text:
            score -= 1.0  # 尽量保留对话信息
        if _contains_any(text, must_keep_entities or []):
            score -= 2.0  # 必须保留实体所在句尽量不整句删
        scored.append({
            "index": sentence["index"],
            "span_text": text,
            "chars": chars,
            "alignment_sim": sim,
            "score": round(score, 2),
            "reason": reason,
        })
    scored.sort(key=lambda item: (-item["score"], -item["chars"], item["index"]))
    selected: List[Dict[str, Any]] = []
    accumulated = 0
    for item in scored:
        if accumulated >= target or len(selected) >= limit:
            break
        item = dict(item)
        item["suggested_remove_chars"] = min(
            item["chars"], max(4, item["chars"] - 6)
        )
        item["suggested_target_chars"] = max(4, item["chars"] - item["suggested_remove_chars"])
        selected.append(item)
        accumulated += item["suggested_remove_chars"]
    return {
        "excess": excess,
        "target_chars": target,
        "estimated_removable": accumulated,
        "spans": selected,
    }


def select_expansion_spans(
    original: Any,
    draft: Any,
    min_chars: int,
    must_keep_entities: Optional[List[str]] = None,
    limit: int = 3,
) -> Dict[str, Any]:
    """字数低于下限时，挑最该扩写且最安全的输出句锚点。"""
    current = compact_len(draft)
    deficit = max(0, int(min_chars) - current)
    if deficit <= 0:
        return {"deficit": 0, "target_chars": 0, "spans": []}

    target = deficit + max(1, math.ceil(deficit * 0.05))
    output_aligned = align_sentences(original, draft)
    source_aligned = align_source_to_output(original, draft)
    uncovered_sources = [
        item for item in source_aligned
        if item["best_similarity"] < 0.6 or item["chars"] >= 8
    ]
    uncovered_sources.sort(key=lambda item: (item["best_similarity"], -item["chars"]))

    scored: List[Dict[str, Any]] = []
    for sentence in output_aligned:
        text = sentence["text"]
        chars = sentence["chars"]
        if chars <= 1:
            continue
        sim = sentence["best_similarity"]
        source_hint = sentence["best_source_text"]
        uncovered = [src for src in uncovered_sources if src["best_output_index"] == sentence["index"]]
        if uncovered:
            source_hint = "；".join(item["text"] for item in uncovered[:2])
            score = 3.0 + sum(1 for _ in uncovered) * 0.3
            reason = "该句对应的原文细节被压缩掉了，可补回"
        elif sim < 0.5:
            score = 2.0
            reason = "输出句偏离原文句，可回到原文补细节"
        elif chars <= 14:
            score = 1.5
            reason = "动作/描写偏干瘪的短句，可补充节奏或感官细节"
        else:
            score = 0.8
            reason = "可小幅补充细节"
        if _contains_any(text, must_keep_entities or []):
            score += 0.2
        if "“" in text or '"' in text:
            score -= 0.3
        scored.append({
            "index": sentence["index"],
            "span_text": text,
            "chars": chars,
            "alignment_sim": sim,
            "source_hint": source_hint or sentence["best_source_text"],
            "score": round(score, 2),
            "reason": reason,
        })
    scored.sort(key=lambda item: (-item["score"], item["chars"], item["index"]))
    selected: List[Dict[str, Any]] = []
    remaining = target
    for item in scored[:limit]:
        item = dict(item)
        item["suggested_add_chars"] = max(4, math.ceil(remaining / max(1, min(limit, len(scored)))))
        selected.append(item)
        remaining = max(0, remaining - item["suggested_add_chars"])
    if not selected and source_aligned:
        # 输出极短、没有可用句时，给出原文里被漏掉最多的句子作为补写依据
        hints = [item["text"] for item in source_aligned[:limit]]
        return {
            "deficit": deficit,
            "target_chars": target,
            "spans": [],
            "missing_source_sentences": hints,
        }
    return {
        "deficit": deficit,
        "target_chars": target,
        "spans": selected,
        "missing_source_sentences": [item["text"] for item in uncovered_sources[:limit]],
    }


def select_similar_spans(original: Any, draft: Any, limit: int = 2) -> List[Dict[str, Any]]:
    """找与原文最相似的长句，用于 near_copy 局部重组。"""
    aligned = align_sentences(original, draft)
    scored = []
    for sentence in aligned:
        if sentence["chars"] < 6:
            continue
        score = sentence["best_similarity"] * sentence["chars"]
        scored.append({
            "index": sentence["index"],
            "span_text": sentence["text"],
            "chars": sentence["chars"],
            "alignment_sim": sentence["best_similarity"],
            "source_hint": sentence["best_source_text"],
            "score": round(score, 2),
            "reason": "与原文高度相似，需要逐句重组句式结构与用词",
        })
    scored.sort(key=lambda item: (-item["score"], item["index"]))
    return scored[:limit]


def select_drift_spans(original: Any, draft: Any, limit: int = 2) -> List[Dict[str, Any]]:
    """语义偏移时，找最可能偏离原文的输出句。"""
    aligned = align_sentences(original, draft)
    scored = []
    for sentence in aligned:
        if sentence["chars"] < 4:
            continue
        score = (1.0 - sentence["best_similarity"]) * 2 + min(sentence["chars"], 60) / 100
        scored.append({
            "index": sentence["index"],
            "span_text": sentence["text"],
            "chars": sentence["chars"],
            "alignment_sim": sentence["best_similarity"],
            "source_hint": sentence["best_source_text"],
            "score": round(score, 2),
            "reason": "与原文对应句差异较大，可能改偏了事实或动作",
        })
    scored.sort(key=lambda item: (-item["score"], item["index"]))
    return scored[:limit]


def find_sentence_for_term(draft: Any, term: str) -> List[Dict[str, Any]]:
    """找到包含指定词语的句子（用于禁用词/新增实体/丢失实体提示）。"""
    normalized_term = _normalize(term)
    if not normalized_term:
        return []
    return [
        {
            "index": sentence["index"],
            "span_text": sentence["text"],
            "chars": sentence["chars"],
            "term": term,
        }
        for sentence in split_sentences(draft)
        if normalized_term in _normalize(sentence["text"])
    ]


def span_count(text: Any, span: str) -> int:
    if not span:
        return 0
    return str(text or "").count(span)


def replace_span_once(text: Any, span: str, new_text: str) -> (str, Optional[str]):
    """要求 span 在候选文本里只出现一次，避免改错位置。"""
    source = str(text or "")
    if not span:
        return source, "span_text 不能为空"
    count = source.count(span)
    if count == 0:
        return source, "span_text 在当前候选中不存在，请从建议片段中复制原文"
    if count > 1:
        return source, f"span_text 在候选中出现了 {count} 次，请带更长的上下文使它唯一"
    return source.replace(span, str(new_text or ""), 1), None
