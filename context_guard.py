"""上下文串入确定性检查。

问题：整章逐段润色时，模型偶尔会把上一段（上文参考）的整句或长片段写进当前段输出。
提示词只能降低概率，这里用确定性规则兜底：
- 从 constraints 中还原上一段文本（兼容前端【章节上下文】格式与评测直接传上一段原文）；
- 把上一段拆成句子，检查润色稿是否包含「上一段整句」或「长片段」且该片段不在当前段原文里；
- 命中后由 Agent 门禁触发定向修复/重写，而不是只靠提示词。
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List

WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_RE = re.compile(r"[^。！？!?…\n]+[。！？!?…]*")
PUNCT_RE = re.compile(r"[\s，,。！？!?；;：:、“”\"'‘’（）()【】\[\]《》<>…—\-]+")

# 至少这么长的连续重合片段才算“串入”，避免把常见短语误判
MIN_LEAK_FRAGMENT_CHARS = 10
MIN_SENTENCE_CHARS = 8


def _normalize(text: Any) -> str:
    """去掉空白与标点，只保留文字/数字，便于稳定比对。"""
    return PUNCT_RE.sub("", str(text or ""))


def extract_previous_context(constraints: Any) -> str:
    """从 constraints 中取上一段参考文本。

    兼容两种来源：
    1. 页面/助手生成的 chapter_context，形如：
       【章节上下文】\n上文：xxxx\n章节体检：...
    2. 评测脚本直接传 constraints["chapter_context"] = 上一段原文
    3. 显式 constraints["previous_context"]
    """
    if not isinstance(constraints, dict):
        return ""
    explicit = str(constraints.get("previous_context") or "").strip()
    if explicit:
        return explicit
    raw = str(constraints.get("chapter_context") or "").strip()
    if not raw:
        return ""
    lines = raw.splitlines()
    for line in lines:
        text = line.strip()
        if text.startswith("上文："):
            return text[len("上文："):].strip()
        if text.startswith("上文参考") and "：" in text:
            return text.split("：", 1)[1].strip()
    # 不是页面格式：去掉说明性标题/衔接要求，把剩余内容当上一段
    filtered = [
        line.strip() for line in lines
        if line.strip()
        and not line.strip().startswith(("【章节上下文】", "章节体检：", "节奏提示：", "衔接："))
    ]
    return "\n".join(filtered).strip()


def _split_sentences(text: str) -> List[str]:
    return [item.strip() for item in SENTENCE_RE.findall(str(text or "")) if item.strip()]


def find_context_leaks(source_text: str, draft: str, previous_context: str) -> List[str]:
    """返回润色稿里从上一段串入的片段（原文里本来没有的）。

    判定：
    - 上一段某句（规范化后 ≥8 字）完整出现在润色稿、且不在当前段原文里 → 整句串入；
    - 上一段某句与润色稿有 ≥10 字的连续公共片段、且该片段不在当前段原文里 → 长片段串入。
    """
    previous = str(previous_context or "").strip()
    output = str(draft or "")
    source = str(source_text or "")
    if not previous or not output.strip():
        return []

    norm_output = _normalize(output)
    norm_source = _normalize(source)
    if not norm_output:
        return []

    leaks: List[str] = []
    seen = set()
    for sentence in _split_sentences(previous):
        norm_sentence = _normalize(sentence)
        if len(norm_sentence) < MIN_SENTENCE_CHARS:
            continue
        # 当前段原文里本来就有的句子/内容不算串入
        if norm_sentence in norm_source:
            continue
        if norm_sentence in norm_output and norm_sentence not in seen:
            seen.add(norm_sentence)
            leaks.append(sentence.strip()[:80])
            continue
        matcher = difflib.SequenceMatcher(None, norm_sentence, norm_output, autojunk=False)
        for block in matcher.get_matching_blocks():
            if block.size < MIN_LEAK_FRAGMENT_CHARS:
                continue
            fragment = norm_output[block.b:block.b + block.size]
            if fragment in norm_source:
                continue
            if fragment in seen:
                continue
            seen.add(fragment)
            leaks.append(fragment[:80])
    return leaks


def build_leak_message(leaks: List[str]) -> str:
    preview = "；".join(f"「{item}」" for item in leaks[:2])
    return f"润色稿把上一段的内容写进来了：{preview}"


def leak_fix_instruction() -> str:
    return (
        "删掉从上一段照搬的整句或长片段，只保留当前段原文本身的信息；"
        "从当前段原文开头重新组织语言，不要用上一段内容补剧情或补衔接"
    )
