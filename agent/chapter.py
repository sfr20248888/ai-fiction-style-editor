"""章节辅助 Agent 工具：体检、段落路由、剧情灵感。

这些逻辑原先散落在 app.py / engine.py 的旧接口里，现已统一收口到 Agent 工具层，
由 /api/v1/chapter/* 通过 Agent ToolRegistry 调用。旧的 /api/analyze/rhythm、
/api/polish/analyze、/api/polish/inspire 等润色接口已下线。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from retrieval_utils import is_system_panel


class ChapterToolError(Exception):
    """工具层可预期的业务错误，带有 HTTP 状态码，由上层转成 HTTPException。"""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _validate_enabled_styles(engine: Any, enabled_styles: List[str]) -> List[str]:
    all_styles = set(engine.get_all_styles())
    enabled: List[str] = []
    for raw_style in enabled_styles or []:
        style = str(raw_style or "").strip()
        if style not in all_styles:
            raise ChapterToolError(400, f"未知启用风格：{style}")
        if style not in enabled:
            enabled.append(style)
    if not enabled:
        raise ChapterToolError(400, "请至少启用一个风格库后再进行润色")
    return enabled


def _ensure_style(engine: Any, style: str) -> None:
    if style not in engine.get_all_styles():
        raise ChapterToolError(400, f"未知风格：{style}")


def _ensure_enabled_style(style: str, enabled_styles: List[str]) -> None:
    if style not in enabled_styles:
        raise ChapterToolError(400, f"风格【{style}】已被禁用，无法使用")


def _ensure_memory(engine: Any, memory_id: Optional[str]) -> None:
    if not memory_id:
        return
    if not any(item.get("id") == memory_id for item in engine.get_memory_list()):
        raise ChapterToolError(404, f"未找到记忆库：{memory_id}")


MAX_CHAPTER_TEXT_CHARS = 300_000
MAX_CHAPTER_PARAGRAPHS = 800


def split_chapter_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n+", str(text or "").strip()) if len(p.strip()) > 5]


def inspect_chapter(engine: Any, chapter_text: str, trace_id: Optional[str] = None) -> Dict[str, Any]:
    """章节节奏体检：返回客观指标 + 主编点评（短文本自动跳过 LLM）。"""
    return engine.analyze_chapter_rhythm(chapter_text, trace_id=trace_id)


def route_chapter(
    engine: Any,
    *,
    text: str,
    enabled_styles: List[str],
    fallback_style: str,
    context_text: Optional[str] = None,
    use_memory: bool = False,
    memory_id: Optional[str] = None,
) -> Dict[str, Any]:
    """整章段落切分 + 分类器风格路由，返回每段的建议风格与置信度。"""
    enabled = _validate_enabled_styles(engine, enabled_styles)
    fallback = str(fallback_style or "").strip()
    _ensure_style(engine, fallback)
    _ensure_enabled_style(fallback, enabled)
    _ensure_memory(engine, memory_id)

    raw_text = str(text or "")
    if len(raw_text) > MAX_CHAPTER_TEXT_CHARS:
        raise ChapterToolError(
            413,
            f"这一章太长了（约 {len(raw_text)} 字，上限 {MAX_CHAPTER_TEXT_CHARS} 字），请按章节拆成几段分别分析润色",
        )
    paragraphs = split_chapter_paragraphs(raw_text)
    if not paragraphs:
        raise ChapterToolError(400, "未识别到有效段落，请检查输入文本")
    if len(paragraphs) > MAX_CHAPTER_PARAGRAPHS:
        raise ChapterToolError(
            413,
            f"这一章有 {len(paragraphs)} 段（上限 {MAX_CHAPTER_PARAGRAPHS} 段），请分成多章再分析润色",
        )

    batch_predictor = getattr(engine, "predict_paragraph_styles", None)
    if callable(batch_predictor):
        predictions = batch_predictor(paragraphs)
    else:
        predictions = [engine.predict_paragraph_style(paragraph) for paragraph in paragraphs]

    results = []
    for idx, (paragraph, prediction) in enumerate(zip(paragraphs, predictions)):
        predicted, confidence = prediction
        if predicted in enabled:
            suggested_style = predicted
            routed_by = "classifier"
        else:
            suggested_style = fallback
            routed_by = "fallback"

        results.append({
            "idx": idx,
            "original": paragraph,
            "suggested_style": suggested_style,
            "predicted_style": predicted,
            "confidence": round(float(confidence), 4),
            "routed_by": routed_by,
            "is_system_panel": is_system_panel(paragraph),
        })

    return {
        "count": len(results),
        "enabled_styles": enabled,
        "fallback_style": fallback,
        "context_text": context_text or "",
        "use_memory": bool(use_memory or memory_id),
        "memory_id": memory_id,
        "paragraphs": results,
    }


def generate_chapter_inspirations(
    engine: Any,
    *,
    context_text: str,
    memory_id: Optional[str] = None,
    style: str = "通用",
    trace_id: Optional[str] = None,
) -> Dict[str, Any]:
    """基于前文与记忆库生成 A/B/C 三条剧情灵感。"""
    _ensure_memory(engine, memory_id)
    inspirations = engine.generate_inspirations(
        context_text,
        memory_id=memory_id,
        style=style,
        trace_id=trace_id,
    )
    return {
        "status": "ok",
        "inspirations": {
            key: inspirations.get(key) or {"ok": False, "text": ""}
            for key in ("A", "B", "C")
        },
        "memory_id": memory_id,
        "memory_context": inspirations.get("memory_context", ""),
        "error": inspirations.get("error", ""),
    }
