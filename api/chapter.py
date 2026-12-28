"""Agent 章节辅助接口：/api/v1/chapter/*。

与 /api/v1/runs 共用 API Key 鉴权；底层通过 Agent ToolRegistry 的
inspect_chapter / route_chapter / generate_inspirations 工具执行。
"""

from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from agent.state import RunConfig
from agent.tools import ToolRegistry
from api.runs import require_api_user


class ChapterRhythmRequest(BaseModel):
    chapter_text: str = Field(..., min_length=1)


class ChapterAnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1)
    enabled_styles: List[str] = Field(..., min_length=1)
    fallback_style: str = Field(..., min_length=1)
    context_text: Optional[str] = None
    use_memory: bool = False
    memory_id: Optional[str] = None


class ChapterInspireRequest(BaseModel):
    context_text: str = Field(..., min_length=1)
    memory_id: Optional[str] = None
    style: str = "通用"


def _call_chapter_tool(engine: Any, name: str, **kwargs: Any) -> Dict[str, Any]:
    registry = ToolRegistry(engine, RunConfig().normalize())
    try:
        result = registry.call(name, **kwargs)
    finally:
        registry.shutdown()
    if not result.ok:
        status_code = int((result.data or {}).get("status_code") or 400)
        raise HTTPException(status_code=status_code, detail=result.error or "Agent 工具执行失败")
    return result.data


def build_router(get_engine: Callable[[], Any]) -> APIRouter:
    router = APIRouter(prefix="/api/v1/chapter", tags=["chapter-agent"])

    @router.post("/rhythm")
    def chapter_rhythm(
        payload: ChapterRhythmRequest,
        user_id: str = Depends(require_api_user),
    ) -> Dict[str, Any]:
        return _call_chapter_tool(get_engine(), "inspect_chapter", text=payload.chapter_text)

    @router.post("/analyze")
    def chapter_analyze(
        payload: ChapterAnalyzeRequest,
        user_id: str = Depends(require_api_user),
    ) -> Dict[str, Any]:
        return _call_chapter_tool(
            get_engine(),
            "route_chapter",
            text=payload.text,
            enabled_styles=payload.enabled_styles,
            fallback_style=payload.fallback_style,
            context_text=payload.context_text or "",
            use_memory=bool(payload.use_memory),
            memory_id=payload.memory_id,
        )

    @router.post("/inspire")
    def chapter_inspire(
        payload: ChapterInspireRequest,
        user_id: str = Depends(require_api_user),
    ) -> Dict[str, Any]:
        return _call_chapter_tool(
            get_engine(),
            "generate_inspirations",
            context_text=payload.context_text,
            memory_id=payload.memory_id,
            style=payload.style or "通用",
        )

    return router


def build_web_router(get_engine: Callable[[], Any]) -> APIRouter:
    """页面自用的章节工具接口：单人本地部署，不要求前端填写 API Key。"""
    router = APIRouter(prefix="/api/web/chapter", tags=["web-chapter"])

    @router.post("/rhythm")
    def web_chapter_rhythm(payload: ChapterRhythmRequest) -> Dict[str, Any]:
        return _call_chapter_tool(get_engine(), "inspect_chapter", text=payload.chapter_text)

    @router.post("/analyze")
    def web_chapter_analyze(payload: ChapterAnalyzeRequest) -> Dict[str, Any]:
        return _call_chapter_tool(
            get_engine(),
            "route_chapter",
            text=payload.text,
            enabled_styles=payload.enabled_styles,
            fallback_style=payload.fallback_style,
            context_text=payload.context_text or "",
            use_memory=bool(payload.use_memory),
            memory_id=payload.memory_id,
        )

    @router.post("/inspire")
    def web_chapter_inspire(payload: ChapterInspireRequest) -> Dict[str, Any]:
        return _call_chapter_tool(
            get_engine(),
            "generate_inspirations",
            context_text=payload.context_text,
            memory_id=payload.memory_id,
            style=payload.style or "通用",
        )

    return router
