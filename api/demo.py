"""在线演示版接口：/api/demo/config 与 /api/demo/polish。

- 访客 Key 只从请求头 X-DeepSeek-Key 读取，仅用于本次调用，不落库、不写日志；
- 润色在 API 进程内完成，不进入任务队列，不保存结果；
- 每 IP 每日次数、单次字数、段数与并发数由环境变量控制。
"""

import logging
from typing import Any, Callable, Dict

from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, Field

import demo
from config import normalize_deepseek_key

logger = logging.getLogger(__name__)


class DemoPolishRequest(BaseModel):
    text: str = Field(..., min_length=1, description="要润色的短文本，默认最多 500 字")
    style: str = Field(..., min_length=1, description="演示风格名称")
    polish_mode: str = Field("normal", description="normal / expand / condense")


def _detail(message: str, code: str, **extra: Any) -> Dict[str, Any]:
    data = {"code": code, "message": message}
    data.update(extra)
    return data


def _require_access_code(request: Request, header_code: str) -> None:
    code = header_code or str(request.query_params.get("code") or "")
    if not demo.access_code_ok(code):
        raise HTTPException(
            status_code=403,
            detail=_detail("请输入演示访问码", "access_code_required"),
        )


def build_router(get_engine: Callable[[], Any]) -> APIRouter:
    router = APIRouter(prefix="/api/demo", tags=["demo"])

    def _seed_if_needed(engine: Any) -> None:
        try:
            demo.ensure_demo_seed(engine)
        except Exception as error:  # noqa: BLE001 演示数据初始化失败时页面仍可打开
            logger.warning("演示数据初始化失败：%s", type(error).__name__)

    @router.get("/config")
    def demo_config(
        request: Request,
        x_demo_code: str = Header(default="", alias="X-Demo-Code"),
    ) -> Dict[str, Any]:
        _require_access_code(request, x_demo_code)
        engine = get_engine()
        _seed_if_needed(engine)
        ip = demo.client_ip(request)
        quota = demo.quota_snapshot(ip)
        return {
            "demo_mode": True,
            "access_code_required": bool(demo.access_code()),
            "styles": demo.list_demo_styles(engine),
            "demo_text": demo.DEMO_TEXT,
            "demo_work": demo.load_demo_work(),
            "limits": {
                "daily_limit": quota["daily_limit"],
                "used_today": quota["used_today"],
                "remaining": quota["remaining"],
                "max_chars": demo.max_chars(),
                "max_paragraphs": demo.max_paragraphs(),
                "concurrency": demo.concurrency_limit(),
            },
            "privacy_note": (
                "你的 DeepSeek Key 只保存在当前浏览器标签页，随本次请求发送，"
                "不会写入服务器数据库或日志；润色结果不会保存到服务器。"
            ),
        }

    @router.post("/polish")
    def demo_polish(
        payload: DemoPolishRequest,
        request: Request,
        x_deepseek_key: str = Header(default="", alias="X-DeepSeek-Key"),
        x_demo_code: str = Header(default="", alias="X-Demo-Code"),
    ) -> Dict[str, Any]:
        _require_access_code(request, x_demo_code)

        key = normalize_deepseek_key(x_deepseek_key)
        if not key:
            raise HTTPException(
                status_code=400,
                detail=_detail("请先填写你自己的 DeepSeek API Key，再点击开始润色", "missing_key"),
            )

        text = str(payload.text or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail=_detail("请先输入要润色的文字", "empty_text"))
        if len(text) > demo.max_chars():
            raise HTTPException(
                status_code=400,
                detail=_detail(
                    f"演示版单次最多 {demo.max_chars()} 字，当前 {len(text)} 字，请精简后再试",
                    "text_too_long",
                ),
            )
        paragraphs = demo.split_demo_paragraphs(text)
        if len(paragraphs) > demo.max_paragraphs():
            raise HTTPException(
                status_code=400,
                detail=_detail(
                    f"演示版一次最多 {demo.max_paragraphs()} 段，当前 {len(paragraphs)} 段，请精简后再试",
                    "too_many_paragraphs",
                ),
            )
        style = str(payload.style or "").strip()
        if style not in demo.DEMO_STYLES:
            raise HTTPException(status_code=400, detail=_detail("请选择一个演示风格", "unknown_style"))

        ip = demo.client_ip(request)
        allowed, quota = demo.reserve_quota(ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail=_detail(
                    f"今天的演示次数已用完（每 IP 每日 {quota['daily_limit']} 次），明天再来试试吧",
                    "quota_exceeded",
                    quota=quota,
                ),
            )
        if not demo.acquire_slot():
            demo.release_quota(ip)
            raise HTTPException(
                status_code=429,
                detail=_detail("当前演示人数较多，请稍等几秒再试", "busy", quota=quota),
            )

        try:
            engine = get_engine()
            _seed_if_needed(engine)
            try:
                result = demo.polish_demo_text(
                    engine,
                    key,
                    text,
                    style,
                    payload.polish_mode,
                )
            except demo.DemoError as error:
                demo.release_quota(ip)
                raise HTTPException(
                    status_code=error.status_code,
                    detail=_detail(error.message, error.code),
                ) from error
        finally:
            demo.release_slot()

        result["quota"] = quota
        return result

    return router
