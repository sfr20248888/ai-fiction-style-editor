"""日志脱敏工具：确保错误日志不打印 API Key 与整段小说原文。

- 对常见密钥格式（sk-xxx、Bearer xxx、环境变量中的真实密钥）统一替换为 ***；
- 对超长连续文本截断，只保留前 60 字，避免把整章原文写进日志；
- 通过 logging.Filter 挂到根 logger，worker 与 API 进程启动时各装一次。
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9_\-\.]{8,}"),
    re.compile(r"(?i)(x-deepseek-key\s*[:=]\s*)[A-Za-z0-9_\-\.]{8,}"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)[A-Za-z0-9_\-\.]{8,}"),
    re.compile(r"(?i)(password\s*[:=]\s*)[^\s,;]+"),
]

LONG_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff，。！？、；：“”‘’（）\s]{200,}")

_ENV_SECRET_KEYS = ("DEEPSEEK_API_KEY", "NOVEL_DB_PASSWORD", "AGENT_API_KEYS")


def _env_secrets() -> list:
    values = []
    for key in _ENV_SECRET_KEYS:
        raw = str(os.getenv(key, "") or "").strip()
        if not raw:
            continue
        for part in raw.split(","):
            token = part.split(":", 1)[0].strip()
            if len(token) >= 6:
                values.append(token)
    return sorted(set(values), key=len, reverse=True)


def redact_text(value: Any, max_cjk_run: int = 160) -> str:
    """脱敏文本：隐藏密钥、截断超长正文。"""
    text = str(value)
    for secret in _env_secrets():
        text = text.replace(secret, "***")
    for pattern in SECRET_PATTERNS:
        text = pattern.sub(lambda match: (match.group(1) if match.lastindex else "") + "***", text)

    def _shorten(match: re.Match) -> str:
        chunk = match.group(0)
        if len(chunk) <= max_cjk_run:
            return chunk
        return chunk[:60] + f"…[已截断，共 {len(chunk)} 字]"

    return LONG_CJK_RUN_RE.sub(_shorten, text)


class RedactingFilter(logging.Filter):
    """logging.Filter：对日志消息和参数做脱敏，避免泄露密钥和原文。"""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        try:
            if isinstance(record.msg, str):
                record.msg = redact_text(record.msg)
            if record.args:
                if isinstance(record.args, dict):
                    record.args = {key: redact_text(value) for key, value in record.args.items()}
                else:
                    record.args = tuple(redact_text(value) for value in record.args)
            if record.exc_text:
                record.exc_text = redact_text(record.exc_text)
        except Exception:  # noqa: BLE001 脱敏失败不能影响日志输出
            pass
        return True


def install_log_redaction() -> None:
    """给根 logger 及其 handler 安装脱敏过滤器（重复调用安全）。"""
    root = logging.getLogger()
    if not any(isinstance(item, RedactingFilter) for item in root.filters):
        root.addFilter(RedactingFilter())
    for handler in root.handlers:
        if not any(isinstance(item, RedactingFilter) for item in handler.filters):
            handler.addFilter(RedactingFilter())


def request_id_from_headers(headers: Any) -> str:
    value = ""
    try:
        value = str(headers.get("X-Request-ID") or headers.get("x-request-id") or "").strip()
    except Exception:  # noqa: BLE001
        value = ""
    if value and 1 <= len(value) <= 64 and re.fullmatch(r"[A-Za-z0-9_\-\.]+", value):
        return value
    from uuid import uuid4

    return uuid4().hex[:12]
