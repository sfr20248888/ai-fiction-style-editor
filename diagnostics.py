"""只读诊断：一次性收集数据库、模型、Worker、磁盘、后台任务与最近错误。

隐私约定：
- 不读取也不返回 .env 中的密钥；
- 最近错误只返回任务类型、错误摘要（脱敏 + 截断）与时间，不返回小说原文。
"""

from __future__ import annotations

import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from logging_utils import redact_text

BASE_DIR = Path(__file__).resolve().parent


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file():
                total += item.stat().st_size
        except OSError:
            continue
    return round(total / 1024 / 1024, 2)


def _model_cache_exists(model_name: str = "BAAI/bge-small-zh-v1.5") -> bool:
    cache_root = Path(os.getenv("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    return (cache_root / "hub" / ("models--" + model_name.replace("/", "--"))).exists()


def collect_diagnostics(engine: Any = None) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "read_only": True,
        "privacy": "不包含 API Key、数据库密码和小说原文；错误信息已脱敏并截断",
    }

    # 数据库
    database_ok = False
    database_message = ""
    schema_version = ""
    try:
        from database import (
            count_jobs_by_status,
            get_schema_version,
            list_recent_llm_errors,
            ping as db_ping,
            summarize_llm_usage_today,
        )

        database_ok = bool(db_ping())
        database_message = "连接正常" if database_ok else "数据库无响应"
        if database_ok:
            schema_version = get_schema_version()
    except Exception as error:  # noqa: BLE001
        database_message = f"连接失败：{redact_text(error)[:160]}"
    result["database"] = {
        "ok": database_ok,
        "message": database_message,
        "schema_version": schema_version,
    }

    # 模型
    model_loaded = bool(engine is not None and getattr(engine, "model_embed", None) is not None)
    result["model"] = {
        "ok": model_loaded or _model_cache_exists(),
        "loaded_in_process": model_loaded,
        "cache_exists": _model_cache_exists(),
        "message": "向量模型已加载" if model_loaded else (
            "向量模型已缓存，当前进程尚未加载"
            if _model_cache_exists()
            else "当前环境未检测到向量模型缓存（首次启动会下载；若使用 Docker 版，请在容器内运行诊断）"
        ),
    }

    # Worker 与队列
    if database_ok:
        try:
            from db import runs as runs_repo

            active = runs_repo.count_active_workers(30)
            queue = runs_repo.get_queue_stats()
            result["worker"] = {
                "ok": active > 0,
                "active": active,
                "queue": queue,
                "message": f"运行中（{active} 个）" if active else "未检测到运行中的 Worker",
            }
        except Exception as error:  # noqa: BLE001
            result["worker"] = {"ok": False, "active": 0, "queue": {}, "message": f"检测失败：{redact_text(error)[:160]}"}
    else:
        result["worker"] = {"ok": False, "active": 0, "queue": {}, "message": "数据库不可用，无法检测 Worker"}

    # 后台任务状态
    if database_ok:
        try:
            result["jobs"] = {
                "ok": True,
                "by_status": count_jobs_by_status(),
            }
        except Exception as error:  # noqa: BLE001
            result["jobs"] = {"ok": False, "by_status": {}, "message": redact_text(error)[:160]}
    else:
        result["jobs"] = {"ok": False, "by_status": {}, "message": "数据库不可用"}

    # 磁盘与目录体积
    try:
        usage = shutil.disk_usage(str(BASE_DIR))
        free_gb = round(usage.free / 1024 / 1024 / 1024, 2)
        total_gb = round(usage.total / 1024 / 1024 / 1024, 2)
        used_percent = round((usage.total - usage.free) / max(usage.total, 1) * 100, 1)
        result["disk"] = {
            "ok": free_gb >= 1.0,
            "free_gb": free_gb,
            "total_gb": total_gb,
            "used_percent": used_percent,
            "data_dir_mb": _dir_size_mb(BASE_DIR / "data"),
            "core_assets_mb": _dir_size_mb(BASE_DIR / "core_assets"),
            "message": f"剩余 {free_gb} GB / 共 {total_gb} GB（已用 {used_percent}%）",
        }
    except Exception as error:  # noqa: BLE001
        result["disk"] = {"ok": False, "message": f"磁盘检测失败：{redact_text(error)[:120]}"}

    # 今日用量与最近错误
    if database_ok:
        try:
            today = summarize_llm_usage_today()
            result["usage_today"] = {
                "ok": True,
                "requests": today.get("total_requests") or today.get("requests") or 0,
                "total_tokens": today.get("total_tokens") or 0,
                "error_count": today.get("error_count") or 0,
            }
        except Exception as error:  # noqa: BLE001
            result["usage_today"] = {"ok": False, "message": redact_text(error)[:120]}
        try:
            errors = list_recent_llm_errors(5)
            result["recent_errors"] = [
                {
                    "time": item.get("created_at") or "",
                    "task_type": item.get("task_type") or "",
                    "trace_id": item.get("trace_id") or "",
                    "error": redact_text(item.get("error") or "")[:200],
                }
                for item in errors
            ]
        except Exception as error:  # noqa: BLE001
            result["recent_errors"] = [{"time": "", "task_type": "", "error": f"读取失败：{redact_text(error)[:120]}"}]
    else:
        result["usage_today"] = {"ok": False, "message": "数据库不可用"}
        result["recent_errors"] = []

    checks = [
        result["database"]["ok"],
        result["model"]["ok"],
        result["worker"]["ok"],
        result.get("disk", {}).get("ok", False),
    ]
    result["status"] = "ok" if all(checks) else "degraded"
    return result
