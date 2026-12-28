"""只读诊断命令：检查数据库、向量模型、Worker、磁盘和最近错误。

用法：
    python scripts/diagnose.py
    python scripts/diagnose.py --json

说明：
- 只读，不修改任何数据；
- 不读取 .env 中的密钥，不输出小说原文；错误信息会脱敏并截断；
- 本地直接运行或容器内运行都可以：docker compose exec api python scripts/diagnose.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _print_human(report: dict) -> None:
    def mark(ok: bool) -> str:
        return "[正常]" if ok else "[异常]"

    print(f"诊断时间：{report.get('generated_at')}")
    print(f"总体状态：{'正常' if report.get('status') == 'ok' else '有异常（见下）'}")
    db = report.get("database", {})
    print(f"{mark(db.get('ok'))} 数据库：{db.get('message')}（schema 版本 {db.get('schema_version') or '未知'}）")
    model = report.get("model", {})
    print(f"{mark(model.get('ok'))} 向量模型：{model.get('message')}")
    worker = report.get("worker", {})
    print(f"{mark(worker.get('ok'))} Worker：{worker.get('message')}")
    disk = report.get("disk", {})
    print(f"{mark(disk.get('ok'))} 磁盘：{disk.get('message')}（data {disk.get('data_dir_mb', 0)} MB，core_assets {disk.get('core_assets_mb', 0)} MB）")
    jobs = report.get("jobs", {})
    if jobs.get("by_status"):
        print(f"后台任务：{jobs.get('by_status')}")
    usage = report.get("usage_today", {})
    if usage.get("ok"):
        print(f"今日调用：{usage.get('requests', 0)} 次，Token {usage.get('total_tokens', 0)}")
    errors = report.get("recent_errors") or []
    if errors:
        print("最近错误：")
        for item in errors:
            print(f"  - {item.get('time')} [{item.get('task_type')}] {item.get('error')}")
    else:
        print("最近错误：无")
    print(f"隐私说明：{report.get('privacy')}")


def main(argv=None) -> int:
    _setup_console()
    parser = argparse.ArgumentParser(description="只读诊断：数据库/模型/Worker/磁盘/最近错误")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv

        load_dotenv(BASE_DIR / ".env")
    except Exception:
        pass
    try:
        from logging_utils import install_log_redaction

        install_log_redaction()
    except Exception:
        pass

    from diagnostics import collect_diagnostics

    engine = None
    try:
        # 不主动加载大模型；若进程内已有引擎则复用
        import app as app_module  # noqa: F401

        engine = getattr(app_module, "_engine", None)
    except Exception:
        engine = None
    report = collect_diagnostics(engine)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human(report)
    return 0 if report.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
