"""一条命令启动 API + Agent Worker。

用法：
    python scripts/launch.py
    python scripts/launch.py --port 8000 --host 0.0.0.0

环境变量：
- PORT / HOST：API 监听地址，默认 0.0.0.0:8000；
- AGENT_LEASE_SECONDS：任务租约秒数，默认 180；
- 其它数据库与 API key 配置沿用项目 .env（NOVEL_DB_*、DEEPSEEK_API_KEY）。

说明：
- 本脚本启动一个 uvicorn 进程和一个独立 worker 进程（共用同一份代码与数据库）；
- API 进程会设置 AGENT_INLINE_WORKER=0，避免与独立 worker 抢同一队列；
- Ctrl+C 会同时结束两个子进程。
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.terminate()
        else:
            process.send_signal(signal.SIGTERM)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(description="启动润色系统 API 与 Agent Worker")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", default=os.getenv("PORT", "8000"))
    parser.add_argument("--reload", action="store_true", help="开发模式：uvicorn 热重载（仅 API）")
    args = parser.parse_args()

    env_api = dict(os.environ)
    env_api["AGENT_INLINE_WORKER"] = "0"
    api_cmd = [
        sys.executable, "-m", "uvicorn", "app:app",
        "--host", str(args.host), "--port", str(args.port),
    ]
    if args.reload:
        api_cmd.append("--reload")
    worker_cmd = [sys.executable, "-m", "agent.worker"]

    print(f"[launch] 启动 API：{' '.join(api_cmd)}", flush=True)
    api = subprocess.Popen(api_cmd, cwd=str(BASE_DIR), env=env_api)
    print(f"[launch] 启动 Worker：{' '.join(worker_cmd)}", flush=True)
    worker = subprocess.Popen(worker_cmd, cwd=str(BASE_DIR), env=dict(os.environ))

    try:
        while True:
            if api.poll() is not None:
                print(f"[launch] API 进程退出：code={api.returncode}", flush=True)
                break
            if worker.poll() is not None:
                print(f"[launch] Worker 进程退出：code={worker.returncode}", flush=True)
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[launch] 收到 Ctrl+C，正在停止...", flush=True)
    finally:
        _terminate(api)
        _terminate(worker)
        for process in (api, worker):
            try:
                process.wait(timeout=5)
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
