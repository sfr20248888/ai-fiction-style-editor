"""阶段 B 的后台 Worker：从 PostgreSQL 队列消费 Agent 运行任务。

用法（独立进程）：
    python -m agent.worker
    python -m agent.worker --once

设计：
- 队列直接用 agent_runs.status='queued' + FOR UPDATE SKIP LOCKED，无需 Redis；
- 每个任务带 worker_id 与 lease_expires_at，worker 定期续租；
- 启动时把租约过期的 running 任务重新入队，运行中从最新 checkpoint 恢复；
- pause_for_approval=True：门禁后停在 waiting_human，不占住 worker；审批后重新入队续跑；
- AGENT_WORKER_CONCURRENCY 控制单进程同时处理多少个任务（默认 3，范围 1~8）。
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional
from uuid import uuid4

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.runtime import AgentRuntime  # noqa: E402
from agent.state import RunConfig  # noqa: E402
from config import normalize_deepseek_key  # noqa: E402
from db import runs as runs_repo  # noqa: E402

logger = logging.getLogger("agent.worker")

DEFAULT_WORKER_CONCURRENCY = 3
MAX_WORKER_CONCURRENCY = 8

_inline_thread: Optional[threading.Thread] = None
_inline_stop = threading.Event()


def resolve_worker_concurrency(value: Optional[int] = None) -> int:
    """解析 worker 并发数：显式传入优先，否则读取 AGENT_WORKER_CONCURRENCY。"""
    raw: object = value
    if raw is None or raw == "":
        raw = os.getenv("AGENT_WORKER_CONCURRENCY", str(DEFAULT_WORKER_CONCURRENCY))
    try:
        concurrency = int(float(raw))
    except (TypeError, ValueError):
        concurrency = DEFAULT_WORKER_CONCURRENCY
    return max(1, min(concurrency, MAX_WORKER_CONCURRENCY))


def run_once(engine_provider: Callable[[], object], worker_id: str, lease_seconds: int = 180) -> bool:
    """领取并执行一个排队任务；没有任务返回 False。"""
    row = runs_repo.claim_next_queued_run(worker_id, lease_seconds=lease_seconds)
    if not row:
        return False
    run_id = str(row["id"])
    source_text = row.get("source_text") or ""
    if not str(source_text).strip():
        runs_repo.finish_run(
            run_id, status="failed", error_code="invalid_input",
            error_message="任务缺少原文（source_text），无法执行或恢复",
        )
        return True

    config = RunConfig.from_dict(row.get("config") or {})
    stop_heartbeat = threading.Event()
    lease_thread = None
    if lease_seconds > 10:
        interval = max(5.0, lease_seconds / 3.0)

        def _heartbeat() -> None:
            while not stop_heartbeat.wait(interval):
                try:
                    if not runs_repo.renew_lease(run_id, worker_id, lease_seconds):
                        return
                except Exception as error:
                    logger.warning("续租失败 run=%s: %s", run_id, error)

        lease_thread = threading.Thread(target=_heartbeat, name=f"lease-{run_id[:8]}", daemon=True)
        lease_thread.start()

    try:
        engine = engine_provider()
        runtime = AgentRuntime(
            engine,
            config,
            out_dir=None,
            persist=True,
            verbose=False,
            pause_for_approval=True,
        )
        state = runtime.run(source_text, run_id=run_id, resume=True)
        logger.info("run=%s status=%s attempts=%s repairs=%s", run_id, state.status, state.attempts, state.repairs)
    except Exception as error:
        logger.exception("worker 执行失败 run=%s: %s", run_id, error)
        try:
            runs_repo.finish_run(
                run_id, status="failed", error_code="internal",
                error_message=f"{type(error).__name__}: {error}",
            )
        except Exception as db_error:
            logger.warning("失败状态写入数据库失败：%s", db_error)
    finally:
        stop_heartbeat.set()
        if lease_thread is not None:
            lease_thread.join(timeout=1.0)
    return True


def run_loop(
    engine_provider: Callable[[], object],
    *,
    worker_id: str,
    lease_seconds: int = 180,
    poll_interval: float = 1.0,
    once: bool = False,
    stop_event: Optional[threading.Event] = None,
    max_runs: int = 0,
    concurrency: Optional[int] = None,
) -> int:
    """Worker 主循环；返回本进程处理过的任务数。

    once / max_runs 用于测试和一次性执行，固定单线程；
    常驻模式按 AGENT_WORKER_CONCURRENCY 启动多个消费线程，各自独立领取任务。
    """
    stop_event = stop_event or threading.Event()
    try:
        recovered = runs_repo.recover_stale_runs()
        if recovered:
            logger.info("启动恢复：%s 个过期运行已重新入队", recovered)
    except Exception as error:
        logger.warning("启动恢复过期任务失败：%s", error)

    hb_stop = threading.Event()

    def _heartbeat_loop() -> None:
        while not hb_stop.is_set():
            try:
                runs_repo.heartbeat_worker(worker_id)
            except Exception as error:
                logger.debug("worker 心跳写入失败：%s", error)
            hb_stop.wait(5.0)

    hb_thread = threading.Thread(
        target=_heartbeat_loop, name=f"worker-heartbeat-{worker_id}", daemon=True
    )
    hb_thread.start()

    try:
        workers = 1 if (once or max_runs > 0) else resolve_worker_concurrency(concurrency)

        if workers <= 1:
            processed = 0
            while not stop_event.is_set():
                try:
                    did_work = run_once(engine_provider, worker_id, lease_seconds=lease_seconds)
                except Exception as error:
                    logger.exception("领取/执行任务异常：%s", error)
                    did_work = False
                if did_work:
                    processed += 1
                    if once or (max_runs > 0 and processed >= max_runs):
                        break
                    continue
                if once:
                    break
                stop_event.wait(poll_interval)
            return processed

        logger.info("worker 并发消费已启动：concurrency=%s", workers)
        processed_total = 0
        processed_lock = threading.Lock()

        def _consume(index: int) -> None:
            nonlocal processed_total
            thread_worker_id = f"{worker_id}-c{index + 1}"
            while not stop_event.is_set():
                try:
                    did_work = run_once(engine_provider, thread_worker_id, lease_seconds=lease_seconds)
                except Exception as error:
                    logger.exception("领取/执行任务异常：%s", error)
                    did_work = False
                if did_work:
                    with processed_lock:
                        processed_total += 1
                    continue
                stop_event.wait(poll_interval)

        threads = [
            threading.Thread(target=_consume, args=(index,), name=f"{worker_id}-c{index + 1}", daemon=True)
            for index in range(workers)
        ]
        for thread in threads:
            thread.start()
        try:
            while any(thread.is_alive() for thread in threads):
                for thread in threads:
                    thread.join(timeout=0.2)
                if stop_event.is_set():
                    break
        except KeyboardInterrupt:
            stop_event.set()
        finally:
            stop_event.set()
            deadline = time.time() + 3.0
            for thread in threads:
                remaining = max(0.0, deadline - time.time())
                if remaining > 0:
                    thread.join(timeout=remaining)
        return processed_total
    finally:
        hb_stop.set()


def start_inline_worker(engine_provider: Callable[[], object]) -> bool:
    """在 API 进程内启动一个后台 worker 线程（便于一条命令启动）。

    设置环境变量 AGENT_INLINE_WORKER=0 可关闭，改为单独运行 `python -m agent.worker`。
    """
    global _inline_thread
    enabled = str(os.getenv("AGENT_INLINE_WORKER", "1")).strip().lower() not in ("0", "false", "off", "no")
    if not enabled or (_inline_thread is not None and _inline_thread.is_alive()):
        return False
    _inline_stop.clear()
    worker_id = f"inline-{uuid4().hex[:8]}"
    lease_seconds = int(os.getenv("AGENT_LEASE_SECONDS", "180"))
    poll_interval = float(os.getenv("AGENT_WORKER_POLL_INTERVAL", "1.0"))

    def _run() -> None:
        run_loop(
            engine_provider,
            worker_id=worker_id,
            lease_seconds=lease_seconds,
            poll_interval=poll_interval,
            stop_event=_inline_stop,
        )

    _inline_thread = threading.Thread(target=_run, name="agent-inline-worker", daemon=True)
    _inline_thread.start()
    logger.info("内联 Agent worker 已启动：%s（concurrency=%s）", worker_id, resolve_worker_concurrency())
    return True


def stop_inline_worker(timeout: float = 3.0) -> None:
    global _inline_thread
    _inline_stop.set()
    if _inline_thread is not None and _inline_thread.is_alive():
        _inline_thread.join(timeout=timeout)
    _inline_thread = None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Agent 后台任务 Worker")
    parser.add_argument("--worker-id", default=f"worker-{uuid4().hex[:8]}")
    parser.add_argument("--lease-seconds", type=int, default=int(os.getenv("AGENT_LEASE_SECONDS", "180")))
    parser.add_argument("--poll-interval", type=float, default=float(os.getenv("AGENT_WORKER_POLL_INTERVAL", "1.0")))
    parser.add_argument("--once", action="store_true", help="最多处理一个任务后退出")
    parser.add_argument("--max-runs", type=int, default=0, help="处理 N 个任务后退出；0 表示常驻")
    parser.add_argument("--concurrency", type=int, default=None,
                        help="常驻模式同时处理的任务数；默认读取 AGENT_WORKER_CONCURRENCY（3）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        from logging_utils import install_log_redaction

        install_log_redaction()
    except Exception:
        pass
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
    from engine import PolishingEngine

    api_key = normalize_deepseek_key(os.getenv("DEEPSEEK_API_KEY"))
    if not api_key:
        logger.warning("未配置 DEEPSEEK_API_KEY：worker 仍会启动，但暂时无法执行润色任务")

    engine_box: dict = {}
    engine_lock = threading.Lock()

    def engine_provider():
        if not api_key:
            raise RuntimeError("未配置 DEEPSEEK_API_KEY，无法润色；请在 .env 中填写后重启服务")
        with engine_lock:
            if "engine" not in engine_box:
                engine_box["engine"] = PolishingEngine(api_key)
            return engine_box["engine"]

    try:
        processed = run_loop(
            engine_provider,
            worker_id=args.worker_id,
            lease_seconds=args.lease_seconds,
            poll_interval=args.poll_interval,
            once=args.once,
            max_runs=args.max_runs,
            concurrency=args.concurrency,
        )
    except KeyboardInterrupt:
        processed = 0
    logger.info("worker 退出，已处理 %s 个任务", processed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
