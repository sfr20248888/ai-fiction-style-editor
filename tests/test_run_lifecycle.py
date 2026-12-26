"""run 生命周期测试：队列、事件、租约、checkpoint、审批、取消与运行时恢复。

需要 PostgreSQL + pgvector；CI 会启动服务容器。本地数据库不可用时自动跳过，
设置 REQUIRE_DB_TESTS=1 时则改为直接失败，避免 CI 悄悄跳过。
"""

import os

import pytest


def _check_db():
    try:
        from database import _connection
        from db import runs as repo

        repo.ensure_agent_tables()
        with _connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                cursor.fetchone()
        return True, None
    except Exception as error:  # noqa: BLE001
        return False, error


@pytest.fixture(scope="module")
def runs_repo():
    ok, error = _check_db()
    if not ok:
        message = f"数据库不可用，无法运行 run 生命周期测试：{error}"
        if os.getenv("REQUIRE_DB_TESTS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    from db import runs as repo

    return repo


def _cleanup_runs(run_ids):
    from database import _connection

    ids = [run_id for run_id in run_ids if run_id]
    with _connection() as connection:
        with connection.cursor() as cursor:
            for run_id in ids:
                cursor.execute("DELETE FROM agent_checkpoints WHERE run_id = %s", (run_id,))
                cursor.execute("DELETE FROM agent_approvals WHERE run_id = %s", (run_id,))
                cursor.execute("DELETE FROM agent_events WHERE run_id = %s", (run_id,))
                cursor.execute("DELETE FROM agent_runs WHERE id = %s", (run_id,))


def test_queue_events_checkpoint_approval_cancel(runs_repo):
    from agent.state import RunConfig, new_run_id, text_digest
    from database import _connection

    run_id = new_run_id()
    idem_key = "test-idem-" + run_id[:8]
    try:
        runs_repo.create_run(
            run_id,
            "生命周期测试",
            RunConfig(style="冷峻·白描", budget_tokens=1234).to_dict(),
            text_digest("原文"),
            status="queued",
            source_text="原文",
            idempotency_key=idem_key,
        )
        assert runs_repo.get_run(run_id)["status"] == "queued"
        assert runs_repo.get_run_by_idempotency_key(idem_key)["id"] == run_id

        # 事件序号递增
        assert runs_repo.append_event(run_id, "run.queued", {"a": 1}) == 1
        assert runs_repo.append_event(run_id, "run.started", {"b": 2}) == 2

        # 领取队列 + 续租
        claimed = runs_repo.claim_next_queued_run("test-worker", lease_seconds=60)
        assert claimed and claimed["id"] == run_id and claimed["status"] == "running"
        assert claimed["source_text"] == "原文"
        assert runs_repo.renew_lease(run_id, "test-worker", 60) is True
        assert runs_repo.renew_lease(run_id, "other-worker", 60) is False

        # checkpoint 保存与读取最新一条
        runs_repo.save_checkpoint(run_id, 1, "plan", {"run_id": run_id, "draft": "草稿1"})
        assert runs_repo.load_latest_checkpoint(run_id)["node"] == "plan"
        runs_repo.save_checkpoint(run_id, 2, "research", {"run_id": run_id, "draft": "草稿2"})
        latest = runs_repo.load_latest_checkpoint(run_id)
        assert latest["seq"] == 2 and latest["state"]["draft"] == "草稿2"

        # 等待人工审批 -> 批准 -> 回到队列，审批只能取一次
        runs_repo.update_run_status(run_id, "waiting_human")
        assert runs_repo.record_approval(run_id, "approve", "同意", "tester") is True
        assert runs_repo.get_run(run_id)["status"] == "queued"
        approval = runs_repo.take_approval(run_id)
        assert approval and approval["decision"] == "approve"
        assert runs_repo.take_approval(run_id) is None

        # 租约过期后能恢复回队列
        claimed = runs_repo.claim_next_queued_run("test-worker", lease_seconds=60)
        assert claimed and claimed["id"] == run_id
        with _connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    "UPDATE agent_runs SET lease_expires_at = now() - interval '10 seconds' WHERE id = %s",
                    (run_id,),
                )
        assert runs_repo.recover_stale_runs() >= 1
        assert runs_repo.get_run(run_id)["status"] == "queued"

        # 取消
        cancelled = runs_repo.request_cancel(run_id)
        assert cancelled["status"] == "cancelled"
        assert runs_repo.is_cancel_requested(run_id) is True
    finally:
        _cleanup_runs([run_id])


def test_runtime_checkpoint_resume(runs_repo):
    from agent.runtime import AgentRuntime
    from agent.state import (
        AgentState,
        RunConfig,
        STATUS_RUNNING,
        STATUS_SUCCEEDED,
        new_run_id,
    )

    class DummyEngine:
        pass

    run_id = new_run_id()
    try:
        config = RunConfig(style="冷峻·白描", auto_approve=True, max_repairs=0, budget_tokens=1000).normalize()
        state = AgentState(
            run_id=run_id,
            goal="恢复测试",
            source_text="原文测试",
            config=config,
            constraints={"min_ratio": 1.0, "max_ratio": 2.0},
            status=STATUS_RUNNING,
        )
        state.validation = {"passed": True, "failures": [], "metrics": {}}
        runs_repo.create_run(
            run_id, state.goal, config.to_dict(), "hash", status="running", source_text=state.source_text
        )
        runs_repo.save_checkpoint(run_id, 1, "stub_finish", state.to_dict(include_source=True))

        runtime = AgentRuntime(DummyEngine(), config, persist=True, verbose=False)

        def stub_finish(st, approve_fn):
            st.draft = "恢复成功"
            st.status = STATUS_SUCCEEDED
            runtime.emit("run.finished", {"status": "succeeded"})

        runtime.node_stub_finish = stub_finish
        final_state = runtime.run("", run_id=run_id, resume=True)

        assert final_state.status == STATUS_SUCCEEDED
        assert final_state.draft == "恢复成功"
        assert runs_repo.get_run(run_id)["status"] == "succeeded"
        event_types = [event["type"] for event in runs_repo.get_events(run_id)]
        assert "run.resumed" in event_types and "run.finished" in event_types
        assert runs_repo.load_latest_checkpoint(run_id)["state"]["draft"] == "恢复成功"
    finally:
        _cleanup_runs([run_id])


def test_runtime_pause_for_approval_and_resume(runs_repo):
    from agent.runtime import AgentRuntime
    from agent.state import RunConfig, STATUS_SUCCEEDED, STATUS_WAITING_HUMAN, new_run_id

    class DummyEngine:
        pass

    run_id = new_run_id()
    try:
        config = RunConfig(style="冷峻·白描", auto_approve=False, max_repairs=0, budget_tokens=1000).normalize()
        runtime1 = AgentRuntime(
            DummyEngine(), config, persist=True, verbose=False, pause_for_approval=True
        )

        def stub_prepare(st, approve_fn):
            st.validation = {"passed": True, "failures": [], "metrics": {}}
            return "human_review"

        runtime1.node_prepare = stub_prepare

        def stub_finalize(st, approve_fn):
            runtime1.emit("run.finished", {"status": "succeeded"})
            st.status = STATUS_SUCCEEDED

        runtime1.node_finalize = stub_finalize
        paused = runtime1.run("原文测试", run_id=run_id)

        assert paused.status == STATUS_WAITING_HUMAN
        assert runs_repo.get_run(run_id)["status"] == "waiting_human"
        assert runs_repo.load_latest_checkpoint(run_id)["node"] == "human_review"

        assert runs_repo.record_approval(run_id, "approve", "测试批准", "tester") is True

        runtime2 = AgentRuntime(
            DummyEngine(), config, persist=True, verbose=False, pause_for_approval=True
        )
        runtime2.node_prepare = lambda st, approve_fn: "human_review"

        def stub_finalize2(st, approve_fn):
            runtime2.emit("run.finished", {"status": "succeeded"})
            st.status = STATUS_SUCCEEDED

        runtime2.node_finalize = stub_finalize2
        resumed = runtime2.run("", run_id=run_id, resume=True)

        assert resumed.status == STATUS_SUCCEEDED
        assert runs_repo.get_run(run_id)["status"] == "succeeded"
        assert resumed.approvals and resumed.approvals[-1]["decision"] == "approve"
        event_types = [event["type"] for event in runs_repo.get_events(run_id)]
        assert "approval.required" in event_types
        assert "run.resumed" in event_types
        assert "approval.decided" in event_types
    finally:
        _cleanup_runs([run_id])
