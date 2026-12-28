"""悬浮助手的作品/润色辅助逻辑单元测试。"""

import json

import pytest
from fastapi import HTTPException

import agent.assistant as assistant
from api.runs import _ensure_style_cards_ready


def test_validate_polish_style_accepts_single_and_fusion():
    class FakeEngine:
        def get_all_styles(self):
            return ["风格A", "风格B"]

    style, weights = assistant._validate_polish_style(FakeEngine(), "风格A", {})
    assert style == "风格A"
    assert weights == {}

    style, weights = assistant._validate_polish_style(
        FakeEngine(), "", {"风格A": 0.6, "风格B": 0.4}
    )
    assert style == "风格A"
    assert weights == {"风格A": 0.6, "风格B": 0.4}


def test_chapter_polish_enforces_chapter_token_cap_and_uses_batch_budget(monkeypatch):
    class FakeEngine:
        pass

    plan = {
        "kind": "chapter",
        "text": "第一段足够长的正文内容，用来测试整章批量创建，不会只建一半就中断。",
        "style": "风格A",
        "style_weights": {},
        "polish_mode": "normal",
        "memory_id": None,
        "title": "第一章",
    }
    monkeypatch.setattr(assistant, "_prepare_polish_request", lambda engine, args: plan)
    monkeypatch.setattr(assistant, "_check_style_cards_for_polish", lambda engine, config: None)

    created = []
    monkeypatch.setattr(
        assistant,
        "_create_polish_run",
        lambda engine, text, config, check_quota=True: created.append(text) or "run1",
    )

    # 单章上限低于「每段 5000 × 待处理段数」时，整章拒绝、不创建任何任务
    monkeypatch.setattr(assistant, "AGENT_CHAPTER_TOKEN_CAP", 4000)
    with pytest.raises(ValueError) as error:
        assistant.execute_tool(FakeEngine(), "start_polish", {"mode": "chapter"})
    assert "超过单章上限" in str(error.value)
    assert created == []

    # 上限内正常创建：每段按 5000 预留，并仍按单任务做额度检查
    monkeypatch.setattr(assistant, "AGENT_CHAPTER_TOKEN_CAP", 400000)
    budgets = []
    monkeypatch.setattr(
        assistant,
        "_create_polish_run",
        lambda engine, text, config, check_quota=True: budgets.append(
            (config.budget_tokens, check_quota, config.style_review)
        ) or "run1",
    )
    monkeypatch.setattr(assistant, "_save_job", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        assistant,
        "_job_snapshot",
        lambda job, full_drafts=False: {"total": 1, "skipped": 0},
    )
    result = assistant.execute_tool(FakeEngine(), "start_polish", {"mode": "chapter"}, style_review=True)
    assert result["total"] == 1
    assert budgets == [(5000, True, True)]


def test_job_snapshot_aggregates_status(monkeypatch):
    snapshots = {
        "run1": {"status": "succeeded", "draft": "润色稿一", "repairs": 1, "validation_passed": True},
        "run2": {"status": "failed", "error": "模型失败"},
    }
    monkeypatch.setattr(assistant, "_run_snapshot", lambda run_id: snapshots[run_id])
    job = {
        "job_id": "job_test",
        "kind": "chapter",
        "title": "第一章",
        "style": "风格A",
        "paragraphs": [
            {"idx": 0, "original": "短段", "skipped": True},
            {"idx": 1, "original": "原文一", "run_id": "run1"},
            {"idx": 2, "original": "原文二", "run_id": "run2"},
        ],
    }
    snapshot = assistant._job_snapshot(job, full_drafts=False)
    assert snapshot["status"] == "completed_with_errors"
    assert snapshot["total"] == 3
    assert snapshot["completed"] == 3
    assert snapshot["succeeded"] == 1
    assert snapshot["failed"] == 1
    assert snapshot["skipped"] == 1
    assert snapshot["paragraphs"][1]["polished"] == "润色稿一"


def test_job_snapshot_running_and_single_draft(monkeypatch):
    monkeypatch.setattr(
        assistant,
        "_run_snapshot",
        lambda run_id: {"status": "running", "draft": ""},
    )
    job = {
        "job_id": "job_running",
        "kind": "single",
        "style": "风格A",
        "paragraphs": [{"idx": 0, "original": "原文", "run_id": "run1"}],
    }
    snapshot = assistant._job_snapshot(job)
    assert snapshot["status"] == "running"
    assert snapshot["completed"] == 0
    assert snapshot["paragraphs"][0]["status"] == "running"


class _FakeEngine:
    def __init__(self, plan):
        self.plan = plan
        self.calls = []

    def get_library_records(self):
        return [{"style_tag": "风格A"}]

    def call_deepseek(self, prompt, **kwargs):
        self.calls.append(prompt)
        return json.dumps(self.plan, ensure_ascii=False)


def test_write_tool_requires_confirm_and_can_cancel(monkeypatch):
    session = "test_confirm_session"
    executed = []
    monkeypatch.setattr(
        assistant,
        "_preview_write",
        lambda engine, tool, args: {
            "summary": "给风格【风格A】添加一条文段",
            "details": "示例文段",
            "arguments": {"style": "风格A", "text": "示例文段"},
        },
    )
    monkeypatch.setattr(
        assistant,
        "execute_tool",
        lambda engine, tool, args, session_id=None, style_review=False, chapter_context=True: executed.append((tool, args)) or {"message": "已添加"},
    )
    engine = _FakeEngine({"reply": "请确认", "tool": "add_style_item", "arguments": {"style": "风格A", "text": "示例文段"}})
    response = assistant.chat(engine, session, "给风格A加一条文段", [], {})
    assert response["pending_action"]["tool"] == "add_style_item"
    assert "text" not in response["pending_action"]["arguments"]
    assert executed == []
    assert session in assistant._pending_actions

    confirmed = assistant.confirm(engine, session, response["pending_action"]["action_id"], True)
    assert confirmed["reply"] == "已添加"
    assert executed == [("add_style_item", {"style": "风格A", "text": "示例文段"})]
    assert session not in assistant._pending_actions

    response = assistant.chat(engine, session, "给风格A加一条文段", [], {})
    cancelled = assistant.confirm(engine, session, response["pending_action"]["action_id"], False)
    assert cancelled["cancelled"] is True
    assert len(executed) == 1
    assert session not in assistant._pending_actions


def test_confirm_keeps_pending_action_when_style_conflict(monkeypatch):
    session = "test_conflict_session"
    results = [
        {"message": "风格卡有冲突", "conflicts": [{"conflict_id": "c1", "section": "用词"}]},
        {"message": "已开始润色", "job_id": "job_1"},
    ]
    monkeypatch.setattr(
        assistant,
        "_preview_write",
        lambda engine, tool, args: {
            "summary": "发起润色",
            "details": "示例",
            "arguments": {"style": "风格A", "text": "原文"},
        },
    )
    monkeypatch.setattr(
        assistant,
        "execute_tool",
        lambda engine, tool, args, session_id=None, style_review=False, chapter_context=True: results.pop(0),
    )
    engine = _FakeEngine({"reply": "请确认", "tool": "start_polish", "arguments": {"style": "风格A", "text": "原文"}})
    response = assistant.chat(engine, session, "用风格A润色原文", [], {})
    action_id = response["pending_action"]["action_id"]

    blocked = assistant.confirm(engine, session, action_id, True)
    assert blocked["result"]["conflicts"][0]["conflict_id"] == "c1"
    assert session in assistant._pending_actions
    assert assistant._pending_actions[session]["action_id"] == action_id

    retried = assistant.confirm(engine, session, action_id, True)
    assert retried["result"]["job_id"] == "job_1"
    assert session not in assistant._pending_actions


def test_pending_style_conflict_blocks_polish(tmp_path, monkeypatch):
    monkeypatch.setenv("NOVEL_STYLE_CARD_EDIT_DIR", str(tmp_path))
    style = "测试风格"
    card = "【用词】\n特征：口语化。"
    edited = "【用词】\n特征：必须全部用古风文言。"
    assistant.style_card_store.record_edit(style, card, edited, source="user", base_dir=tmp_path)
    edit = assistant.style_card_store.active_edits(style, base_dir=tmp_path)[0]
    assistant.style_card_store.set_pending_conflicts(
        style,
        [{"edit_id": edit["id"], "reason": "用词冲突", "new_card_text": "口语化"}],
        base_dir=tmp_path,
    )

    with pytest.raises(HTTPException) as error:
        _ensure_style_cards_ready(lambda: None, style, {})
    assert error.value.status_code == 409
    assert error.value.detail["code"] == "style_card_conflict"
    assert error.value.detail["styles"][0]["style"] == style
