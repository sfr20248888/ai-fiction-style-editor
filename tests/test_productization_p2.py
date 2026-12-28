import asyncio
import json
import uuid

import pytest

import app
from agent import assistant
from agent.chapter import ChapterToolError, route_chapter
from context_guard import (
    build_leak_message,
    extract_previous_context,
    find_context_leaks,
    leak_fix_instruction,
)
from logging_utils import RedactingFilter, redact_text, request_id_from_headers
from work_memory import (
    build_memory_prompt,
    build_profile,
    check_work_memory_contradictions,
    extract_chapter_facts,
)


# ------------------------------------------------------------------ P2-1 作品结构化记忆


def test_extract_chapter_facts_and_build_profile():
    chapters = [
        {
            "id": 1,
            "title": "第一章 青石镇",
            "content": "清晨，张三站在青石镇口。张三的父亲是李四，李四说道：“走吧。”张三点点头，望向远处的落霞山。",
        },
        {
            "id": 2,
            "title": "第二章 落霞山",
            "content": "傍晚，张三和师父王五来到落霞山。王五说道：“今晚在此歇息。”张三抬头看天。",
        },
    ]
    facts = extract_chapter_facts(chapters[0]["content"])
    assert "张三" in facts["characters"]
    assert "青石镇" in facts["places"]
    assert any(item["subject"] == "张三" and item["relation"] == "父亲" and item["object"] == "李四" for item in facts["relationships"])
    assert "清晨" in facts["time_words"]
    assert facts["summary"]

    profile = build_profile(chapters, manual={"notes": "张三怕冷", "manual_places": ["黑风寨"]})
    names = [item["name"] for item in profile["characters"]]
    assert "张三" in names
    assert "李四" in names
    assert any(item["name"] == "青石镇" for item in profile["places"])
    assert any(item["name"] == "落霞山" for item in profile["places"])
    assert "黑风寨" in profile["manual_places"]
    assert len(profile["chapter_summaries"]) == 2
    assert profile["timeline"][0]["title"] == "第一章 青石镇"
    assert profile["notes"] == "张三怕冷"


def test_work_memory_prompt_prioritizes_mentioned_names():
    profile = build_profile([
        {"id": 1, "title": "第一章", "content": "张三的父亲是李四。张三说道：“走。”李四说道：“好。”王五说道：“等等。”"},
    ], manual={"notes": "所有人称呼长辈用师父"})
    prompt = build_memory_prompt(profile, query_text="张三看着李四，想起父亲的话。")
    assert "【作品记忆】" in prompt
    assert "本段涉及人物：张三、李四" in prompt
    assert "张三—父亲—李四" in prompt
    assert "所有人称呼长辈用师父" in prompt


def test_check_work_memory_contradictions_detects_relation_and_place_changes():
    profile = build_profile([
        {"id": 1, "title": "第一章", "content": "张三的父亲是李四。清晨，他们来到青石镇，又路过落霞山。"},
    ])
    assert check_work_memory_contradictions(
        "张三的父亲是李四，他们来到青石镇。",
        "张三的父亲是李四，一行人走进青石镇。",
        profile,
    ) == []

    relation_issues = check_work_memory_contradictions(
        "张三的父亲是李四，他们来到青石镇。",
        "张三的父亲是王五，一行人走进青石镇。",
        profile,
    )
    assert relation_issues and relation_issues[0]["code"] == "memory_contradiction"

    place_issues = check_work_memory_contradictions(
        "他们来到青石镇。",
        "他们来到落霞山。",
        profile,
    )
    assert place_issues and place_issues[0]["code"] == "memory_place_conflict"


def test_work_memory_endpoints_plumbing(monkeypatch):
    saved = {}

    class FakeEngine:
        def get_work_memory(self, mem_id, refresh_if_missing=True):
            return {"characters": [{"name": "张三", "mentions": 2}], "notes": "旧设定"}

    monkeypatch.setattr(app, "get_engine", lambda: FakeEngine())
    monkeypatch.setattr(app, "ensure_memory", lambda engine, mem_id: None)
    monkeypatch.setattr(app, "db_get_work_memory_profile", lambda mem_id: {"notes": "旧设定"})
    monkeypatch.setattr(
        app,
        "db_list_memory_chapters_for_export",
        lambda mem_id: [{"id": 1, "title": "第一章", "content": "张三说道：“走。”张三的父亲是李四。"}],
    )

    def fake_save(mem_id, data):
        saved["mem_id"] = mem_id
        saved["data"] = data
        return data

    monkeypatch.setattr(app, "db_save_work_memory_profile", fake_save)
    monkeypatch.setattr(app, "refresh_work_memory_safely", lambda engine, mem_id: None)

    listed = app.get_work_memory_profile(mem_id="work-1", refresh=False)
    assert listed["profile"]["notes"] == "旧设定"

    request = app.WorkMemoryUpdateReq(
        mem_id="work-1",
        notes="张三怕冷",
        manual_characters=["张三"],
        manual_places=["青石镇"],
        manual_relationships=["张三—师父—王五"],
    )
    updated = app.update_work_memory_profile(request)
    assert saved["mem_id"] == "work-1"
    assert updated["profile"]["notes"] == "张三怕冷"
    assert "青石镇" in updated["profile"]["manual_places"]
    assert "张三" in [item["name"] for item in updated["profile"]["characters"]]


# ------------------------------------------------------------------ P2-2 上下文串入检查


def test_context_guard_detects_whole_sentence_and_long_fragment():
    previous = "夜色沉沉，林间传来一阵急促的脚步声。他握紧刀柄，慢慢朝祠堂方向走去。"
    source = "祠堂门口站着一个陌生人。"
    whole = "祠堂门口站着一个陌生人。夜色沉沉，林间传来一阵急促的脚步声。"
    leaks = find_context_leaks(source, whole, previous)
    assert any("夜色沉沉" in item for item in leaks)

    fragment = "祠堂门口站着一个陌生人，他握紧刀柄，慢慢朝祠堂方向走去。"
    leaks2 = find_context_leaks(source, fragment, previous)
    assert leaks2
    assert "握紧刀柄" in leaks2[0]

    message = build_leak_message(leaks2)
    assert "上一段" in message
    assert "删掉" in leak_fix_instruction()


def test_context_guard_ignores_short_overlap_and_source_own_sentence():
    previous = "好的。他点点头。"
    assert find_context_leaks("他转身离开。", "他点点头，转身离开。", previous) == []

    previous2 = "他缓缓抬头，看向远处。"
    source2 = "他缓缓抬头，看向远处，心里却想着别的事。"
    assert find_context_leaks(source2, "他缓缓抬头，看向远处，心里盘算着下一步。", previous2) == []


def test_extract_previous_context_formats():
    page_context = "【章节上下文】\n上文：张三推门进来，屋里一片安静。\n章节体检：短句偏多\n衔接：不要为了衔接硬加过渡"
    assert extract_previous_context({"chapter_context": page_context}) == "张三推门进来，屋里一片安静。"
    assert extract_previous_context({"previous_context": "上一段原文"}) == "上一段原文"
    assert extract_previous_context({"chapter_context": "直接传的上一段原文"}) == "直接传的上一段原文"


# ------------------------------------------------------------------ P2-4 分类器不再每段调用


def test_route_chapter_batches_predictions_and_guards_long_text():
    calls = {"single": 0, "batch": 0}

    class FakeEngine:
        def get_all_styles(self):
            return ["古典", "白话"]

        def predict_paragraph_style(self, text):
            calls["single"] += 1
            return "古典", 0.9

        def predict_paragraph_styles(self, texts):
            calls["batch"] += 1
            return [("古典", 0.9) for _ in texts]

    paragraphs = [f"这是第{i}段足够长的正文内容，用来测试批量风格路由。" for i in range(120)]
    result = route_chapter(
        FakeEngine(),
        text="\n".join(paragraphs),
        enabled_styles=["古典", "白话"],
        fallback_style="白话",
    )
    assert result["count"] == 120
    assert calls == {"single": 0, "batch": 1}

    with pytest.raises(ChapterToolError) as error:
        route_chapter(FakeEngine(), text="字" * 300_001, enabled_styles=["古典"], fallback_style="古典")
    assert "太长" in str(error.value)

    many = "\n".join(f"第{i}段足够长的正文内容。" for i in range(801))
    with pytest.raises(ChapterToolError) as error2:
        route_chapter(FakeEngine(), text=many, enabled_styles=["古典"], fallback_style="古典")
    assert "分成多章" in str(error2.value)


# ------------------------------------------------------------------ P2-7 后台任务持久化


def test_background_job_persisted_and_marked_interrupted():
    from database import (
        delete_background_job,
        get_background_job,
        mark_background_jobs_interrupted,
        upsert_background_job,
    )

    kind = "test_kind_" + uuid.uuid4().hex[:8]
    job_id = "job_" + uuid.uuid4().hex[:8]
    upsert_background_job(job_id, kind, "running", {"job_id": job_id, "status": "running", "stage": "处理中"})
    loaded = get_background_job(job_id, kind=kind)
    assert loaded and loaded["status"] == "running"

    count = mark_background_jobs_interrupted(kind, "服务重启导致任务中断")
    assert count == 1
    interrupted = get_background_job(job_id, kind=kind)
    assert interrupted["status"] == "interrupted"
    assert interrupted["retryable"] is True
    assert "中断" in interrupted["message"]
    delete_background_job(job_id)
    assert get_background_job(job_id, kind=kind) is None


def test_assistant_pending_and_polish_job_persist_across_restart(monkeypatch):
    from database import delete_assistant_polish_job

    session_id = "test_session_" + uuid.uuid4().hex[:8]
    pending = {"action_id": "a1", "tool": "start_polish", "arguments": {"mode": "single"}, "created_at_ts": 1}
    monkeypatch.setattr(assistant, "_pending_actions", {})
    assistant._store_pending(session_id, pending)
    # 模拟重启：清空内存后再读，应从数据库恢复
    monkeypatch.setattr(assistant, "_pending_actions", {})
    restored = assistant._load_pending(session_id)
    assert restored and restored["action_id"] == "a1"
    assistant._remove_pending(session_id)
    monkeypatch.setattr(assistant, "_pending_actions", {})
    assert assistant._load_pending(session_id) is None

    job_id = "job_" + uuid.uuid4().hex[:8]
    job = {
        "job_id": job_id,
        "kind": "chapter",
        "title": "第一章",
        "style": "古典",
        "polish_mode": "normal",
        "memory_id": "",
        "created_at": "2026-12-28T10:00:00",
        "paragraphs": [{"idx": 0, "original": "原文", "run_id": "run-1"}],
    }
    monkeypatch.setattr(assistant, "_polish_jobs", {})
    monkeypatch.setattr(assistant, "_last_job_by_session", {})
    assistant._save_job(session_id, job)
    monkeypatch.setattr(assistant, "_polish_jobs", {})
    monkeypatch.setattr(assistant, "_last_job_by_session", {})
    loaded = assistant._get_job("", session_id)
    assert loaded and loaded["job_id"] == job_id
    delete_assistant_polish_job(job_id)


# ------------------------------------------------------------------ P2-11 日志脱敏与诊断


def test_redact_text_hides_keys_and_truncates_long_text(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-envsecret123456")
    raw = "调用失败 key=sk-abcdef1234567890 Authorization: Bearer abcdef1234567890 password=mysecret"
    masked = redact_text(raw)
    assert "sk-abcdef1234567890" not in masked
    assert "abcdef1234567890" not in masked
    assert "mysecret" not in masked
    assert "sk-envsecret123456" not in redact_text("env sk-envsecret123456")

    long_text = "长" * 500
    short = redact_text(long_text)
    assert "已截断" in short and len(short) < 200


def test_redacting_filter_and_request_id():
    filter_obj = RedactingFilter()
    record = __import__("logging").LogRecord("x", 20, __file__, 1, "key sk-secretsecret12345", None, None)
    assert filter_obj.filter(record) is True
    assert "sk-secretsecret12345" not in record.msg

    assert request_id_from_headers({"X-Request-ID": "abc-123"}) == "abc-123"
    generated = request_id_from_headers({})
    assert 8 <= len(generated) <= 64
    assert request_id_from_headers({"X-Request-ID": "bad id\n"}) != "bad id\n"


def test_request_id_middleware_adds_header_and_redacts_error():
    class FakeURL:
        path = "/api/health"

    class FakeRequest:
        method = "GET"
        headers = {}
        url = FakeURL()
        class State:
            pass
        state = State()

    class FakeResponse:
        status_code = 200
        headers = {}

    async def call_next(request):
        return FakeResponse()

    response = asyncio.run(app.request_id_middleware(FakeRequest(), call_next))
    assert response.headers.get("X-Request-ID")

    async def failing_next(request):
        raise RuntimeError("boom sk-secretsecret12345")

    failed = asyncio.run(app.request_id_middleware(FakeRequest(), failing_next))
    assert failed.status_code == 500
    body = json.loads(failed.body.decode("utf-8"))
    assert body["request_id"] == failed.headers.get("X-Request-ID")
    assert "sk-secret" not in body["detail"]


def test_collect_diagnostics_is_read_only_and_has_no_secrets(monkeypatch):
    from diagnostics import collect_diagnostics

    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-diagnosticsecret12345")
    report = collect_diagnostics(None)
    text = json.dumps(report, ensure_ascii=False)
    assert "sk-diagnosticsecret12345" not in text
    for key in ("database", "model", "worker", "disk", "recent_errors", "jobs", "privacy"):
        assert key in report
    assert report["read_only"] is True
    assert "schema_version" in report["database"]


def test_placeholder_api_keys_are_treated_as_unconfigured(monkeypatch):
    from api.runs import _load_api_keys

    monkeypatch.setenv("AGENT_API_KEYS", "change-me:alice,your-api-key:alice, real-key:alice")
    assert _load_api_keys() == {"real-key": "alice"}

    monkeypatch.setenv("AGENT_API_KEYS", "change-me:alice")
    assert _load_api_keys() == {}
