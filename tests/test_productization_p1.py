"""P1 产品化增强：文段搜索排序、历史记录、章节排序与助手任务回填接口。"""

import app
from agent import assistant


def test_library_items_search_sort_and_stats(monkeypatch):
    records = [
        {"id": 1, "style_tag": "古典", "excerpt": "夜色沉沉，风声渐起。", "source": "book", "source_file": "三国演义", "batch_id": "b1", "upload_time": "2026-12-01 10:00:00"},
        {"id": 2, "style_tag": "古典", "excerpt": "他缓缓抬头，看向远处。", "source": "book", "source_file": "西游记", "batch_id": "b2", "upload_time": "2026-12-02 10:00:00"},
        {"id": 3, "style_tag": "古典", "excerpt": "夜色里传来一阵风声，众人皆惊。", "source": "book", "source_file": "三国演义", "batch_id": "b1", "upload_time": "2026-12-03 10:00:00"},
    ]
    monkeypatch.setattr(app, "get_engine", lambda: None)
    monkeypatch.setattr(app, "ensure_style", lambda engine, style: None)
    monkeypatch.setattr(app, "db_list_records", lambda style, batch_id=None, limit=100, offset=0: records)

    result = app.library_items(style="古典", batch_id=None, q="风声", source_file=None, sort="length_desc", limit=10, offset=0)
    assert result["total"] == 2
    assert [item["id"] for item in result["items"]] == [3, 1]
    assert result["stats"]["total"] == 3
    assert result["stats"]["sources"][0]["name"] == "三国演义"
    assert result["stats"]["sources"][0]["count"] == 2

    filtered = app.library_items(style="古典", batch_id="b2", q=None, source_file="西游记", sort="newest", limit=10, offset=0)
    assert filtered["total"] == 1
    assert filtered["items"][0]["id"] == 2


def test_history_endpoints_plumbing(monkeypatch):
    captured = {}

    def fake_save(payload):
        captured["payload"] = payload
        return {"id": 7, **payload}

    monkeypatch.setattr(app, "db_save_polish_history", fake_save)
    monkeypatch.setattr(app, "db_list_polish_history", lambda work_id=None, limit=30: [{"id": 7, "work_id": work_id or "w1"}])
    monkeypatch.setattr(app, "db_get_polish_history", lambda history_id: {"id": history_id, "paragraphs": []})
    monkeypatch.setattr(app, "db_update_polish_history", lambda history_id, payload: {"id": history_id, **payload})
    monkeypatch.setattr(app, "db_delete_polish_history", lambda history_id: history_id == 7)

    request = app.PolishHistoryReq(
        work_id="w1",
        work_name="测试作品",
        style="古典",
        status="partial",
        total_paragraphs=2,
        success_count=1,
        failed_count=1,
        usage={"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        paragraphs=[{"idx": 0, "original": "原文", "polished": "润色后", "status": "success"}],
    )
    created = app.create_polish_history(request)
    assert created["item"]["id"] == 7
    assert captured["payload"]["usage"]["total_tokens"] == 30
    assert app.list_polish_history(work_id="w1", limit=30)["items"][0]["id"] == 7
    assert app.get_polish_history(7)["item"]["id"] == 7
    updated = app.update_polish_history(7, request)
    assert updated["item"]["status"] == "partial"
    assert app.remove_polish_history(7)["deleted"] == 7


def test_reorder_chapters_plumbing(monkeypatch):
    called = {}

    def fake_reorder(mem_id, chapter_ids):
        called["mem_id"] = mem_id
        called["chapter_ids"] = chapter_ids
        return [{"id": 2, "sort_order": 1}, {"id": 1, "sort_order": 2}]

    monkeypatch.setattr(app, "get_engine", lambda: None)
    monkeypatch.setattr(app, "ensure_memory", lambda engine, mem_id: None)
    monkeypatch.setattr(app, "db_reorder_memory_chapters", fake_reorder)
    result = app.reorder_novel_chapters(app.ChapterReorderReq(mem_id="work-1", chapter_ids=[2, 1]))
    assert called == {"mem_id": "work-1", "chapter_ids": [2, 1]}
    assert [item["id"] for item in result["chapters"]] == [2, 1]


def test_assistant_public_job_returns_full_drafts(monkeypatch):
    job = {
        "job_id": "job_test",
        "kind": "chapter",
        "title": "第一章",
        "style": "古典",
        "polish_mode": "normal",
        "memory_id": "work-1",
        "created_at": "2026-12-28T10:00:00",
        "paragraphs": [
            {"idx": 0, "original": "第一段原文", "run_id": "run-1"},
            {"idx": 1, "original": "第二段原文", "skipped": True},
        ],
    }
    monkeypatch.setattr(assistant, "_polish_jobs", {"job_test": job})
    monkeypatch.setattr(assistant, "_run_snapshot", lambda run_id: {
        "status": "succeeded",
        "draft": "第一段润色结果",
        "token_in": 12,
        "token_out": 18,
        "repairs": 0,
    })
    result = assistant.get_public_job("job_test")
    assert result is not None
    assert result["memory_id"] == "work-1"
    assert result["polish_mode"] == "normal"
    assert result["total"] == 2
    assert result["paragraphs"][0]["polished"] == "第一段润色结果"
    assert result["paragraphs"][0]["token_in"] == 12
    assert result["paragraphs"][1]["status"] == "skipped"
    assert assistant.get_public_job("missing") is None
