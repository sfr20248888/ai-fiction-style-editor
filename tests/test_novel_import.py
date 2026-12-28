"""整本小说上传（后台导入任务）单元测试。"""

import time

import numpy as np

import novel_import


class FakeEmbed:
    def encode(self, texts, normalize_embeddings=True):
        return np.ones((len(texts), 4), dtype="float32")


class FakeEngine:
    def __init__(self):
        self.model_embed = FakeEmbed()
        self.invalidated = False
        self.card_style = None

    def invalidate_caches(self):
        self.invalidated = True

    def regenerate_style_card(self, style):
        self.card_style = style
        return {"status": "ok"}


def _sample_bytes():
    text = (
        "书名：示例小说\n"
        "作者：示例作者\n"
        "第1章 小镇清晨\n"
        "张三走在镇子的街口，心里嘀咕：这地方怎么连个像样的饭馆都没有，难道赶路的人都不用吃饭吗？"
        "他叹了口气，摸了摸空空的肚子，决定先找个地方填饱肚子再说。\n\n"
        "街角卖烧饼的老头笑眯眯地看着他，说道：年轻人，赶路先填饱肚子，连饭都吃不饱，"
        "哪来的力气走远路？张三听完觉得很有道理，当场掏钱买了两个烧饼。\n"
    )
    return text.encode("gb18030")


def test_decode_and_clean_and_source_tag():
    raw = novel_import.decode_novel_bytes(_sample_bytes())
    assert "张三走在镇子的街口" in raw
    cleaned, stats = novel_import.gentle_clean_novel(raw)
    assert "书名" not in cleaned and "作者" not in cleaned
    assert "第1章" not in cleaned
    assert stats["removed"]["ads_or_notes"] == 2
    assert stats["removed"]["chapter_headings"] == 1
    chunks, chunk_stats = novel_import.prepare_chunks(cleaned)
    assert len(chunks) == 1
    assert all(len(chunk) >= 60 for chunk in chunks)
    assert chunk_stats == {}
    assert novel_import.derive_source_tag("《示例小说》作者：示例作者.txt") == "示例小说"


def _wait_job(job_id, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = novel_import.get_full_import_job(job_id)
        if job and job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError("整本导入任务超时未完成")


def test_full_import_job_saves_chunks_and_skips_duplicates(monkeypatch):
    saved_records = []
    monkeypatch.setattr(novel_import, "db_list_records", lambda style: [])
    monkeypatch.setattr(
        novel_import,
        "db_add_records",
        lambda records: saved_records.extend(records) or len(records),
    )
    monkeypatch.setattr(novel_import, "db_get_style_card", lambda style: None)

    engine = FakeEngine()
    callback_called = []
    job_id = novel_import.start_full_import_job(
        engine,
        _sample_bytes(),
        "《示例小说》作者：示例作者.txt",
        "示例风格",
        on_finished=lambda: callback_called.append(True),
    )
    job = _wait_job(job_id)
    assert job["status"] == "done", job.get("error")
    assert job["progress"] == 100
    assert job["total_chunks"] == 1
    assert job["imported"] == 1
    assert job["skipped"] == 0
    assert job["source_tag"] == "示例小说"
    assert engine.invalidated is True
    assert engine.card_style == "示例风格"
    assert callback_called == [True]
    assert len(saved_records) == 1
    assert {record["style_tag"] for record in saved_records} == {"示例风格"}
    assert {record["added_by"] for record in saved_records} == {"full_book_upload"}
    assert all(record["embedding"].shape == (4,) for record in saved_records)

    # 同一本书再次上传：按文段指纹跳过已存在片段，不重复入库
    monkeypatch.setattr(novel_import, "db_list_records", lambda style: saved_records)
    job_id2 = novel_import.start_full_import_job(
        FakeEngine(), _sample_bytes(), "《示例小说》作者：示例作者.txt", "示例风格"
    )
    job2 = _wait_job(job_id2)
    assert job2["status"] == "done", job2.get("error")
    assert job2["imported"] == 0
    assert job2["skipped"] == 1
    assert len(saved_records) == 1
