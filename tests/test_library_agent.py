"""风格库智能筛选 Agent 的纯逻辑与任务流程测试。"""

import json
import re
import time

import numpy as np

import library_agent
from library_agent import (
    clean_agent_text,
    normalize_criteria,
    skill_rule_filter,
    skill_select_diverse,
    split_dialogue_safe_chunks,
    split_sentences,
)


def test_split_sentences_respects_quotes():
    sentences = split_sentences("“你好。”他说。然后走了。")
    assert sentences == ["“你好。”他说。", "然后走了。"]


def test_split_dialogue_safe_chunks_keeps_quotes_balanced():
    paragraph = (
        "“你听我说。”他说，“这件事没完，我们得把话说清楚。”"
        "她点点头，没有接话，只是把杯子轻轻放下。"
    )
    text = "第一章 开始\n" + paragraph * 12
    chunks = split_dialogue_safe_chunks(text)
    assert chunks
    for chunk in chunks:
        assert chunk["text"].count("“") == chunk["text"].count("”")


def test_clean_agent_text_keeps_short_dialogue_and_drops_notes():
    raw = "\n".join([
        "第一章 庙会",
        "“你好。”",
        "“今天天气不错。”",
        "作者的话：今天加更，求推荐票！",
        "请收藏本站最新网址 www.example.com",
        "他沿着街道慢慢往前走，路边的摊贩正在吆喝，空气里都是糖炒栗子的香味，远处传来孩子们的笑声。",
    ])
    cleaned, report = clean_agent_text(raw)
    assert "“你好。”" in cleaned
    assert "作者的话" not in cleaned
    assert "最新网址" not in cleaned
    assert report["removed_author_notes"] == 1
    assert report["removed_ad_lines"] == 1
    assert report["quality_passed"] is True


def test_normalize_criteria_falls_back_and_clamps():
    criteria = normalize_criteria(
        {
            "queries": "幽默 日常",
            "include_keywords": ["幽默", "幽默", ""],
            "min_length": 10,
            "max_length": 50,
            "dialogue_min_ratio": 0.8,
            "dialogue_max_ratio": 0.2,
        },
        "找幽默的日常段落",
        100,
    )
    assert criteria["queries"] == ["幽默 日常"]
    assert criteria["include_keywords"] == ["幽默"]
    assert criteria["min_length"] == 80
    assert criteria["max_length"] == 300
    assert criteria["dialogue_min_ratio"] == 0.0
    assert criteria["dialogue_max_ratio"] == 1.0
    assert criteria["target_count"] == 100

    fallback = normalize_criteria(None, "找轻松搞笑的片段", 50)
    assert fallback["queries"] == ["找轻松搞笑的片段"]
    assert fallback["summary"] == ""


def test_rule_filter_applies_keywords_dialogue_and_duplicates():
    criteria = {
        "include_keywords": ["幽默"],
        "exclude_keywords": ["打斗"],
        "min_length": 10,
        "max_length": 500,
        "dialogue_min_ratio": 0.2,
        "dialogue_max_ratio": 1.0,
    }
    chunks = [
        {"text": "“哈哈哈，你真是太幽默了！”他笑着说。", "chapter": 0},
        {"text": "两人激烈打斗起来，刀光剑影，十分危险。", "chapter": 0},
        {"text": "这一段是纯叙述，没有任何对话，也没有关键词。", "chapter": 0},
    ]
    kept, stats = skill_rule_filter(chunks, criteria)
    assert [item["text"] for item in kept] == [chunks[0]["text"]]
    assert stats["dropped_exclude"] == 1
    assert stats["dropped_include"] == 1

    level_one, _ = skill_rule_filter(chunks, criteria, relax_level=1)
    assert len(level_one) == 2
    assert all("打斗" not in item["text"] for item in level_one)

    relaxed_kept, _ = skill_rule_filter(chunks, criteria, relax_level=2)
    assert len(relaxed_kept) == 3


def test_select_diverse_dedupes_and_respects_target():
    base = (
        "“今天天气真不错，我们出去走走吧。”他笑着说，阳光洒在街道上，"
        "路边的树影轻轻摇晃，空气里都是早餐铺子的香味。"
    )
    near_dup = base.replace("真不错", "很不错")
    other = (
        "“你这人怎么这么幽默？”她一边收拾碗筷一边笑，厨房里飘出饭菜的香气，"
        "窗外传来邻居家的电视声。"
    )
    low_score = "这一段虽然语义上沾边，但大模型认为不符合需求，不应混进候选结果里。"
    pool = [
        {"text": base, "match_score": 90, "similarity": 0.9, "reason": "a", "chapter": 0, "judged": True},
        {"text": near_dup, "match_score": 88, "similarity": 0.88, "reason": "b", "chapter": 0, "judged": True},
        {"text": other, "match_score": 80, "similarity": 0.8, "reason": "c", "chapter": 1, "judged": True},
        {"text": low_score, "match_score": 20, "similarity": 0.7, "reason": "d", "chapter": 2, "judged": True},
    ]
    selected = skill_select_diverse(pool, 3)
    assert len(selected) == 2
    assert selected[0]["text"] == base
    assert selected[1]["text"] == other


SAMPLE_TEXT = """第一章 庙会
“你今天怎么又迟到了？”她笑着问。
“路上遇到个卖糖葫芦的，非要跟我聊人生。”他一本正经地回答。
“那你聊赢了吗？”她忍不住笑出声。
“没有，他最后多送了我一串，说我是个妙人。”他耸耸肩。
两人边走边聊，街上人来人往，到处都是吆喝声和笑声。
“说真的，你这种一本正经胡说八道的本事，真该去说相声。”她调侃道。
“过奖过奖，我只是把日常小事讲得稍微幽默一点。”他谦虚地摆摆手。
第二章 比武
两人一言不合动起手来，刀光剑影，打斗十分激烈，周围的人都吓得四散奔逃。
“看招！”他大喝一声，拳风呼啸，打得地面尘土飞扬。
第三章 夜谈
晚上回到住处，他泡了一壶茶，坐在窗边慢慢喝着，想着白天发生的那些有趣的事。
“其实生活里到处都是笑料，只要肯留意。”他自言自语地说。
“你说得对，幽默感这东西，比什么武功都管用。”她推门进来，笑着接话。
"""


def _fake_encode(_model, texts, batch_size=50, normalize_embeddings=True):
    vectors = []
    for text in texts:
        vector = np.array(
            [1.0 if "幽默" in text else 0.0, 1.0 if "打斗" in text else 0.0],
            dtype="float32",
        )
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            vector = np.array([0.1, 0.1], dtype="float32")
            norm = float(np.linalg.norm(vector))
        vectors.append(vector / norm)
    return np.vstack(vectors).astype("float32")


class _StubEngine:
    api_key = "test-key"
    model_embed = None

    def __init__(self):
        self.calls = []

    def get_library_records(self):
        return []

    def call_deepseek(self, prompt, temperature=0.7, task_type="unknown",
                      trace_id=None, metadata=None, usage_sink=None, system=None):
        self.calls.append(task_type)
        if usage_sink is not None:
            usage_sink.update({"prompt_tokens": 100, "completion_tokens": 50, "cost_usd": 0.001})
        if "JSON 字段要求" in prompt:
            return json.dumps({
                "queries": ["幽默 日常 对话"],
                "include_keywords": [],
                "exclude_keywords": ["打斗"],
                "min_length": 80,
                "max_length": 1200,
                "dialogue_min_ratio": 0.0,
                "dialogue_max_ratio": 1.0,
                "summary": "找幽默日常片段",
            }, ensure_ascii=False)
        indices = re.findall(r"\[(\d+)\] ", prompt)
        return json.dumps([
            {"index": int(index), "score": 90 - int(index), "reason": "有幽默日常对话"}
            for index in indices
        ], ensure_ascii=False)


def _wait_job(job_id, timeout=10.0):
    deadline = time.time() + timeout
    job = None
    while time.time() < deadline:
        job = library_agent.get_agent_job(job_id)
        if job and job["status"] in {"done", "error"}:
            break
        time.sleep(0.05)
    return job


def test_agent_job_pipeline_with_stub_engine(monkeypatch):
    monkeypatch.setattr(library_agent, "encode_texts_batched", _fake_encode)
    engine = _StubEngine()
    job_id = library_agent.start_agent_screen(
        engine,
        SAMPLE_TEXT,
        "幽默日常",
        "找幽默的日常对话段落，不要打斗",
        target_count=5,
        source_file="sample.txt",
    )
    job = _wait_job(job_id)
    assert job is not None
    assert job["status"] == "done", job.get("error")
    assert job["progress"] == 100
    assert job["criteria"]["summary"] == "找幽默日常片段"
    assert 1 <= len(job["candidates"]) <= 5
    assert all(item["reason"] == "有幽默日常对话" for item in job["candidates"])
    assert all(0 <= item["score"] <= 1 for item in job["candidates"])
    assert job["summary"]["prompt_tokens"] > 0
    assert job["summary"]["selected"] == len(job["candidates"])
    assert all(step["status"] in {"done", "skipped"} for step in job["steps"])


def test_agent_job_errors_on_empty_text(monkeypatch):
    monkeypatch.setattr(library_agent, "encode_texts_batched", _fake_encode)
    job_id = library_agent.start_agent_screen(
        _StubEngine(),
        "   ",
        "幽默日常",
        "找幽默片段",
        target_count=5,
        source_file="empty.txt",
    )
    job = _wait_job(job_id)
    assert job is not None
    assert job["status"] == "error"
    assert "有效中文语料" in job["error"]
