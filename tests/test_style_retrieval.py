"""文风优先检索的纯逻辑与引擎接线测试。"""

import threading
import time

import numpy as np

import engine as engine_module
import style_retrieval
from retrieval_utils import is_system_panel
from style_retrieval import (
    SCENE_ACTION,
    SCENE_DIALOGUE,
    SCENE_NARRATION,
    allocate_style_quotas,
    build_style_card_prompt,
    build_style_profile,
    describe_style_profile,
    detect_scene,
    score_style_candidates,
    select_style_candidates,
    select_style_exemplars,
    shingle_hashes,
    text_features,
)


def test_is_system_panel():
    assert is_system_panel("【张三，十八岁，欢迎来到示例世界。】")
    assert is_system_panel("【姓名：张三】\n【年龄：十八岁（固定）】")
    assert is_system_panel("【是否接受任务？】\n选项一：接受\n选项二：拒绝")
    assert is_system_panel("任务：击败山贼\n奖励：铜钱十文")
    assert not is_system_panel("他低头看了看腿上的铁盒，把它抱紧了一点。")
    assert not is_system_panel("【叮】的一声，他脑子里响起提示音，随后继续往前走。")
    from retrieval_utils import has_system_panel_line

    assert has_system_panel_line("【叮！任务发布】\n张三愣了一下，随后继续往前走。")
    assert not has_system_panel_line("他低头看了看腿上的铁盒，把它抱紧了一点。")


def test_engine_skips_system_panel_paragraph(monkeypatch):
    monkeypatch.setattr(engine_module, "db_get_style_embeddings", lambda _style: {})
    eng = object.__new__(engine_module.PolishingEngine)
    eng._data_lock = threading.RLock()
    eng.library_records = []
    eng._excerpt_vector_cache = {}
    eng._style_profile_cache = {}
    eng._style_card_cache = {}
    args = (0, "【阶段：第一阶段·初入期】", "", "示例风格", None, "", False, None, "normal", None, "medium", 0.7, "master_writer", "")
    result = eng.process_single_paragraph(args)
    assert result["skipped_system_panel"] is True
    assert result["polished"] == "【阶段：第一阶段·初入期】"
    assert result["reference_ids"] == []


def test_detect_scene_types():
    assert detect_scene("“你今天怎么又迟到了？”她笑着问。") == SCENE_DIALOGUE
    assert detect_scene("两人一言不合动起手来，刀光剑影，打斗十分激烈，周围的人都吓得四散奔逃。") == SCENE_ACTION
    assert detect_scene("夜色慢慢沉下来，远处的山影一层叠着一层，河面泛着细碎的光。") == SCENE_NARRATION


def test_build_style_profile_and_description():
    texts = [
        "“你今天怎么又迟到了？”她笑着问，“路上又遇到什么好玩的事了吗？”",
        "“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生，笑死我了。”他摆摆手。",
        "“你这人怎么这么幽默？”她忍不住笑出声，眼睛都弯了起来。",
    ]
    profile = build_style_profile(texts)
    assert profile["dialogue_ratio"] > 0.2
    description = describe_style_profile(profile)
    assert "文风特征" in description
    assert "对话" in description


def _entry(entry_id, text, vector, source="书A"):
    features = text_features(text)
    return {
        "id": entry_id,
        "text": text,
        "source": source,
        "vector": np.array(vector, dtype="float32"),
        "features": features,
        "scene": detect_scene(text, features),
        "shingles": shingle_hashes(text),
    }


def test_score_style_candidates_prefers_style_and_penalizes_copying():
    style_texts = [
        "“你今天怎么又迟到了？”她笑着问，“路上又遇到什么好玩的事了吗？”",
        "“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生，笑死我了。”他摆摆手。",
        "“你这人怎么这么幽默？”她忍不住笑出声，眼睛都弯了起来。",
    ]
    profile = build_style_profile(style_texts)
    query = "“你怎么才来？”她问。"
    entries = [
        _entry(1, style_texts[1], [1.0, 0.0], "书A"),
        _entry(2, "夜色慢慢沉下来，远处的山影一层叠着一层，河面泛着细碎的光。", [0.9, 0.4], "书B"),
        _entry(3, query + "后面跟着一段叙述。", [1.0, 0.0], "书C"),
    ]
    scored = score_style_candidates(
        query,
        entries,
        np.array([1.0, 0.0], dtype="float32"),
        profile,
    )
    by_id = {item["id"]: item for item in scored}
    assert by_id[1]["score"] > by_id[2]["score"]
    assert by_id[1]["score"] > by_id[3]["score"]
    assert by_id[3]["copy_overlap"] > 0


def test_score_style_candidates_penalizes_shared_entities(monkeypatch):
    monkeypatch.setattr(
        style_retrieval,
        "extract_entities",
        lambda text: {"张三"} if "张三" in text else set(),
    )
    profile = build_style_profile(["“张三，你来了。”她笑着说。"])
    entries = [
        _entry(1, "“张三，你来了。”她笑着说。", [1.0, 0.0], "书A"),
        _entry(2, "“李四，你来了。”她笑着说。", [1.0, 0.0], "书B"),
    ]
    scored = score_style_candidates(
        "“张三，你怎么才来？”她问。",
        entries,
        np.array([1.0, 0.0], dtype="float32"),
        profile,
    )
    by_id = {item["id"]: item for item in scored}
    assert by_id[1]["entity_overlap"] == 1
    assert by_id[2]["entity_overlap"] == 0
    assert by_id[1]["score"] < by_id[2]["score"]


def test_score_style_candidates_prefilters_large_library_and_keeps_exact_scene():
    dialogue = "“你今天怎么又迟到了？”她笑着问，“路上又遇到什么好玩的事了吗？”"
    profile = build_style_profile([dialogue])
    query = "“你怎么才来？”她问。"
    entries = []
    vectors = []
    for index in range(300):
        text = f"夜色慢慢沉下来，远处的山影一层叠着一层，河面泛着细碎的光，第{index}段。"
        entries.append(_entry(index + 1, text, [1.0, 0.0], "书A"))
        vectors.append([1.0, 0.0])
    entries.append(_entry(999, "“我刚到楼下，路上堵车了。”她解释道。", [0.0, 1.0], "书B"))
    vectors.append([0.0, 1.0])

    scored = score_style_candidates(
        query,
        entries,
        np.array([1.0, 0.0], dtype="float32"),
        profile,
        vectors=np.asarray(vectors, dtype="float32"),
        prefilter_limit=10,
    )
    by_id = {item["id"]: item for item in scored}
    assert len(scored) < len(entries)
    assert 999 in by_id
    assert by_id[999]["scene"] == SCENE_DIALOGUE


def test_select_style_candidates_prefers_scene_and_limits_book_bias():
    def candidate(entry_id, text, score, scene, source, copy_overlap=0.0):
        return {
            "id": entry_id,
            "text": text,
            "score": score,
            "style_fit": score,
            "scene": scene,
            "source": source,
            "copy_overlap": copy_overlap,
            "shingles": shingle_hashes(text),
        }

    scored = [
        candidate(1, "“你今天怎么又迟到了？”她笑着问。", 0.7, SCENE_NARRATION, "书B"),
        candidate(2, "“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生。”他摆摆手。", 0.6, SCENE_DIALOGUE, "书A"),
        candidate(3, "“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生。”他摆摆手。", 0.9, SCENE_DIALOGUE, "书C"),
        candidate(4, "“你这人怎么这么幽默？”她忍不住笑出声。", 0.5, SCENE_DIALOGUE, "书A"),
    ]
    selected = select_style_candidates(scored, k=2, source_scene=SCENE_DIALOGUE, diversify=True)
    assert len(selected) == 2
    assert selected[0]["id"] == 3
    assert selected[1]["id"] == 4

    book_bias = [
        candidate(20, "“第一段完全不同的对话内容。”甲说。", 0.9, SCENE_DIALOGUE, "书A"),
        candidate(21, "“第二段也完全不同的对话内容。”乙说。", 0.8, SCENE_DIALOGUE, "书A"),
        candidate(22, "“第三段同样不同的对话内容。”丙说。", 0.7, SCENE_DIALOGUE, "书B"),
    ]
    selected_bias = select_style_candidates(book_bias, k=2, source_scene=SCENE_DIALOGUE)
    assert [item["id"] for item in selected_bias] == [20, 22]

    copy_risk = [
        candidate(10, "“今天天气真不错，我们出去走走吧。”他笑着说。", 0.95, SCENE_DIALOGUE, "书A", 0.8),
        candidate(11, "“你吃饭了吗？”她问。", 0.4, SCENE_DIALOGUE, "书B"),
    ]
    selected_copy = select_style_candidates(copy_risk, k=1, source_scene=SCENE_DIALOGUE)
    assert selected_copy[0]["id"] == 11


def test_select_style_candidates_query_seed_diversifies_near_top():
    def candidate(entry_id, score):
        text = f"“第{entry_id}段完全不同的日常对话内容。”甲说。"
        return {
            "id": entry_id,
            "text": text,
            "score": score,
            "style_fit": score,
            "scene": SCENE_DIALOGUE,
            "source": f"书{entry_id}",
            "copy_overlap": 0.0,
            "shingles": shingle_hashes(text),
        }

    scored = [candidate(index, 0.9 - index * 0.002) for index in range(10)]
    picked_sets = set()
    for query in ("第一段测试", "第二段测试", "第三段测试", "第四段测试", "第五段测试"):
        selected = select_style_candidates(
            scored,
            k=2,
            source_scene=SCENE_DIALOGUE,
            diversify=True,
            query=query,
        )
        picked_sets.add(tuple(item["id"] for item in selected))
    assert len(picked_sets) > 1


def test_allocate_style_quotas():
    quotas = allocate_style_quotas({"A": 0.7, "B": 0.2, "C": 0.1}, 5)
    assert sum(quotas.values()) == 5
    assert all(value >= 1 for value in quotas.values())

    quotas = allocate_style_quotas({"A": 0.8, "B": 0.2}, 5)
    assert quotas == {"A": 4, "B": 1}

    quotas = allocate_style_quotas({"A": 0.5, "B": 0.5}, 5)
    assert sorted(quotas.values()) == [2, 3]


def _fake_encode(_model, texts, batch_size=50, normalize_embeddings=True):
    vectors = []
    for text in texts:
        if "“" in text:
            vector = np.array([1.0, 0.0], dtype="float32")
        else:
            vector = np.array([0.5, 0.866], dtype="float32")
        vectors.append(vector / np.linalg.norm(vector))
    return np.vstack(vectors).astype("float32")


def test_build_style_card_prompt_and_exemplars():
    texts = [
        "“你今天怎么又迟到了？”她笑着问，“路上又遇到什么好玩的事了吗？”",
        "“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生，笑死我了。”他摆摆手。",
        "“你这人怎么这么幽默？”她忍不住笑出声，眼睛都弯了起来。",
    ]
    profile = build_style_profile(texts)
    exemplars = select_style_exemplars([_entry(index, text, [1.0, 0.0]) for index, text in enumerate(texts)], np.array([1.0, 0.0], dtype="float32"), limit=2)
    assert len(exemplars) == 2
    prompt = build_style_card_prompt("示例风格", profile, exemplars)
    assert "示例风格" in prompt
    assert "文风特征" in prompt
    assert "不要总结剧情" in prompt
    assert exemplars[0][:20] in prompt
    # 结构化文风卡：7 个维度 + 原文证据 + 避免项 + 招牌手法，且不再压制风格修辞
    for marker in ("原文证据", "避免", "招牌手法", "用词", "句式", "语气", "叙事", "对话", "修辞", "节奏与排版"):
        assert marker in prompt
    assert "保持自然克制" not in prompt
    assert "不靠加戏" not in prompt
    assert "不要堆砌粗口" in prompt
    assert "风格性修辞" in prompt
    assert "550~800" in prompt
    assert "不要写出任何具体粗口词" in prompt


def test_select_style_candidates_returns_k_diverse_refs():
    def candidate(entry_id, score):
        text = f"“第{entry_id}段完全不同的日常对话内容。”甲说。"
        return {
            "id": entry_id,
            "text": text,
            "score": score,
            "style_fit": score,
            "scene": SCENE_DIALOGUE,
            "source": f"书{entry_id}",
            "copy_overlap": 0.0,
            "shingles": shingle_hashes(text),
        }

    scored = [candidate(index, 0.95 - index * 0.001) for index in range(30)]
    selected = select_style_candidates(
        scored, k=4, source_scene=SCENE_DIALOGUE, diversify=False, query="测试段落"
    )
    ids = [item["id"] for item in selected]
    assert len(ids) == 4
    assert len(set(ids)) == 4
    assert ids[0] == 0  # 最高分锚点固定保留


def test_engine_style_card_generates_once_and_caches(monkeypatch):
    saved = []
    monkeypatch.setattr(engine_module, "db_get_style_card", lambda _style: None)
    monkeypatch.setattr(engine_module, "db_save_style_card", lambda style, content, digest: saved.append((style, content, digest)))
    eng = object.__new__(engine_module.PolishingEngine)
    eng._data_lock = threading.RLock()
    eng._style_profile_cache = {
        "示例风格": {
            "entries": [_entry(1, "“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生，笑死我了。”他摆摆手。", [1.0, 0.0])],
            "centroid": np.array([1.0, 0.0], dtype="float32"),
            "features": build_style_profile(["“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生，笑死我了。”他摆摆手。"]),
            "source_hash": "hash-1",
        }
    }
    eng._style_card_cache = {}
    eng.api_key = "test-key"
    calls = {"count": 0}

    def fake_call(*args, **kwargs):
        calls["count"] += 1
        return "1. 多用短句和口语对白。\n2. 语气轻松，常带自嘲。"

    eng.call_deepseek = fake_call
    first = eng._get_style_card("示例风格")
    second = eng._get_style_card("示例风格")
    assert first == second
    assert "多用短句" in first
    assert calls["count"] == 1
    assert len(saved) == 1


def test_retrieve_novel_memory_prefers_entities_and_recency(monkeypatch):
    monkeypatch.setattr(engine_module, "extract_entities", lambda _text: {"张三"})
    monkeypatch.setattr(engine_module, "db_get_memory_record", lambda _mem_id: {"last_context": "上一章结尾"})
    candidates = [
        {"id": 1, "chapter_id": 1, "excerpt": "张三走进面馆，点了一碗牛肉面。", "distance": 0.2},
        {"id": 2, "chapter_id": 5, "excerpt": "面馆老板正在擦桌子，准备打烊。", "distance": 0.5},
        {"id": 3, "chapter_id": 5, "excerpt": "张三回到住处，想着今天发生的事情。", "distance": 0.8},
        {"id": 4, "chapter_id": 1, "excerpt": "今天天气很好，街道上人来人往。", "distance": 1.8},
    ]
    monkeypatch.setattr(
        engine_module,
        "db_memory_search_candidates",
        lambda *args, **kwargs: candidates,
    )

    class FakeEmbed:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0]], dtype="float32")

    eng = object.__new__(engine_module.PolishingEngine)
    eng.model_embed = FakeEmbed()
    payload = eng.retrieve_novel_memory("mem-demo", "张三今天去面馆吃饭，遇到了谁？", k=2)
    assert payload["last_context"] == "上一章结尾"
    assert len(payload["memories"]) == 2
    assert "张三" in payload["memories"][0]
    assert "张三" in payload["memories"][1]
    assert all(item["entity_hits"] >= 1 for item in payload["details"])


def test_retrieve_novel_memory_filters_irrelevant_without_entities(monkeypatch):
    monkeypatch.setattr(engine_module, "extract_entities", lambda _text: set())
    monkeypatch.setattr(engine_module, "db_get_memory_record", lambda _mem_id: {"last_context": ""})
    candidates = [
        {"id": 1, "chapter_id": 5, "excerpt": "面馆老板正在擦桌子，准备打烊。", "distance": 0.5},
        {"id": 2, "chapter_id": 1, "excerpt": "今天天气很好，街道上人来人往。", "distance": 1.9},
    ]
    monkeypatch.setattr(
        engine_module,
        "db_memory_search_candidates",
        lambda *args, **kwargs: candidates,
    )

    class FakeEmbed:
        def encode(self, texts, normalize_embeddings=True):
            return np.array([[1.0, 0.0]], dtype="float32")

    eng = object.__new__(engine_module.PolishingEngine)
    eng.model_embed = FakeEmbed()
    payload = eng.retrieve_novel_memory("mem-demo", "晚饭吃点什么好？", k=2)
    assert payload["memories"] == ["面馆老板正在擦桌子，准备打烊。"]


def test_engine_style_evidence_uses_style_profile(monkeypatch):
    monkeypatch.setattr(engine_module, "encode_texts_batched", _fake_encode)
    monkeypatch.setattr(engine_module, "db_get_style_embeddings", lambda _style: {})
    eng = object.__new__(engine_module.PolishingEngine)
    eng._data_lock = threading.RLock()
    eng.library_records = [
        {
            "id": 1,
            "excerpt": "“我跟你说，刚才那个卖糖葫芦的非要跟我聊人生，笑死我了。”他摆摆手。",
            "style_tag": "示例风格",
            "source_file": "示例来源.txt",
        },
        {
            "id": 2,
            "excerpt": "夜色慢慢沉下来，远处的山影一层叠着一层，河面泛着细碎的光。",
            "style_tag": "示例风格",
            "source_file": "另一本.txt",
        },
    ]
    eng._excerpt_vector_cache = {}
    eng._style_profile_cache = {}
    eng.model_embed = None

    items = eng._retrieve_style_evidence("“你怎么才来？”她问。", "示例风格", k=2, diversify=True)
    assert len(items) == 2
    assert items[0]["chunk_id"].startswith("style:")
    assert items[0]["scene"] == SCENE_DIALOGUE
    assert "style_fit" in items[0]
    assert "scene_match" in items[0]
    assert eng._retrieve_style_evidence("“你怎么才来？”她问。", "不存在的风格", k=2) == []


def test_portrait_sampling_is_bounded_and_deterministic():
    from library_manager import _sample_portrait_texts, extract_style_portrait

    texts = [f"第{i}段：" + "他笑了笑，觉得这事挺有意思。" * 10 for i in range(200)]
    sample = _sample_portrait_texts(texts, max_chars=2000)
    assert sample == _sample_portrait_texts(texts, max_chars=2000)
    assert len(sample) < len(texts)
    assert sum(len(text) for text in sample) <= 2000 + max(len(text) for text in texts)
    assert _sample_portrait_texts(texts[:2], max_chars=10**6) == texts[:2]

    portrait = extract_style_portrait(texts, "示例风格", max_chars=2000)
    assert portrait["source"] == "tfidf+textrank"
    assert isinstance(portrait["tags"], list)


def test_get_style_keywords_uses_db_cache_and_single_flight(monkeypatch):
    eng = object.__new__(engine_module.PolishingEngine)
    eng._data_lock = threading.RLock()
    eng._style_keywords_locks = {}
    eng._style_keywords_cache = {}
    eng.library_records = [
        {"id": 1, "excerpt": "张三醒来后觉得这事很离谱，忍不住吐槽了一句。", "style_tag": "示例风格"},
        {"id": 2, "excerpt": "他一边啃着馒头一边吐槽，周围的人都看傻了。", "style_tag": "示例风格"},
    ]
    calls = {"extract": 0, "saved": 0}
    store = {}

    def fake_extract(texts, style, llm_summarize=None):
        calls["extract"] += 1
        time.sleep(0.05)
        return {"tags": ["觉醒", "吐槽", "馒头"]}

    def fake_get(style):
        return store.get(style)

    def fake_save(style, keywords, source_hash):
        calls["saved"] += 1
        store[style] = {"style_tag": style, "keywords": list(keywords), "source_hash": source_hash}

    monkeypatch.setattr(engine_module, "extract_style_portrait", fake_extract)
    monkeypatch.setattr(engine_module, "db_get_style_keywords", fake_get)
    monkeypatch.setattr(engine_module, "db_save_style_keywords", fake_save)

    results = []
    threads = [
        threading.Thread(target=lambda: results.append(eng.get_style_keywords("示例风格", top_n=2)))
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [["觉醒", "吐槽"]] * 3
    assert calls["extract"] == 1
    assert calls["saved"] == 1

    # 新实例模拟 worker 重启：命中数据库缓存，不再重新分词
    eng2 = object.__new__(engine_module.PolishingEngine)
    eng2._data_lock = threading.RLock()
    eng2._style_keywords_locks = {}
    eng2._style_keywords_cache = {}
    eng2.library_records = eng.library_records
    assert eng2.get_style_keywords("示例风格", top_n=2) == ["觉醒", "吐槽"]
    assert calls["extract"] == 1
