"""RRF 融合与证据截断的纯函数测试（不依赖数据库和模型）。"""

from retrieval_utils import RRF_K, clip_excerpt, fuse_rrf_rows


def test_rrf_merges_same_id_from_both_paths():
    dense = [
        {"id": 10, "excerpt": "甲片段", "distance": 0.2},
        {"id": 20, "excerpt": "乙片段", "distance": 0.4},
    ]
    sparse = [
        {"id": 20, "excerpt": "乙片段", "rank": 0.9},
        {"id": 30, "excerpt": "丙片段", "rank": 0.8},
    ]

    fused = fuse_rrf_rows(dense, sparse, rrf_k=RRF_K)
    by_id = {item["id"]: item for item in fused}

    assert set(by_id) == {10, 20, 30}
    # 20 同时命中两路：分数相加、两路排名都保留，并排到第一
    assert by_id[20]["dense_rank"] == 2
    assert by_id[20]["sparse_rank"] == 1
    assert abs(by_id[20]["rrf_score"] - (1 / 62 + 1 / 61)) < 1e-12
    assert fused[0]["id"] == 20
    assert by_id[20]["chunk_id"] == "style:20"
    assert by_id[10]["sparse_rank"] is None
    assert by_id[30]["dense_rank"] is None
    assert by_id[30]["chunk_id"] == "style:30"


def test_rrf_keeps_different_ids_with_same_text():
    dense = [{"id": 1, "excerpt": "相同文本", "distance": 0.1}]
    sparse = [{"id": 2, "excerpt": "相同文本", "rank": 0.5}]

    fused = fuse_rrf_rows(dense, sparse)

    assert len(fused) == 2
    assert {item["chunk_id"] for item in fused} == {"style:1", "style:2"}


def test_rrf_empty_inputs_and_rank_order():
    assert fuse_rrf_rows([], []) == []

    fused = fuse_rrf_rows(
        [{"id": 1, "excerpt": "a"}, {"id": 2, "excerpt": "b"}],
        [{"id": 3, "excerpt": "c"}],
    )
    # 1 和 3 都是一路第 1 名，分数相同；同分时稠密路优先，因此顺序是 1、3、2
    assert [item["id"] for item in fused] == [1, 3, 2]
    assert [item["dense_rank"] for item in fused] == [1, None, 2]
    assert [item["sparse_rank"] for item in fused] == [None, 1, None]


def test_clip_excerpt_limits_length_and_removes_newlines():
    assert clip_excerpt("短片段\n换行") == "短片段换行"

    long_text = "字" * 400
    clipped = clip_excerpt(long_text)
    assert clipped.endswith("…")
    assert len(clipped) == 301
    assert clip_excerpt(long_text, limit=100).endswith("…")
    assert len(clip_excerpt(long_text, limit=100)) == 101
