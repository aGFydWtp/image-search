"""fuse_rrf (RRF 融合純関数) のユニットテスト。"""

import copy

import pytest

from services.search.fusion import fuse_rrf
from shared.qdrant.repository import SearchResult


def _result(artwork_id: str, score: float) -> SearchResult:
    return SearchResult(
        artwork_id=artwork_id,
        title=f"Title {artwork_id}",
        artist_name="Artist",
        thumbnail_url=f"https://example.com/{artwork_id}.jpg",
        score=score,
        payload={"artwork_id": artwork_id},
    )


class TestFuseRrfRanking:
    """RRF スコア (Σ 1/(k+rank)) による統合ランキング。"""

    def test_both_branches_hit_ranks_first(self) -> None:
        """両系統に出現する作品は単系統のみの作品より上位になる。"""
        text_branch = [_result("a", 0.9), _result("b", 0.8)]
        image_branch = [_result("b", 0.7), _result("c", 0.6)]

        fused = fuse_rrf([text_branch, image_branch], limit=10)

        assert [r.artwork_id for r in fused][0] == "b"
        assert {r.artwork_id for r in fused} == {"a", "b", "c"}

    def test_single_branch_preserves_order(self) -> None:
        branch = [_result("a", 0.9), _result("b", 0.8), _result("c", 0.7)]

        fused = fuse_rrf([branch], limit=10)

        assert [r.artwork_id for r in fused] == ["a", "b", "c"]

    def test_no_duplicates_in_output(self) -> None:
        text_branch = [_result("a", 0.9), _result("b", 0.8)]
        image_branch = [_result("a", 0.85), _result("b", 0.75)]

        fused = fuse_rrf([text_branch, image_branch], limit=10)

        ids = [r.artwork_id for r in fused]
        assert len(ids) == len(set(ids)) == 2

    def test_supports_n_branches(self) -> None:
        """N 系統対応 (将来の系統追加に備える)。"""
        b1 = [_result("a", 0.9)]
        b2 = [_result("b", 0.8)]
        b3 = [_result("a", 0.7)]

        fused = fuse_rrf([b1, b2, b3], limit=10)

        assert fused[0].artwork_id == "a"
        assert len(fused) == 2


class TestFuseRrfCosineScore:
    """score フィールドは Reranker 互換の [0,1] スコアを保持する。"""

    def test_duplicate_keeps_max_cosine(self) -> None:
        text_branch = [_result("a", 0.6)]
        image_branch = [_result("a", 0.9)]

        fused = fuse_rrf([text_branch, image_branch], limit=10)

        assert len(fused) == 1
        assert fused[0].score == 0.9

    def test_max_cosine_regardless_of_branch_order(self) -> None:
        text_branch = [_result("a", 0.9)]
        image_branch = [_result("a", 0.6)]

        fused = fuse_rrf([text_branch, image_branch], limit=10)

        assert fused[0].score == 0.9

    def test_scores_stay_in_cosine_range(self) -> None:
        """RRF スコア (~1/60) で score を上書きしない。"""
        text_branch = [_result("a", 0.9), _result("b", 0.8)]
        image_branch = [_result("b", 0.7)]

        fused = fuse_rrf([text_branch, image_branch], limit=10)

        for r in fused:
            assert 0.0 <= r.score <= 1.0

    def test_bm25_score_does_not_override_dense_cosine(self) -> None:
        text_branch = [_result("a", 0.72)]
        bm25_branch = [_result("a", 18.0)]

        fused = fuse_rrf(
            [text_branch, bm25_branch],
            limit=10,
            branch_names=["text_semantic", "bm25"],
        )

        assert len(fused) == 1
        assert fused[0].score == 0.72

    def test_bm25_only_score_is_normalized(self) -> None:
        bm25_branch = [_result("a", 20.0)]

        fused = fuse_rrf([bm25_branch], limit=10, branch_names=["bm25"])

        assert len(fused) == 1
        assert fused[0].score == pytest.approx(20.0 / 30.0)

    def test_branch_names_omitted_keeps_legacy_dense_behavior(self) -> None:
        branch = [_result("a", 2.0)]

        fused = fuse_rrf([branch], limit=10)

        assert fused[0].score == 2.0


class TestFuseRrfEdgeCases:
    def test_empty_branches(self) -> None:
        assert fuse_rrf([[], []], limit=10) == []

    def test_no_branches(self) -> None:
        assert fuse_rrf([], limit=10) == []

    def test_one_empty_one_populated(self) -> None:
        branch = [_result("a", 0.9)]

        fused = fuse_rrf([branch, []], limit=10)

        assert [r.artwork_id for r in fused] == ["a"]

    def test_limit_truncation(self) -> None:
        branch = [_result(f"art-{i}", 0.9 - i * 0.01) for i in range(10)]

        fused = fuse_rrf([branch], limit=3)

        assert len(fused) == 3
        assert [r.artwork_id for r in fused] == ["art-0", "art-1", "art-2"]

    def test_does_not_mutate_input(self) -> None:
        text_branch = [_result("a", 0.6), _result("b", 0.8)]
        image_branch = [_result("a", 0.9)]
        snapshot = copy.deepcopy([text_branch, image_branch])

        fuse_rrf([text_branch, image_branch], limit=10)

        assert [[(r.artwork_id, r.score) for r in b] for b in [text_branch, image_branch]] == [
            [(r.artwork_id, r.score) for r in b] for b in snapshot
        ]

    def test_normalizing_bm25_only_does_not_mutate_input(self) -> None:
        bm25_branch = [_result("a", 20.0)]

        fuse_rrf([bm25_branch], limit=10, branch_names=["bm25"])

        assert bm25_branch[0].score == 20.0
