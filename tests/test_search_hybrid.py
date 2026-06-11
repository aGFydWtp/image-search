"""SearchApp の hybrid モード (3 系統融合) と劣化制御のテスト。

- search_mode による分岐: legacy = 現行経路を完全維持 / hybrid = 3 系統
- text 系統のクエリソース設定 (raw | rewritten)
- 系統単位の劣化制御: 書き換え失敗 → bm25 除外 / e5 失敗 → 残 2 系統 / 全滅 → 5xx
(Req 2.2, 2.3, 4.1, 4.2, 4.3, 4.6)
"""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from shared.clients.embedding import EmbeddingError
from shared.models.search import ParsedQuery, QueryBoosts, QueryFilters, SearchResultItem
from shared.qdrant.repository import SearchResult
from shared.sparse.bm25 import SparseVector


def _make_search_result(artwork_id: str = "art-001", score: float = 0.9) -> SearchResult:
    return SearchResult(
        artwork_id=artwork_id,
        title="Test Art",
        artist_name="Artist",
        thumbnail_url="https://example.com/thumb.jpg",
        score=score,
        payload={"motif_tags": ["sky"], "color_tags": ["blue"], "brightness_score": 0.7},
    )


def _make_ranked_item(artwork_id: str = "art-001") -> SearchResultItem:
    return SearchResultItem(
        artwork_id=artwork_id,
        title="Test Art",
        artist_name="Artist",
        thumbnail_url="https://example.com/thumb.jpg",
        score=0.85,
        match_reasons=["雰囲気が近い"],
    )


def _make_settings(
    search_mode: str = "hybrid",
    text_branch_query_source: str = "raw",
) -> MagicMock:
    settings = MagicMock()
    settings.search_mode = search_mode
    settings.text_branch_query_source = text_branch_query_source
    return settings


def _mock_deps(
    *,
    search_mode: str = "hybrid",
    text_branch_query_source: str = "raw",
    rewrite_result: str | None = "A calm artwork with a blue sky.",
):
    """hybrid 検索の依存一式をモックする。"""
    query_parser = MagicMock()
    query_parser.parse.return_value = ParsedQuery(
        semantic_query="calm atmosphere",
        filters=QueryFilters(motif_tags=["sky"], color_tags=["blue"]),
        boosts=QueryBoosts(brightness_min=None),
    )

    query_rewriter = MagicMock()
    query_rewriter.rewrite.return_value = rewrite_result

    embedding_client = MagicMock()
    embedding_client.embed_text.return_value = [0.1] * 1152
    embedding_client.embed_text_e5.return_value = [0.3] * 1024

    bm25_encoder = MagicMock()
    bm25_encoder.embed_query.return_value = SparseVector(indices=[5, 9], values=[1.0, 1.0])

    qdrant_repo = MagicMock()
    qdrant_repo.search_multi.return_value = [[_make_search_result()], [], []]

    reranker = MagicMock()
    reranker.rerank.return_value = [_make_ranked_item()]

    settings = _make_settings(search_mode, text_branch_query_source)

    return {
        "query_parser": query_parser,
        "query_rewriter": query_rewriter,
        "embedding_client": embedding_client,
        "bm25_encoder": bm25_encoder,
        "qdrant_repo": qdrant_repo,
        "reranker": reranker,
        "settings": settings,
    }


@contextmanager
def _patched(deps: dict):
    with (
        patch("services.search.app._query_parser", deps["query_parser"]),
        patch("services.search.app._query_rewriter", deps["query_rewriter"]),
        patch("services.search.app._embedding_client", deps["embedding_client"]),
        patch("services.search.app._bm25_encoder", deps["bm25_encoder"]),
        patch("services.search.app._qdrant_repo", deps["qdrant_repo"]),
        patch("services.search.app._reranker", deps["reranker"]),
        patch("services.search.app._settings", deps["settings"]),
    ):
        yield


def _post_search(deps: dict, query: str = "やさしい夕焼け") -> object:
    with _patched(deps):
        from services.search.app import app

        client = TestClient(app, raise_server_exceptions=False)
        return client.post("/api/artworks/search", json={"query": query})


class TestHybridBranchConstruction:
    """hybrid モードの 3 系統構築 (Req 4.1, 2.2)。"""

    def test_three_branches_in_order(self) -> None:
        """書き換え成功時: text_semantic / image_semantic / bm25 の 3 系統。"""
        deps = _mock_deps()

        response = _post_search(deps)

        assert response.status_code == 200
        queries = deps["qdrant_repo"].search_multi.call_args.kwargs["queries"]
        assert list(queries.keys()) == ["text_semantic", "image_semantic", "bm25"]

    def test_text_branch_uses_e5_with_raw_query_by_default(self) -> None:
        """text 系統は既定で raw (元の日本語クエリ) の e5 query 埋め込み。"""
        deps = _mock_deps(text_branch_query_source="raw")

        _post_search(deps, query="やさしい夕焼け")

        deps["embedding_client"].embed_text_e5.assert_called_once_with(
            "やさしい夕焼け", kind="query"
        )

    def test_text_branch_uses_rewritten_when_configured(self) -> None:
        """text_branch_query_source=rewritten では書き換え英語を e5 に渡す。"""
        deps = _mock_deps(text_branch_query_source="rewritten")

        _post_search(deps)

        deps["embedding_client"].embed_text_e5.assert_called_once_with(
            "A calm artwork with a blue sky.", kind="query"
        )

    def test_image_branch_uses_siglip_with_rewritten_query(self) -> None:
        """image_semantic は書き換え成功時は英語クエリの SigLIP2 埋め込み (Phase 1 どおり)。"""
        deps = _mock_deps()

        _post_search(deps)

        deps["embedding_client"].embed_text.assert_called_once_with(
            "A calm artwork with a blue sky."
        )

    def test_bm25_branch_uses_rewritten_english_query(self) -> None:
        """bm25 のクエリは書き換え後英語クエリのみ (Req 2.2)。"""
        deps = _mock_deps()

        _post_search(deps)

        deps["bm25_encoder"].embed_query.assert_called_once_with(
            "A calm artwork with a blue sky."
        )
        queries = deps["qdrant_repo"].search_multi.call_args.kwargs["queries"]
        assert queries["bm25"] == SparseVector(indices=[5, 9], values=[1.0, 1.0])

    def test_bm25_only_candidate_score_is_normalized_before_rerank(self) -> None:
        """BM25 の生スコアを Reranker の [0,1] 前提へ持ち込まない。"""
        deps = _mock_deps()
        deps["qdrant_repo"].search_multi.return_value = [
            [],
            [],
            [_make_search_result("bm25-only", score=20.0)],
        ]

        response = _post_search(deps)

        assert response.status_code == 200
        candidates = deps["reranker"].rerank.call_args.args[0]
        assert candidates[0].artwork_id == "bm25-only"
        assert candidates[0].score == pytest.approx(20.0 / 30.0)

    def test_legacy_mode_does_not_call_e5_or_bm25(self) -> None:
        """legacy モードでは現行経路を完全維持 (e5/bm25 を呼ばない)。"""
        deps = _mock_deps(search_mode="legacy")
        deps["qdrant_repo"].search_multi.return_value = [[_make_search_result()], []]

        response = _post_search(deps)

        assert response.status_code == 200
        deps["embedding_client"].embed_text_e5.assert_not_called()
        deps["bm25_encoder"].embed_query.assert_not_called()
        queries = deps["qdrant_repo"].search_multi.call_args.kwargs["queries"]
        assert list(queries.keys()) == ["text_semantic", "image_semantic"]


class TestHybridDegradation:
    """系統単位の劣化制御 (Req 2.3, 4.3)。"""

    def test_rewrite_failure_excludes_bm25_and_continues(self) -> None:
        """書き換え失敗時: bm25 を除外し dense 2 系統で継続する。"""
        deps = _mock_deps(rewrite_result=None)
        deps["qdrant_repo"].search_multi.return_value = [[_make_search_result()], []]

        response = _post_search(deps)

        assert response.status_code == 200
        deps["bm25_encoder"].embed_query.assert_not_called()
        queries = deps["qdrant_repo"].search_multi.call_args.kwargs["queries"]
        assert list(queries.keys()) == ["text_semantic", "image_semantic"]

    def test_rewrite_failure_image_branch_uses_original_semantic_query(self) -> None:
        """書き換え失敗時: image_semantic は元クエリ由来 semantic_query で埋め込む。"""
        deps = _mock_deps(rewrite_result=None)
        deps["qdrant_repo"].search_multi.return_value = [[_make_search_result()], []]

        _post_search(deps)

        deps["embedding_client"].embed_text.assert_called_once_with("calm atmosphere")

    def test_e5_failure_continues_with_remaining_branches(self) -> None:
        """e5 失敗時: text_semantic を除外し image_semantic + bm25 で継続する。"""
        deps = _mock_deps()
        deps["embedding_client"].embed_text_e5.side_effect = EmbeddingError("e5 down")
        deps["qdrant_repo"].search_multi.return_value = [[_make_search_result()], []]

        response = _post_search(deps)

        assert response.status_code == 200
        queries = deps["qdrant_repo"].search_multi.call_args.kwargs["queries"]
        assert list(queries.keys()) == ["image_semantic", "bm25"]

    def test_siglip_failure_continues_with_remaining_branches(self) -> None:
        """SigLIP2 失敗時: image_semantic を除外し text_semantic + bm25 で継続する。"""
        deps = _mock_deps()
        deps["embedding_client"].embed_text.side_effect = EmbeddingError("siglip down")
        deps["qdrant_repo"].search_multi.return_value = [[_make_search_result()], []]

        response = _post_search(deps)

        assert response.status_code == 200
        queries = deps["qdrant_repo"].search_multi.call_args.kwargs["queries"]
        assert list(queries.keys()) == ["text_semantic", "bm25"]

    def test_all_branches_failed_returns_503(self) -> None:
        """全系統失敗時のみ 5xx (Req 4.3)。"""
        deps = _mock_deps(rewrite_result=None)  # bm25 は最初から除外
        deps["embedding_client"].embed_text_e5.side_effect = EmbeddingError("e5 down")
        deps["embedding_client"].embed_text.side_effect = EmbeddingError("siglip down")

        response = _post_search(deps)

        assert response.status_code == 503

    def test_empty_bm25_sparse_is_excluded(self) -> None:
        """空 sparse (トークンなし) の bm25 系統は除外する。"""
        deps = _mock_deps()
        deps["bm25_encoder"].embed_query.return_value = SparseVector(indices=[], values=[])
        deps["qdrant_repo"].search_multi.return_value = [[_make_search_result()], []]

        response = _post_search(deps)

        assert response.status_code == 200
        queries = deps["qdrant_repo"].search_multi.call_args.kwargs["queries"]
        assert "bm25" not in queries


class TestHybridExistingBehavior:
    """prefilter・0 件フォールバック・既存応答契約の維持 (Req 4.2, 4.6)。"""

    def test_zero_hit_fallback_reuses_same_branch_dict(self) -> None:
        """フォールバック再検索も同じ系統構成で実行する。"""
        deps = _mock_deps()
        deps["qdrant_repo"].search_multi.side_effect = [
            [[], [], []],
            [[_make_search_result()], [], []],
        ]

        response = _post_search(deps)

        assert response.status_code == 200
        assert deps["qdrant_repo"].search_multi.call_count == 2
        first = deps["qdrant_repo"].search_multi.call_args_list[0]
        second = deps["qdrant_repo"].search_multi.call_args_list[1]
        assert first.kwargs["queries"] == second.kwargs["queries"]
        assert first.kwargs["filters"] is not None
        assert second.kwargs["filters"] is None

    def test_response_schema_unchanged(self) -> None:
        """検索 API の外部契約 (parsed_query / items / match_reasons) は不変。"""
        deps = _mock_deps()

        response = _post_search(deps)

        data = response.json()
        assert set(data.keys()) == {"parsed_query", "items"}
        assert "match_reasons" in data["items"][0]
