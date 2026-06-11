"""SearchService と POST /api/artworks/search エンドポイントのテスト。

検索フロー: クエリ分解 → LLM 書き換え (任意) → 埋め込み → 2 系統融合検索
(text_semantic / image_semantic + RRF) → リランキング。
"""

from contextlib import contextmanager
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from shared.models.search import ParsedQuery, QueryBoosts, QueryFilters, SearchResultItem
from shared.qdrant.repository import SearchResult


def _make_search_result(artwork_id: str = "art-001", score: float = 0.9) -> SearchResult:
    return SearchResult(
        artwork_id=artwork_id,
        title="Test Art",
        artist_name="Artist",
        thumbnail_url="https://example.com/thumb.jpg",
        score=score,
        payload={"motif_tags": ["sky"], "color_tags": ["blue"], "brightness_score": 0.7},
    )


def _make_ranked_item(artwork_id: str = "art-001", score: float = 0.85) -> SearchResultItem:
    return SearchResultItem(
        artwork_id=artwork_id,
        title="Test Art",
        artist_name="Artist",
        thumbnail_url="https://example.com/thumb.jpg",
        score=score,
        match_reasons=["雰囲気が近い"],
    )


def _mock_deps():
    """SearchService依存をモック。"""
    query_parser = MagicMock()
    query_parser.parse.return_value = ParsedQuery(
        semantic_query="calm atmosphere",
        filters=QueryFilters(motif_tags=["sky"], color_tags=["blue"]),
        boosts=QueryBoosts(brightness_min=None),
    )

    query_rewriter = MagicMock()
    query_rewriter.rewrite.return_value = "A calm artwork with a blue sky. calm, sky, blue"

    embedding_client = MagicMock()
    embedding_client.embed_text.return_value = [0.1] * 1152

    qdrant_repo = MagicMock()
    # 2 系統 (text_semantic / image_semantic) の系統別結果
    qdrant_repo.search_multi.return_value = [[_make_search_result()], []]

    reranker = MagicMock()
    reranker.rerank.return_value = [_make_ranked_item()]

    return query_parser, query_rewriter, embedding_client, qdrant_repo, reranker


@contextmanager
def _patched(deps):
    """5 依存 (parser / rewriter / embedding / qdrant / reranker) を一括パッチ。

    _settings は None に固定し legacy 経路を強制する (他テストの lifespan 実行で
    残留した設定や .env の SEARCH_MODE に影響されないため)。
    """
    query_parser, query_rewriter, embedding_client, qdrant_repo, reranker = deps
    with (
        patch("services.search.app._query_parser", query_parser),
        patch("services.search.app._query_rewriter", query_rewriter),
        patch("services.search.app._embedding_client", embedding_client),
        patch("services.search.app._qdrant_repo", qdrant_repo),
        patch("services.search.app._reranker", reranker),
        patch("services.search.app._settings", None),
    ):
        yield


class TestSearchEndpoint:
    """POST /api/artworks/search のテスト。"""

    def test_successful_search(self) -> None:
        deps = _mock_deps()

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "穏やかな青い空"})

        assert response.status_code == 200
        data = response.json()
        assert "parsed_query" in data
        assert "items" in data
        assert len(data["items"]) == 1
        assert data["items"][0]["artwork_id"] == "art-001"

    def test_returns_parsed_query(self) -> None:
        deps = _mock_deps()

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "calm scene"})

        data = response.json()
        assert data["parsed_query"]["semantic_query"] == "calm atmosphere"
        assert "sky" in data["parsed_query"]["filters"]["motif_tags"]

    def test_empty_query_returns_422(self) -> None:
        from services.search.app import app

        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/artworks/search", json={"query": ""})

        assert response.status_code == 422

    def test_missing_query_returns_422(self) -> None:
        from services.search.app import app

        client = TestClient(app, raise_server_exceptions=False)
        response = client.post("/api/artworks/search", json={})

        assert response.status_code == 422

    def test_custom_limit_expands_branch_fetch(self) -> None:
        """系統ごとの取得件数は limit の 2 倍 (融合での取りこぼし防止)。"""
        deps = _mock_deps()

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "test", "limit": 10})

        assert response.status_code == 200
        qdrant_repo = deps[3]
        qdrant_repo.search_multi.assert_called_once()
        call_kwargs = qdrant_repo.search_multi.call_args.kwargs
        assert call_kwargs["limit"] == 20

    def test_qdrant_connection_failure_returns_503(self) -> None:
        deps = _mock_deps()
        deps[3].search_multi.side_effect = Exception("Connection refused")

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "test"})

        assert response.status_code == 503


class TestSearchServiceLogic:
    """SearchService内部ロジックのテスト。"""

    def test_calls_pipeline_in_order(self) -> None:
        deps = _mock_deps()
        query_parser, query_rewriter, embedding_client, qdrant_repo, reranker = deps

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            client.post("/api/artworks/search", json={"query": "test"})

        query_parser.parse.assert_called_once_with("test")
        query_rewriter.rewrite.assert_called_once_with("test")
        embedding_client.embed_text.assert_called_once()
        qdrant_repo.search_multi.assert_called_once()
        reranker.rerank.assert_called_once()

    def test_searches_both_named_vectors(self) -> None:
        """text_semantic / image_semantic の 2 系統を一括検索する。"""
        deps = _mock_deps()
        qdrant_repo = deps[3]

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            client.post("/api/artworks/search", json={"query": "test"})

        call_kwargs = qdrant_repo.search_multi.call_args.kwargs
        assert list(call_kwargs["queries"].keys()) == [
            "text_semantic",
            "image_semantic",
        ]

    def test_passes_filters_to_qdrant(self) -> None:
        deps = _mock_deps()
        qdrant_repo = deps[3]

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            client.post("/api/artworks/search", json={"query": "test"})

        call_kwargs = qdrant_repo.search_multi.call_args.kwargs
        filters = call_kwargs["filters"]
        assert filters.motif_tags == ["sky"]
        assert filters.color_tags == ["blue"]

    def test_fusion_deduplicates_and_keeps_max_cosine(self) -> None:
        """両系統に同一作品が出た場合、リランカーへは 1 件 (コサイン max) で渡る。"""
        deps = _mock_deps()
        qdrant_repo, reranker = deps[3], deps[4]
        qdrant_repo.search_multi.return_value = [
            [_make_search_result("art-001", score=0.6)],
            [
                _make_search_result("art-001", score=0.9),
                _make_search_result("art-002", score=0.5),
            ],
        ]

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            client.post("/api/artworks/search", json={"query": "test"})

        candidates = reranker.rerank.call_args.args[0]
        ids = [c.artwork_id for c in candidates]
        assert ids[0] == "art-001"  # 両系統ヒットが RRF 上位
        assert len(ids) == len(set(ids)) == 2
        assert candidates[0].score == 0.9  # コサインは max を保持

    def test_falls_back_to_filterless_fusion_when_filter_yields_zero(self) -> None:
        """フィルタあり融合検索が0件のとき、フィルタなしの融合検索へフォールバックする。"""
        deps = _mock_deps()
        qdrant_repo = deps[3]
        # 1回目 (フィルタあり) = 全系統0件、2回目 (フィルタなし) = ヒット
        qdrant_repo.search_multi.side_effect = [
            [[], []],
            [[_make_search_result()], []],
        ]

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "夜の情景"})

        assert response.status_code == 200
        assert qdrant_repo.search_multi.call_count == 2
        first_call = qdrant_repo.search_multi.call_args_list[0]
        second_call = qdrant_repo.search_multi.call_args_list[1]
        assert first_call.kwargs["filters"] is not None
        assert second_call.kwargs["filters"] is None
        assert len(response.json()["items"]) == 1

    def test_no_fallback_when_filterless_search_yields_zero(self) -> None:
        """フィルタなし検索が0件でも再検索しない (フォールバック対象外)。"""
        deps = _mock_deps()
        query_parser, qdrant_repo, reranker = deps[0], deps[3], deps[4]
        query_parser.parse.return_value = ParsedQuery(
            semantic_query="abstract feeling",
            filters=QueryFilters(motif_tags=[], color_tags=[]),
            boosts=QueryBoosts(brightness_min=None),
        )
        qdrant_repo.search_multi.return_value = [[], []]
        reranker.rerank.return_value = []

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "abstract"})

        assert response.status_code == 200
        assert qdrant_repo.search_multi.call_count == 1


class TestQueryRewriteIntegration:
    """LLM 書き換えステップの統合挙動。"""

    def test_rewrite_success_embeds_rewritten_query(self) -> None:
        """書き換え成功時: 埋め込みに渡るクエリが書き換え後の英語クエリである。"""
        deps = _mock_deps()
        query_rewriter, embedding_client = deps[1], deps[2]
        query_rewriter.rewrite.return_value = "A misty mountain at dawn. mist, mountain"

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "霧の山"})

        assert response.status_code == 200
        embedding_client.embed_text.assert_called_once_with(
            "A misty mountain at dawn. mist, mountain"
        )

    def test_rewrite_success_exposed_in_parsed_query(self) -> None:
        """書き換え後クエリはレスポンスの parsed_query.rewritten_query に出る。"""
        deps = _mock_deps()
        deps[1].rewrite.return_value = "A misty mountain at dawn."

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "霧の山"})

        assert response.json()["parsed_query"]["rewritten_query"] == "A misty mountain at dawn."

    def test_rewrite_failure_continues_with_original_query(self) -> None:
        """書き換え失敗時 (None): 元クエリ由来の semantic_query で検索を継続し 200。"""
        deps = _mock_deps()
        query_rewriter, embedding_client = deps[1], deps[2]
        query_rewriter.rewrite.return_value = None

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "霧の山"})

        assert response.status_code == 200
        embedding_client.embed_text.assert_called_once_with("calm atmosphere")
        assert response.json()["parsed_query"]["rewritten_query"] is None

    def test_rewrite_disabled_continues_with_original_query(self) -> None:
        """書き換え無効時 (rewriter 未生成): 失敗時と同一の劣化パスに合流する。"""
        deps = _mock_deps()
        embedding_client = deps[2]
        deps_disabled = (deps[0], None, deps[2], deps[3], deps[4])

        with _patched(deps_disabled):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "霧の山"})

        assert response.status_code == 200
        embedding_client.embed_text.assert_called_once_with("calm atmosphere")
        assert response.json()["parsed_query"]["rewritten_query"] is None

    def test_reranker_receives_original_query_parse(self) -> None:
        """リランカーへは従来どおり元クエリ由来の分解結果のみを渡す。"""
        deps = _mock_deps()
        reranker = deps[4]
        deps[1].rewrite.return_value = "An english caption."

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            client.post("/api/artworks/search", json={"query": "霧の山"})

        parsed_arg = reranker.rerank.call_args.args[1]
        assert parsed_arg.semantic_query == "calm atmosphere"
        assert parsed_arg.filters.motif_tags == ["sky"]


class TestResponseBackwardCompatibility:
    """レスポンススキーマの後方互換 (既存フィールド不変・追加フィールドのみ)。"""

    def test_response_keeps_existing_fields_and_adds_rewritten_query(self) -> None:
        deps = _mock_deps()

        with _patched(deps):
            from services.search.app import app

            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/api/artworks/search", json={"query": "test"})

        data = response.json()
        assert set(data.keys()) == {"parsed_query", "items"}
        assert set(data["parsed_query"].keys()) == {
            "semantic_query",
            "filters",
            "boosts",
            "rewritten_query",
        }
        item = data["items"][0]
        assert set(item.keys()) == {
            "artwork_id",
            "title",
            "artist_name",
            "thumbnail_url",
            "score",
            "match_reasons",
        }
