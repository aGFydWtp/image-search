"""Search Service FastAPIアプリケーション。"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from services.search.fusion import fuse_rrf
from shared.models.ingestion import IndexRequest, IndexResponse
from shared.models.search import SearchRequest, SearchResponse
from shared.qdrant.repository import SearchFilters

logger = logging.getLogger(__name__)

# 融合検索の系統 (named vectors)。同一クエリ埋め込みで両系統を検索し RRF 統合する。
_SEARCH_BRANCHES = ["text_semantic", "image_semantic"]
# 系統ごとの取得件数 = limit * この倍率 (融合での取りこぼし防止)。
_BRANCH_FETCH_MULTIPLIER = 2

# 依存注入用のグローバル（lifespan or テストで設定）
_query_parser = None
_query_rewriter = None
_embedding_client = None
_qdrant_repo = None
_resolver = None
_reranker = None
_ingestion_service = None
_index_http_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """アプリ起動時に全依存を初期化する。"""
    global _query_parser, _query_rewriter, _embedding_client, _qdrant_repo, _resolver
    global _reranker, _ingestion_service, _index_http_client

    from services.ingestion.color_extractor import ColorExtractor
    from services.ingestion.image_preprocessor import ImagePreprocessor
    from services.ingestion.pipeline import IngestionService
    from services.search.query_parser import QueryParser
    from services.search.query_rewriter import QueryRewriter
    from services.search.reranker import Reranker
    from shared.clients.embedding import EmbeddingClient
    from shared.clients.vlm import VLMClient
    from shared.config import Settings
    from shared.logging import configure_logging
    from shared.qdrant import factory
    from shared.taxonomy.mapper import TaxonomyMapper

    settings = Settings()
    configure_logging(settings)

    # Qdrant: ファクトリで client + resolver + repository をまとめて構築
    _, _resolver, _qdrant_repo = factory.build_repository(settings)
    _qdrant_repo.ensure_collection(settings.qdrant_collection)

    # Req 1.2: エイリアスが未定義なら起動失敗。
    # 運用者は `reindex init-alias` で先にエイリアスを作成する必要がある。
    if not _resolver.exists():
        logger.critical(
            "alias not defined in Qdrant; aborting startup",
            extra={
                "event": "search.alias.unresolved",
                "alias": _resolver.alias_name,
            },
        )
        raise RuntimeError(
            f"alias '{_resolver.alias_name}' is not defined in Qdrant. "
            "Bootstrap it via `python -m services.ingestion.reindex init-alias` "
            "before starting the search service."
        )

    # Clients
    _embedding_client = EmbeddingClient(settings=settings)
    vlm_client = VLMClient(settings=settings)

    # Search
    _query_parser = QueryParser()
    _reranker = Reranker()
    # LLM 書き換えはオプショナル依存: 無効時は生成せず、書き換え失敗時と
    # 同一の劣化パス (元クエリで融合検索) に合流する。/readyz には関与しない。
    if settings.rewrite_enabled:
        _query_rewriter = QueryRewriter(settings=settings)

    # Ingestion (for /internal/artworks/index)
    _ingestion_service = IngestionService(
        vlm_client=vlm_client,
        embedding_client=_embedding_client,
        qdrant_repo=_qdrant_repo,
        preprocessor=ImagePreprocessor(),
        color_extractor=ColorExtractor(),
        taxonomy_mapper=TaxonomyMapper(),
    )
    _index_http_client = httpx.Client(timeout=30.0)

    logger.info("Search Service initialized")
    yield

    # Cleanup
    _index_http_client.close()
    _embedding_client.close()
    vlm_client.close()
    if _query_rewriter is not None:
        _query_rewriter.close()
    logger.info("Search Service shutdown")


app = FastAPI(title="Image Search API", version="0.1.0", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """Liveness プローブ: プロセス生存のみを返す (依存不問)。"""
    return {"status": "ok"}


def _readyz_payload() -> dict[str, object]:
    """/readyz 応答の本体。依存が揃っていない場合は 503 を送出する。"""
    if _resolver is None or _qdrant_repo is None:
        raise HTTPException(status_code=503, detail="Not ready")
    try:
        collection = _resolver.resolve()
        points_count = _qdrant_repo.count()
    except Exception as exc:
        logger.error(
            "readiness check failed",
            extra={
                "event": "search.readiness.failed",
                "alias": _resolver.alias_name,
                "error_type": type(exc).__name__,
            },
        )
        raise HTTPException(status_code=503, detail="Not ready") from exc
    return {
        "alias": _resolver.alias_name,
        "collection": collection,
        "points_count": points_count,
    }


@app.get("/readyz")
def readyz() -> dict[str, object]:
    """Readiness プローブ: エイリアス解決 + コレクション件数取得に成功したとき 200。"""
    return _readyz_payload()


@app.get("/health")
def health() -> dict[str, object]:
    """後方互換: 既存の /health は /readyz と同じ応答を返す。"""
    return _readyz_payload()


@app.post("/api/artworks/search", response_model=SearchResponse)
def search_artworks(req: SearchRequest) -> SearchResponse:
    """自然言語クエリでアートワークを検索する。"""
    if _query_parser is None or _embedding_client is None or _qdrant_repo is None or _reranker is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # 1. クエリ分解
    parsed = _query_parser.parse(req.query)

    # 2. LLM クエリ書き換え (オプショナル依存)。
    #    無効時 (rewriter 未生成) と失敗時 (None) は同一の劣化パスに合流し、
    #    元クエリ由来の semantic_query で検索を継続する (Req 1.3, 5.1, 5.3)。
    rewritten = _query_rewriter.rewrite(req.query) if _query_rewriter is not None else None
    if rewritten:
        parsed.rewritten_query = rewritten
    embed_query = rewritten if rewritten else parsed.semantic_query

    # 3. テキスト埋め込み生成 (1 本を両系統で共用)
    try:
        query_vector = _embedding_client.embed_text(embed_query)
    except Exception as e:
        logger.error("Embedding service error: %s", e)
        raise HTTPException(status_code=503, detail="Embedding service unavailable") from e

    # 4. Qdrant prefilter + 2 系統融合検索 (text_semantic / image_semantic + RRF)
    filters = SearchFilters(
        motif_tags=parsed.filters.motif_tags,
        color_tags=parsed.filters.color_tags,
    )

    has_filters = bool(filters.motif_tags or filters.color_tags)
    fetch_limit = max(req.limit, _BRANCH_FETCH_MULTIPLIER * req.limit)
    fallback_used = False
    try:
        branches = _qdrant_repo.search_multi(
            query_vector=query_vector,
            using=_SEARCH_BRANCHES,
            filters=filters if has_filters else None,
            limit=fetch_limit,
        )
        candidates = fuse_rrf(branches, limit=req.limit)
        # 抽出タグがインデックスに存在しない場合 (例: night タグ付き作品ゼロ)、
        # MatchAny フィルタが全件除外して 0 件になる。その際はフィルタを外して
        # フィルタなしの融合検索にフォールバックする (1 回のみ)。
        if has_filters and not candidates:
            logger.info(
                "Filter yielded 0 results, falling back to filterless fusion search: %s",
                filters,
            )
            branches = _qdrant_repo.search_multi(
                query_vector=query_vector,
                using=_SEARCH_BRANCHES,
                filters=None,
                limit=fetch_limit,
            )
            candidates = fuse_rrf(branches, limit=req.limit)
            fallback_used = True
    except Exception as e:
        logger.error("Qdrant search error: %s", e)
        raise HTTPException(status_code=503, detail="Vector database unavailable") from e

    logger.info(
        "fusion search completed",
        extra={
            "event": "fusion_search",
            "branch_hits": {
                name: len(branch) for name, branch in zip(_SEARCH_BRANCHES, branches)
            },
            "fused_count": len(candidates),
            "fallback_used": fallback_used,
            "rewrite_applied": rewritten is not None,
        },
    )

    # 5. リランキング (元クエリ由来の分解結果のみを使用。書き換えクエリは関与しない)
    items = _reranker.rerank(candidates, parsed)

    return SearchResponse(parsed_query=parsed, items=items)


@app.post("/internal/artworks/index", response_model=IndexResponse)
def index_artwork(req: IndexRequest) -> IndexResponse:
    """個別アートワークをインジェスションパイプラインに投入する。"""
    if _ingestion_service is None or _qdrant_repo is None or _index_http_client is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    # 1. 既存チェック（created/updated判定用）
    already_exists = _qdrant_repo.exists(req.artwork_id)

    # 2. 画像ダウンロード
    try:
        response = _index_http_client.get(str(req.image_url))
        response.raise_for_status()
        image_bytes = response.content
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        if status == 404:
            raise HTTPException(status_code=404, detail=f"Image not found: {req.image_url}") from e
        raise HTTPException(status_code=502, detail=f"Image download failed: {e}") from e
    except httpx.ConnectError as e:
        raise HTTPException(status_code=502, detail=f"Image download failed: {e}") from e

    # 3. インジェスションパイプライン実行
    success = _ingestion_service.process_artwork(
        artwork_id=req.artwork_id,
        image_bytes=image_bytes,
        image_url=str(req.image_url),
        title=req.title,
        artist_name=req.artist_name,
    )

    if not success:
        raise HTTPException(status_code=500, detail="Ingestion pipeline failed")

    return IndexResponse(
        artwork_id=req.artwork_id,
        status="updated" if already_exists else "created",
    )


# 静的ファイル配信（APIルートの後に配置し、ルート優先順位を確保）
_static_dir = Path(__file__).resolve().parent / "static"
if _static_dir.is_dir():
    app.mount("/", StaticFiles(directory=_static_dir, html=True), name="static")
else:
    logger.warning("Static files directory not found: %s — UI will not be served", _static_dir)
