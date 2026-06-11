"""SigLIP2埋め込みサービス FastAPIアプリケーション。"""

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_encoder: Any = None
_e5_encoder: Any = None
# kind → プレフィックス。lifespan で Settings から上書きする (Req 1.5)。
# プレフィックスはサービス側で付与し、呼び出し側は知らない (構成一致の契約化、Req 1.6)。
_e5_prefixes: dict[str, str] = {"query": "query: ", "passage": "passage: "}


def _get_encoder():
    """グローバルエンコーダインスタンスを返す。テストでモック差し替え可能。"""
    return _encoder


def _set_encoder(encoder: Any) -> None:
    """エンコーダインスタンスを設定する。テストやlifespanから呼び出す。"""
    global _encoder
    _encoder = encoder


def _get_e5_encoder():
    """グローバルe5エンコーダインスタンスを返す。テストでモック差し替え可能。"""
    return _e5_encoder


def _set_e5_encoder(encoder: Any) -> None:
    """e5エンコーダインスタンスを設定する。テストやlifespanから呼び出す。"""
    global _e5_encoder
    _e5_encoder = encoder


def _set_e5_prefixes(query_prefix: str, doc_prefix: str) -> None:
    """kind 別プレフィックスを設定する。lifespan で Settings から注入する。"""
    _e5_prefixes["query"] = query_prefix
    _e5_prefixes["passage"] = doc_prefix


@asynccontextmanager
async def lifespan(app: FastAPI):
    """アプリ起動時に SigLIP2 と e5 の両モデルをロード・ウォームアップする。"""
    from services.embedding.e5_encoder import E5Encoder
    from services.embedding.encoder import SigLIP2Encoder
    from shared.config import Settings

    settings = Settings()

    encoder = SigLIP2Encoder()
    encoder.warmup()
    _set_encoder(encoder)

    e5_encoder = E5Encoder(model_id=settings.text_embedding_model_id)
    e5_encoder.warmup()
    _set_e5_encoder(e5_encoder)
    _set_e5_prefixes(settings.text_query_prefix, settings.text_doc_prefix)

    logger.info("Embedding service ready")
    yield
    _set_encoder(None)
    _set_e5_encoder(None)


app = FastAPI(title="SigLIP2 Embedding Service", version="0.1.0", lifespan=lifespan)


class TextRequest(BaseModel):
    """POST /embed/text のリクエストボディ。"""

    text: str = Field(min_length=1)


class EmbeddingResponse(BaseModel):
    """埋め込みベクトルのレスポンス。"""

    vector: list[float]


@app.get("/health")
def health() -> dict:
    encoder = _get_encoder()
    return {
        "status": "ok",
        "model": "siglip2-so400m-patch14-384",
        "vector_dim": encoder.vector_dim if encoder else 0,
    }


@app.post("/embed/image", response_model=EmbeddingResponse)
async def embed_image(request: Request) -> EmbeddingResponse:
    """画像バイナリから埋め込みベクトルを生成する。"""
    body = await request.body()
    if not body:
        raise HTTPException(status_code=422, detail="Empty image body")

    encoder = _get_encoder()
    if encoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    vector = encoder.encode_image(body)
    return EmbeddingResponse(vector=vector)


@app.post("/embed/text", response_model=EmbeddingResponse)
def embed_text(req: TextRequest) -> EmbeddingResponse:
    """テキストから埋め込みベクトルを生成する。"""
    encoder = _get_encoder()
    if encoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    vector = encoder.encode_text(req.text)
    return EmbeddingResponse(vector=vector)


class E5TextRequest(BaseModel):
    """POST /embed/text/e5 のリクエストボディ。"""

    text: str = Field(min_length=1)
    kind: str


class E5EmbeddingResponse(BaseModel):
    """e5 埋め込みベクトルのレスポンス。"""

    model_config = {"protected_namespaces": ()}

    vector: list[float]
    model: str


@app.post("/embed/text/e5", response_model=E5EmbeddingResponse)
def embed_text_e5(req: E5TextRequest) -> E5EmbeddingResponse:
    """e5 でテキスト埋め込みを生成する。kind に応じたプレフィックスをサービス側で付与する。"""
    prefix = _e5_prefixes.get(req.kind)
    if prefix is None:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid kind '{req.kind}': must be 'query' or 'passage'",
        )

    encoder = _get_e5_encoder()
    if encoder is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    vector = encoder.encode(prefix + req.text)
    return E5EmbeddingResponse(vector=vector, model=encoder.model_id)
