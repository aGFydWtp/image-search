"""プロジェクト共通設定。環境変数から読み込む。"""

from typing import Any, Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """環境変数ベースのアプリケーション設定。"""

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "artworks_v1"
    qdrant_alias: str = "artworks_current"
    qdrant_api_key: SecretStr | None = None

    @field_validator("qdrant_api_key", mode="before")
    @classmethod
    def _empty_api_key_to_none(cls, value: Any) -> Any:
        """docker-compose から空文字で渡された API キーを None に正規化する。

        ``QDRANT_API_KEY: ${QDRANT_API_KEY:-}`` などの使い方で env が未設定のとき
        空文字になり、QdrantClient に空キー認証を投げてしまうのを避ける。
        """
        if value == "":
            return None
        return value

    # LM Studio (Qwen2.5-VL)
    lm_studio_url: str = "http://localhost:1234"
    # 空文字なら model 未指定 (LM Studio の既定/JITに委ねる従来動作)。
    # 複数モデルロード時に決定論的にするには明示する。
    lm_studio_model: str = ""

    # クエリ書き換え (LLM、LM Studio 互換 API)
    rewrite_enabled: bool = True
    # 空文字なら lm_studio_model を流用する。
    rewrite_model: str = ""
    rewrite_timeout_s: float = 5.0

    # SigLIP2 Embedding Service
    embedding_service_url: str = "http://localhost:8100"

    # Firebase
    firebase_credentials_path: str = ""
    firebase_storage_bucket: str = ""
    firebase_storage_prefix: str = ""

    # Vector dimensions (image_semantic = SigLIP2 専用。text_semantic は text_vector_dim)
    vector_dim: int = 1152

    # テキスト埋め込み (text_semantic、multilingual-e5)
    text_embedding_model_id: str = "intfloat/multilingual-e5-large"
    text_vector_dim: int = 1024
    text_query_prefix: str = "query: "
    text_doc_prefix: str = "passage: "

    # BM25 sparse (字句一致チャネル)
    bm25_model_id: str = "Qdrant/bm25"

    # 検索モード (legacy: 現行 2 系統 / hybrid: 3 系統)。ロールバック手段を兼ねる
    search_mode: Literal["legacy", "hybrid"] = "legacy"
    # text_semantic 系統のクエリソース (オフライン比較で raw が最良のため既定 raw)
    text_branch_query_source: Literal["raw", "rewritten"] = "raw"

    # リランカー重み (既定値は現行定数と同値)
    rerank_w_vector: float = 0.65
    rerank_w_motif: float = 0.15
    rerank_w_color: float = 0.10
    rerank_w_brightness: float = 0.05
    rerank_w_freeform: float = 0.05

    # Reindex / ValidationGate
    reindex_validation_ratio: float = 0.9
    reindex_sample_queries_path: str = "config/reindex_samples.json"

    # Logging
    log_format: Literal["json", "text"] = "json"
    log_level: Literal[
        "DEBUG", "INFO", "NOTICE", "WARNING", "ERROR", "CRITICAL"
    ] = "INFO"
    service_name: str = "image-search"
    env_name: str = "local"

    # extra="ignore": FIREBASE_STORAGE_EMULATOR_HOST / GOOGLE_CLOUD_PROJECT など
    # Settings のフィールドではない環境変数 (os.environ 経由で別途読まれる) が存在しても
    # 起動を妨げないようにする。
    model_config = {"env_file": ".env", "env_prefix": "", "extra": "ignore"}
