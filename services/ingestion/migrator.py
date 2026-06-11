"""ReindexMigrator: 旧コレクションを scroll し新スキーマへ決定論的に変換投入する。

- payload と image_semantic ベクトルは**そのままコピー** (Req 3.5)
- text_semantic は payload.caption の e5 (passage) 埋め込みで新規計算 (Req 1.1, 1.2)
- bm25 はキャプション + 正規化タグの sparse 化で新規計算 (Req 2.1)

VLM・LM Studio・Firebase に依存しないため、キャプションの非決定性を持ち込まず
再実行可能 (point_id は旧レコードを維持するため冪等)。既存 ReindexOrchestrator の
populate コールバックとして実行する。
"""

from __future__ import annotations

import logging
from typing import Iterable

from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from qdrant_client.models import SparseVector as QdrantSparseVector

from shared.clients.embedding import EmbeddingClient
from shared.sparse.bm25 import Bm25Encoder

logger = logging.getLogger(__name__)

# bm25 文書テキストに結合する正規化タグの payload フィールド
_TAG_FIELDS = ("mood_tags", "motif_tags", "style_tags", "subject_tags", "color_tags")


class MigrationPreconditionError(RuntimeError):
    """migrate モードの起動時チェック (旧コレクション存在・埋め込みサービス稼働) に失敗した。"""


class ReindexMigrator:
    """旧→新コレクションの scroll 変換 populate 実装。"""

    def __init__(
        self,
        *,
        client: QdrantClient,
        embedding_client: EmbeddingClient,
        bm25_encoder: Bm25Encoder,
        source_collection: str,
        batch_size: int = 100,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._client = client
        self._embedding = embedding_client
        self._bm25 = bm25_encoder
        self._source = source_collection
        self._batch_size = batch_size

    def check_preconditions(self) -> None:
        """旧コレクションの存在と埋め込みサービスの稼働を確認する。

        Raises:
            MigrationPreconditionError: いずれかのチェックに失敗した場合。
        """
        if not self._client.collection_exists(collection_name=self._source):
            raise MigrationPreconditionError(
                f"source collection '{self._source}' does not exist"
            )
        count = self._client.count(collection_name=self._source, exact=True).count
        try:
            self._embedding.embed_text_e5("preflight check", kind="query")
        except Exception as exc:
            raise MigrationPreconditionError(
                f"embedding service is not available: {exc}"
            ) from exc
        logger.info(
            "migrate preconditions passed",
            extra={
                "event": "reindex.migrate.preconditions_passed",
                "source": self._source,
                "source_count": count,
            },
        )

    def populate(self, target: str) -> Iterable[bool]:
        """旧コレクションを scroll し、変換して ``target`` へ upsert する。

        ReindexOrchestrator の populate コールバック契約に従い、
        レコードごとの成否を bool で yield する。
        """
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=self._source,
                limit=self._batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for record in records:
                yield self._migrate_record(record, target)
            if offset is None:
                break

    def _migrate_record(self, record, target: str) -> bool:
        """1 レコードを新スキーマへ変換して upsert する。"""
        try:
            payload = record.payload
            caption = payload.get("caption", "")

            # text_semantic: e5 (passage) で新規計算
            text_vector = self._embedding.embed_text_e5(caption, kind="passage")

            # bm25: キャプション + 正規化タグ
            tags = [tag for field in _TAG_FIELDS for tag in payload.get(field, [])]
            sparse = self._bm25.embed_doc(caption=caption, tags=tags)

            vector = {
                # image_semantic は旧コレクションからコピー (Req 3.5)
                "image_semantic": record.vector["image_semantic"],
                "text_semantic": text_vector,
            }
            if sparse.indices:
                vector["bm25"] = QdrantSparseVector(
                    indices=sparse.indices, values=sparse.values
                )

            self._client.upsert(
                collection_name=target,
                points=[
                    # point_id は旧レコードを維持 (決定論的 ID、再実行で重複しない)
                    PointStruct(id=record.id, vector=vector, payload=payload)
                ],
            )
            return True
        except Exception as exc:
            logger.error(
                "failed to migrate record",
                extra={
                    "event": "reindex.migrate.record_failed",
                    "source": self._source,
                    "target": target,
                    "record_id": getattr(record, "id", None),
                    "error_type": type(exc).__name__,
                },
            )
            return False
