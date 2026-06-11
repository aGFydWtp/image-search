"""ReindexMigrator (scroll 変換 migrate モード) のユニットテスト。

旧コレクションから payload と image_semantic をそのままコピーし、
text_semantic (e5 passage) と bm25 のみ新規計算する決定論的変換を検証する
(Req 3.1, 3.2, 3.5)。VLM・LM Studio・Firebase に依存しない。
"""

from unittest.mock import MagicMock

import pytest
from qdrant_client.models import SparseVector as QdrantSparseVector

from services.ingestion.migrator import (
    MigrationPreconditionError,
    ReindexMigrator,
)
from shared.sparse.bm25 import SparseVector


def _make_record(
    record_id: int = 1234,
    caption: str = "A calm sunset over the sea",
    payload_extra: dict | None = None,
):
    """旧コレクションの scroll レコード (Record 相当) を作る。"""
    payload = {
        "artwork_id": "art-001",
        "title": "Sunset",
        "caption": caption,
        "mood_tags": ["calm"],
        "motif_tags": ["sky", "sea"],
        "style_tags": ["impressionism"],
        "subject_tags": ["landscape"],
        "color_tags": ["orange"],
        "brightness_score": 0.7,
    }
    if payload_extra:
        payload.update(payload_extra)
    record = MagicMock()
    record.id = record_id
    record.payload = payload
    record.vector = {
        "image_semantic": [0.1] * 1152,
        "text_semantic": [0.2] * 1152,  # 旧 SigLIP2 ベクトル (コピーしない)
    }
    return record


def _make_migrator(
    client: MagicMock | None = None,
    *,
    source: str = "artworks_v1",
    batch_size: int = 100,
):
    client = client if client is not None else MagicMock()
    embedding = MagicMock()
    embedding.embed_text_e5.return_value = [0.3] * 1024
    bm25 = MagicMock()
    bm25.embed_doc.return_value = SparseVector(indices=[7, 8], values=[1.0, 2.0])
    migrator = ReindexMigrator(
        client=client,
        embedding_client=embedding,
        bm25_encoder=bm25,
        source_collection=source,
        batch_size=batch_size,
    )
    return migrator, client, embedding, bm25


def _scroll_single_page(client: MagicMock, records: list) -> None:
    client.scroll.return_value = (records, None)


class TestPopulate:
    """populate(target) の scroll 変換。"""

    def test_copies_payload_verbatim(self) -> None:
        """payload はそのままコピーする (Req 3.5 / コピー不変性)。"""
        migrator, client, _, _ = _make_migrator()
        record = _make_record()
        _scroll_single_page(client, [record])

        results = list(migrator.populate("artworks_v2"))

        assert results == [True]
        point = client.upsert.call_args.kwargs["points"][0]
        assert point.payload == record.payload

    def test_copies_image_semantic_vector_verbatim(self) -> None:
        """image_semantic は再計算せずコピーする (Req 3.5)。"""
        migrator, client, _, _ = _make_migrator()
        record = _make_record()
        _scroll_single_page(client, [record])

        list(migrator.populate("artworks_v2"))

        point = client.upsert.call_args.kwargs["points"][0]
        assert point.vector["image_semantic"] == [0.1] * 1152

    def test_preserves_point_id_for_idempotency(self) -> None:
        """point_id は旧レコードのまま (決定論的 ID、再実行で重複しない)。"""
        migrator, client, _, _ = _make_migrator()
        record = _make_record(record_id=987654)
        _scroll_single_page(client, [record])

        list(migrator.populate("artworks_v2"))

        point = client.upsert.call_args.kwargs["points"][0]
        assert point.id == 987654

    def test_text_semantic_recomputed_from_caption_with_e5_passage(self) -> None:
        """text_semantic は payload.caption の e5 (passage) で新規計算する (Req 1.1, 1.2)。"""
        migrator, client, embedding, _ = _make_migrator()
        record = _make_record(caption="A misty forest")
        _scroll_single_page(client, [record])

        list(migrator.populate("artworks_v2"))

        embedding.embed_text_e5.assert_called_once_with("A misty forest", kind="passage")
        point = client.upsert.call_args.kwargs["points"][0]
        assert point.vector["text_semantic"] == [0.3] * 1024

    def test_bm25_computed_from_caption_and_payload_tags(self) -> None:
        """bm25 はキャプション + payload の正規化タグから生成する (Req 2.1)。"""
        migrator, client, _, bm25 = _make_migrator()
        record = _make_record()
        _scroll_single_page(client, [record])

        list(migrator.populate("artworks_v2"))

        call = bm25.embed_doc.call_args
        assert call.kwargs["caption"] == "A calm sunset over the sea"
        tags = call.kwargs["tags"]
        for expected in ("calm", "sky", "sea", "impressionism", "landscape", "orange"):
            assert expected in tags
        point = client.upsert.call_args.kwargs["points"][0]
        assert point.vector["bm25"] == QdrantSparseVector(
            indices=[7, 8], values=[1.0, 2.0]
        )

    def test_upserts_into_target_collection(self) -> None:
        migrator, client, _, _ = _make_migrator()
        _scroll_single_page(client, [_make_record()])

        list(migrator.populate("artworks_v2"))

        assert client.upsert.call_args.kwargs["collection_name"] == "artworks_v2"

    def test_scrolls_source_with_vectors(self) -> None:
        migrator, client, _, _ = _make_migrator(source="artworks_v1")
        _scroll_single_page(client, [])

        list(migrator.populate("artworks_v2"))

        scroll_kwargs = client.scroll.call_args.kwargs
        assert scroll_kwargs["collection_name"] == "artworks_v1"
        assert scroll_kwargs["with_vectors"] is True
        assert scroll_kwargs["with_payload"] is True

    def test_paginates_until_offset_none(self) -> None:
        migrator, client, _, _ = _make_migrator(batch_size=2)
        page1 = [_make_record(1), _make_record(2)]
        page2 = [_make_record(3)]
        client.scroll.side_effect = [(page1, "next-offset"), (page2, None)]

        results = list(migrator.populate("artworks_v2"))

        assert results == [True, True, True]
        assert client.scroll.call_count == 2
        assert client.upsert.call_count == 3

    def test_record_failure_yields_false_and_continues(self) -> None:
        """1 件の失敗は False を返して残りを継続する。"""
        migrator, client, embedding, _ = _make_migrator()
        records = [_make_record(1), _make_record(2)]
        _scroll_single_page(client, records)
        embedding.embed_text_e5.side_effect = [Exception("e5 error"), [0.3] * 1024]

        results = list(migrator.populate("artworks_v2"))

        assert results == [False, True]
        assert client.upsert.call_count == 1

    def test_empty_bm25_sparse_omitted_from_vector_dict(self) -> None:
        """空 sparse は bm25 named vector として載せない。"""
        migrator, client, _, bm25 = _make_migrator()
        bm25.embed_doc.return_value = SparseVector(indices=[], values=[])
        _scroll_single_page(client, [_make_record()])

        list(migrator.populate("artworks_v2"))

        point = client.upsert.call_args.kwargs["points"][0]
        assert "bm25" not in point.vector


class TestCheckPreconditions:
    """起動時チェック: 旧コレクション存在 + 埋め込みサービス稼働。"""

    def test_passes_when_source_exists_and_embedding_alive(self) -> None:
        migrator, client, embedding, _ = _make_migrator()
        client.collection_exists.return_value = True
        client.count.return_value = MagicMock(count=100)

        migrator.check_preconditions()  # raises しない

        embedding.embed_text_e5.assert_called_once()

    def test_raises_when_source_collection_missing(self) -> None:
        migrator, client, _, _ = _make_migrator(source="artworks_gone")
        client.collection_exists.return_value = False

        with pytest.raises(MigrationPreconditionError, match="artworks_gone"):
            migrator.check_preconditions()

    def test_raises_when_embedding_service_down(self) -> None:
        migrator, client, embedding, _ = _make_migrator()
        client.collection_exists.return_value = True
        client.count.return_value = MagicMock(count=100)
        embedding.embed_text_e5.side_effect = Exception("connect refused")

        with pytest.raises(MigrationPreconditionError, match="embedding"):
            migrator.check_preconditions()
