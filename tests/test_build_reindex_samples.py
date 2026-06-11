"""scripts/build_reindex_samples.py (ValidationGate サンプル再生成) のテスト。

新スキーマ用サンプル (e5 1024 次元の text_semantic + bm25 sparse) で
reindex_samples.json を schema v2 として再生成する (Req 3.3)。
"""

import json
from unittest.mock import MagicMock

from scripts.build_reindex_samples import build_samples, write_samples
from shared.qdrant.sample_queries import SampleQuery
from shared.sparse.bm25 import SparseVector


def _make_embedding_client(dim: int = 1024) -> MagicMock:
    client = MagicMock()
    client.embed_text_e5.return_value = [0.25] * dim
    return client


def _make_bm25_encoder() -> MagicMock:
    encoder = MagicMock()
    encoder.embed_query.return_value = SparseVector(indices=[3, 14], values=[1.0, 1.0])
    return encoder


def _queries() -> list[SampleQuery]:
    return [
        SampleQuery(label="mood_calm", text="やさしい雰囲気の風景"),
        SampleQuery(label="color_green_gold", text="緑と金が入っている作品"),
    ]


class TestBuildSamples:
    """build_samples() の生成内容。"""

    def test_returns_schema_v2_with_model_id(self) -> None:
        result = build_samples(
            _queries(),
            embedding_client=_make_embedding_client(),
            bm25_encoder=_make_bm25_encoder(),
            model_id="intfloat/multilingual-e5-large",
        )

        assert result["version"] == 2
        assert result["model"] == "intfloat/multilingual-e5-large"
        assert len(result["samples"]) == 2

    def test_each_sample_keeps_label_and_text(self) -> None:
        result = build_samples(
            _queries(),
            embedding_client=_make_embedding_client(),
            bm25_encoder=_make_bm25_encoder(),
            model_id="m",
        )

        assert result["samples"][0]["label"] == "mood_calm"
        assert result["samples"][0]["text"] == "やさしい雰囲気の風景"

    def test_text_semantic_is_e5_query_embedding(self) -> None:
        """text_semantic サンプルは e5 (kind=query) の 1024 次元ベクトル。"""
        embedding = _make_embedding_client()
        result = build_samples(
            _queries(),
            embedding_client=embedding,
            bm25_encoder=_make_bm25_encoder(),
            model_id="m",
        )

        embedding.embed_text_e5.assert_any_call("やさしい雰囲気の風景", kind="query")
        assert len(result["samples"][0]["text_semantic"]) == 1024

    def test_bm25_sample_included_as_indices_values(self) -> None:
        result = build_samples(
            _queries(),
            embedding_client=_make_embedding_client(),
            bm25_encoder=_make_bm25_encoder(),
            model_id="m",
        )

        assert result["samples"][0]["bm25"] == {
            "indices": [3, 14],
            "values": [1.0, 1.0],
        }

    def test_empty_bm25_sparse_is_omitted(self) -> None:
        """空 sparse (トークンなし) の場合は bm25 キーを含めない (任意追加)。"""
        bm25 = _make_bm25_encoder()
        bm25.embed_query.return_value = SparseVector(indices=[], values=[])
        result = build_samples(
            _queries(),
            embedding_client=_make_embedding_client(),
            bm25_encoder=bm25,
            model_id="m",
        )

        assert "bm25" not in result["samples"][0]


class TestWriteSamplesAndGateCompatibility:
    """生成ファイルが ValidationGate のサンプル検証経路で実行可能な形式であること。"""

    def test_written_file_is_loadable_by_migrate_sample_loader(self, tmp_path) -> None:
        """migrate CLI の _load_sample_vectors_migrate で読める (Req 3.3)。"""
        from services.ingestion.reindex import _load_sample_vectors_migrate

        output = tmp_path / "reindex_samples.json"
        data = build_samples(
            _queries(),
            embedding_client=_make_embedding_client(),
            bm25_encoder=_make_bm25_encoder(),
            model_id="m",
        )
        write_samples(data, output)

        settings = MagicMock()
        settings.reindex_sample_queries_path = str(output)
        vectors = _load_sample_vectors_migrate(settings)

        assert len(vectors) == 2
        assert all(len(v) == 1024 for v in vectors)

    def test_loaded_vectors_run_through_validation_gate(self, tmp_path) -> None:
        """読み込んだベクトルで ValidationGate のサンプル検証が実行できる。"""
        from services.ingestion.reindex import _load_sample_vectors_migrate
        from shared.qdrant.validation import ValidationGate

        output = tmp_path / "reindex_samples.json"
        write_samples(
            build_samples(
                _queries(),
                embedding_client=_make_embedding_client(),
                bm25_encoder=_make_bm25_encoder(),
                model_id="m",
            ),
            output,
        )
        settings = MagicMock()
        settings.reindex_sample_queries_path = str(output)
        vectors = _load_sample_vectors_migrate(settings)

        qdrant_client = MagicMock()
        qdrant_client.count.return_value = MagicMock(count=10)
        gate = ValidationGate(client=qdrant_client)
        report = gate.validate(old=None, new="artworks_v2", sample_queries=vectors)

        assert report.passed is True
        assert qdrant_client.query_points.call_count == 2

    def test_written_file_is_valid_json_with_v2_schema(self, tmp_path) -> None:
        output = tmp_path / "reindex_samples.json"
        write_samples(
            build_samples(
                _queries(),
                embedding_client=_make_embedding_client(),
                bm25_encoder=_make_bm25_encoder(),
                model_id="m",
            ),
            output,
        )

        raw = json.loads(output.read_text(encoding="utf-8"))
        assert raw["version"] == 2
        assert {"label", "text", "text_semantic", "bm25"} <= set(
            raw["samples"][0].keys()
        )
