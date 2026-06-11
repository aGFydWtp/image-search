"""Bm25Encoder (shared/sparse/bm25.py) のユニットテスト。

fastembed `Qdrant/bm25` による文書/クエリの sparse 化を検証する。
IDF はコレクション側 modifier に委譲するため、エンコーダはステートレス
(コーパス状態を持たない) であることが契約 (Req 2.1, 2.2, 2.4)。
"""

import pytest

from shared.sparse.bm25 import Bm25Encoder, SparseVector


@pytest.fixture(scope="module")
def encoder() -> Bm25Encoder:
    """モジュールスコープで 1 度だけロードする (モデル初期化コスト削減)。"""
    return Bm25Encoder(model_id="Qdrant/bm25")


class TestSparseVector:
    """SparseVector データクラスの契約。"""

    def test_frozen_dataclass(self) -> None:
        vec = SparseVector(indices=[1, 2], values=[0.5, 0.3])
        with pytest.raises(Exception):
            vec.indices = []  # type: ignore[misc]

    def test_holds_indices_and_values(self) -> None:
        vec = SparseVector(indices=[10], values=[1.5])
        assert vec.indices == [10]
        assert vec.values == [1.5]


class TestEmbedDoc:
    """文書側: キャプション + 正規化タグの結合テキストを sparse 化する。"""

    def test_returns_sparse_vector(self, encoder: Bm25Encoder) -> None:
        result = encoder.embed_doc(
            caption="A calm sunset over the ocean",
            tags=["sky", "sea"],
        )
        assert isinstance(result, SparseVector)
        assert len(result.indices) > 0
        assert len(result.indices) == len(result.values)

    def test_indices_are_ints_and_values_are_floats(self, encoder: Bm25Encoder) -> None:
        result = encoder.embed_doc(caption="green forest", tags=[])
        assert all(isinstance(i, int) for i in result.indices)
        assert all(isinstance(v, float) for v in result.values)

    def test_deterministic_same_input_same_output(self, encoder: Bm25Encoder) -> None:
        """同一入力 → 同一出力 (決定論)。"""
        a = encoder.embed_doc(caption="A calm sunset", tags=["sky"])
        b = encoder.embed_doc(caption="A calm sunset", tags=["sky"])
        assert a == b

    def test_tags_contribute_to_sparse_vector(self, encoder: Bm25Encoder) -> None:
        """タグ語がキャプションに無い場合、タグ付きはタグ無しと異なる sparse になる。"""
        without_tags = encoder.embed_doc(caption="A calm sunset", tags=[])
        with_tags = encoder.embed_doc(caption="A calm sunset", tags=["dragonfly"])
        assert set(with_tags.indices) > set(without_tags.indices)

    def test_empty_caption_and_tags_returns_empty_sparse(self, encoder: Bm25Encoder) -> None:
        result = encoder.embed_doc(caption="", tags=[])
        assert result.indices == []
        assert result.values == []

    def test_stopword_only_input_returns_empty_sparse(self, encoder: Bm25Encoder) -> None:
        result = encoder.embed_doc(caption="the of and", tags=[])
        assert result.indices == []
        assert result.values == []


class TestEmbedQuery:
    """クエリ側: 書き換え後英語クエリを sparse 化する。"""

    def test_returns_sparse_vector(self, encoder: Bm25Encoder) -> None:
        result = encoder.embed_query("calm sunset over ocean")
        assert isinstance(result, SparseVector)
        assert len(result.indices) > 0
        assert len(result.indices) == len(result.values)

    def test_deterministic_same_input_same_output(self, encoder: Bm25Encoder) -> None:
        a = encoder.embed_query("green and gold artwork")
        b = encoder.embed_query("green and gold artwork")
        assert a == b

    def test_empty_query_returns_empty_sparse(self, encoder: Bm25Encoder) -> None:
        result = encoder.embed_query("")
        assert result.indices == []
        assert result.values == []

    def test_query_tokens_overlap_doc_tokens(self, encoder: Bm25Encoder) -> None:
        """同じ語はクエリ側と文書側で同一トークン ID に正規化される (字句一致の前提)。"""
        doc = encoder.embed_doc(caption="A calm sunset over the ocean", tags=[])
        query = encoder.embed_query("calm sunset")
        assert set(query.indices) <= set(doc.indices)


class TestStatelessness:
    """IDF をコレクション側 modifier に委譲するステートレス性。"""

    def test_embedding_docs_does_not_change_later_outputs(self, encoder: Bm25Encoder) -> None:
        """文書を何件処理しても、同一入力の出力は変わらない (コーパス状態なし)。"""
        before = encoder.embed_doc(caption="lonely tree on a hill", tags=[])
        for text in ("tree tree tree", "hill landscape", "a lonely place"):
            encoder.embed_doc(caption=text, tags=[])
        after = encoder.embed_doc(caption="lonely tree on a hill", tags=[])
        assert before == after
