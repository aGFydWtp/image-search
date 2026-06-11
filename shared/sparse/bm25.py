"""fastembed `Qdrant/bm25` による文書/クエリの BM25 sparse 化。

IDF はコレクション側の ``SparseVectorParams(modifier=IDF)`` に委譲するため、
本エンコーダはコーパス状態を持たないステートレス実装 (Req 2.1, 2.2, 2.4)。
onnxruntime ベースで torch に依存しないため、検索 (オンライン) と
インジェスト (オフライン) の両プロセスに組み込める。
"""

from dataclasses import dataclass

from fastembed import SparseTextEmbedding


@dataclass(frozen=True)
class SparseVector:
    """sparse ベクトル (indices と values の対)。"""

    indices: list[int]
    values: list[float]


class Bm25Encoder:
    """文書 (キャプション + 正規化タグ) とクエリの BM25 sparse 化。"""

    def __init__(self, model_id: str) -> None:
        self._model = SparseTextEmbedding(model_name=model_id)

    def embed_doc(self, caption: str, tags: list[str]) -> SparseVector:
        """キャプションと正規化タグ群をスペース結合したテキストを sparse 化する。"""
        text = " ".join([caption, *tags]).strip()
        if not text:
            return SparseVector(indices=[], values=[])
        embedding = next(iter(self._model.embed([text])))
        return self._to_sparse_vector(embedding)

    def embed_query(self, text: str) -> SparseVector:
        """書き換え後英語クエリを sparse 化する。"""
        if not text.strip():
            return SparseVector(indices=[], values=[])
        embedding = next(iter(self._model.query_embed(text)))
        return self._to_sparse_vector(embedding)

    @staticmethod
    def _to_sparse_vector(embedding) -> SparseVector:
        return SparseVector(
            indices=[int(i) for i in embedding.indices],
            values=[float(v) for v in embedding.values],
        )
