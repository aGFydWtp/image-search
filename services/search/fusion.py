"""RRF (Reciprocal Rank Fusion) による複数系統検索結果の統合。

純関数 (I/O なし)。N 系統対応で設計し、将来の系統追加 (元クエリ併用・BM25 等)
に備える。融合スコアは候補の順位決定にのみ使用し、SearchResult.score には
dense 系統のコサイン類似度、または sparse-only 候補の正規化スコアを保持する
— 既存 Reranker (スコア [0,1] 前提) との互換のため。
"""

from dataclasses import replace

from shared.qdrant.repository import SearchResult

DEFAULT_RRF_K = 60
BM25_NORMALIZATION_K = 10.0
# 系統名の正本。app.py の branches 構築と fuse_rrf の sparse 判定の双方で
# この定数を参照する (名前がずれると sparse が dense 扱いに戻り飽和バグが再発する)
BM25_BRANCH_NAME = "bm25"
SPARSE_BRANCH_NAMES = frozenset({BM25_BRANCH_NAME})


def fuse_rrf(
    branches: list[list[SearchResult]],
    limit: int,
    k: int = DEFAULT_RRF_K,
    branch_names: list[str] | None = None,
) -> list[SearchResult]:
    """RRF (score = Σ 1/(k + rank)) で統合し上位 limit 件を返す。

    同一 artwork_id が複数系統に出現した場合、SearchResult.score には
    dense 系統のコサインの最大値を保持する。BM25 など sparse 系統の生スコアは
    dense スコアを上書きせず、sparse-only 候補だけ [0,1] に正規化して保持する。
    入力リストは破壊しない。

    Args:
        branches: 系統別の検索結果リスト (各系統はスコア降順)。
        limit: 返却する最大件数。
        k: RRF の平滑化定数 (慣例値 60)。
        branch_names: branches と同順の系統名。None の場合は既存互換で全系統 dense 扱い。
    """
    names = branch_names if branch_names is not None else ["dense"] * len(branches)
    if len(names) != len(branches):
        raise ValueError("branch_names length must match branches length")

    rrf_scores: dict[str, float] = {}
    dense_best: dict[str, SearchResult] = {}
    sparse_best: dict[str, SearchResult] = {}

    for branch_name, branch in zip(names, branches):
        is_sparse = branch_name in SPARSE_BRANCH_NAMES
        for rank, result in enumerate(branch, start=1):
            key = result.artwork_id
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            target = sparse_best if is_sparse else dense_best
            current = target.get(key)
            if current is None or result.score > current.score:
                target[key] = result

    best = {
        artwork_id: dense_best.get(artwork_id)
        or _with_normalized_bm25_score(sparse_best[artwork_id])
        for artwork_id in rrf_scores
    }

    ordered = sorted(
        rrf_scores,
        key=lambda artwork_id: (-rrf_scores[artwork_id], -best[artwork_id].score),
    )
    return [best[artwork_id] for artwork_id in ordered[:limit]]


def _with_normalized_bm25_score(result: SearchResult) -> SearchResult:
    """BM25 生スコアを Reranker 互換の [0,1] スコアに変換する。"""
    raw_score = max(0.0, result.score)
    normalized = raw_score / (raw_score + BM25_NORMALIZATION_K)
    return replace(result, score=normalized)
