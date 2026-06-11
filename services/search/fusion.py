"""RRF (Reciprocal Rank Fusion) による複数系統検索結果の統合。

純関数 (I/O なし)。N 系統対応で設計し、将来の系統追加 (元クエリ併用・BM25 等)
に備える。融合スコアは候補の順位決定にのみ使用し、SearchResult.score には
コサイン類似度を保持する — 既存 Reranker (コサイン [0,1] 前提) との互換のため。
"""

from shared.qdrant.repository import SearchResult

DEFAULT_RRF_K = 60


def fuse_rrf(
    branches: list[list[SearchResult]],
    limit: int,
    k: int = DEFAULT_RRF_K,
) -> list[SearchResult]:
    """RRF (score = Σ 1/(k + rank)) で統合し上位 limit 件を返す。

    同一 artwork_id が複数系統に出現した場合、SearchResult.score には
    各系統のコサインの最大値を保持する (Reranker のコサイン前提を維持)。
    入力リストは破壊しない。

    Args:
        branches: 系統別の検索結果リスト (各系統はスコア降順)。
        limit: 返却する最大件数。
        k: RRF の平滑化定数 (慣例値 60)。
    """
    rrf_scores: dict[str, float] = {}
    best: dict[str, SearchResult] = {}

    for branch in branches:
        for rank, result in enumerate(branch, start=1):
            key = result.artwork_id
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            current = best.get(key)
            if current is None or result.score > current.score:
                best[key] = result

    ordered = sorted(
        rrf_scores,
        key=lambda artwork_id: (-rrf_scores[artwork_id], -best[artwork_id].score),
    )
    return [best[artwork_id] for artwork_id in ordered[:limit]]
