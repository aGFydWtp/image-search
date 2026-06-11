"""検索品質評価の指標関数 (共有モジュール)。

eval_search.py (E2E 評価) と eval_caption_embedding.py (単系統オフライン評価) の
両評価経路で同一の採点ロジックを共有する。I/O を持たない純関数のみを置く。

関数本体は scripts/eval_search.py から移動したもの (ロジック変更禁止)。
"""

from __future__ import annotations

import math


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for r in top if r in relevant) / len(top)


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """capped recall: 分母は min(|relevant|, k)。正解が k 件超でも 1.0 に到達可能。"""
    if not relevant:
        return 0.0
    hits = sum(1 for r in ranked[:k] if r in relevant)
    return hits / min(len(relevant), k)


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(i + 2) for i, r in enumerate(ranked[:k]) if r in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def aggregate(rows: list[dict]) -> dict[str, float]:
    if not rows:
        return {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "n": 0}
    return {
        "precision": sum(r["precision"] for r in rows) / len(rows),
        "recall": sum(r["recall"] for r in rows) / len(rows),
        "ndcg": sum(r["ndcg"] for r in rows) / len(rows),
        "n": len(rows),
    }
