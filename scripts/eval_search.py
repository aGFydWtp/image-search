#!/usr/bin/env python3
"""検索品質を評価セット (config/eval_queries.json) で計測する。

検索 API (POST /api/artworks/search) に各評価クエリを投げ、
precision@k / recall@k / nDCG@k を tag_hit / tag_miss / overall で集計する。

実行 (リポジトリルートから、search サービス起動済みであること):
    .venv/bin/python scripts/eval_search.py --label baseline
    .venv/bin/python scripts/eval_search.py --label phase1 --k 10

結果は標準出力 (Markdown テーブル) と docs/eval-results/<label>.json に保存する。
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_SET_PATH = REPO_ROOT / "config" / "eval_queries.json"
RESULTS_DIR = REPO_ROOT / "docs" / "eval-results"
SEARCH_URL = "http://localhost:8000/api/artworks/search"


def search(query: str, limit: int) -> list[str]:
    """検索 API を呼び、ランキング順の artwork_id リストを返す。"""
    req = urllib.request.Request(
        SEARCH_URL,
        data=json.dumps({"query": query, "limit": limit}).encode(),
        headers={"Content-Type": "application/json"},
    )
    res = json.load(urllib.request.urlopen(req, timeout=60))
    return [item["artwork_id"] for item in res["items"]]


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="計測ラベル (例: baseline, phase1)")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    queries = eval_set["queries"]

    per_query: list[dict] = []
    for q in queries:
        relevant = set(q["relevant_ids"])
        ranked = search(q["query"], limit=args.k)
        row = {
            "id": q["id"],
            "query": q["query"],
            "type": q["type"],
            "n_relevant": len(relevant),
            "precision": precision_at_k(ranked, relevant, args.k),
            "recall": recall_at_k(ranked, relevant, args.k),
            "ndcg": ndcg_at_k(ranked, relevant, args.k),
        }
        per_query.append(row)
        print(
            f"{row['id']} [{row['type']:8s}] P@{args.k}={row['precision']:.2f} "
            f"R@{args.k}={row['recall']:.2f} nDCG@{args.k}={row['ndcg']:.2f}  "
            f"'{row['query']}' (rel={row['n_relevant']})"
        )

    summary = {
        "overall": aggregate(per_query),
        "tag_hit": aggregate([r for r in per_query if r["type"] == "tag_hit"]),
        "tag_miss": aggregate([r for r in per_query if r["type"] == "tag_miss"]),
    }

    print(f"\n## 集計 (label={args.label}, k={args.k})\n")
    print("| group | n | precision@k | recall@k | nDCG@k |")
    print("|---|---|---|---|---|")
    for group in ("overall", "tag_hit", "tag_miss"):
        s = summary[group]
        print(
            f"| {group} | {s['n']} | {s['precision']:.3f} | "
            f"{s['recall']:.3f} | {s['ndcg']:.3f} |"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{args.label}.json"
    out_path.write_text(
        json.dumps(
            {
                "_meta": {
                    "run_at": datetime.now().isoformat(timespec="seconds"),
                    "label": args.label,
                    "k": args.k,
                    "eval_set_generated_at": eval_set["_meta"]["generated_at"],
                    "total_queries": len(queries),
                },
                "summary": summary,
                "per_query": per_query,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
