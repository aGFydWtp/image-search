#!/usr/bin/env python3
"""評価セット全クエリの書き換え結果を 1 回だけ生成しファイルに固定する。

本番のクエリ書き換えコンポーネント (services/search/query_rewriter.QueryRewriter)
を直接利用する。書き換え失敗時は元クエリをフォールバックとして記録する
(本番のフォールバック挙動と一致)。

評価ハーネスはこの固定ファイルを読むだけなので、適用される全構成が同一の
書き換えテキストを共有する (公平性 + 再現性、design.md 参照)。

実行 (リポジトリルートから、LM Studio 稼働済みであること):
    .venv/bin/python scripts/build_rewritten_queries.py

出力: config/eval_rewritten_queries.json (全件一括再生成)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared.config import Settings  # noqa: E402

EVAL_SET_PATH = REPO_ROOT / "config" / "eval_queries.json"
OUTPUT_PATH = REPO_ROOT / "config" / "eval_rewritten_queries.json"


class Rewriter(Protocol):
    def rewrite(self, query: str) -> str | None: ...


def build_rewritten_queries(
    eval_queries: list[dict], rewriter: Rewriter
) -> dict[str, dict]:
    """全クエリを書き換え、失敗時は元クエリをフォールバックとして記録する。"""
    results: dict[str, dict] = {}
    for q in eval_queries:
        original = q["query"]
        rewritten = rewriter.rewrite(original)
        results[q["id"]] = {
            "original": original,
            "rewritten": rewritten if rewritten else original,
            "fallback": rewritten is None,
        }
    return results


def save_rewritten_queries(
    out_path: Path, queries: dict[str, dict], *, rewrite_model: str
) -> None:
    out_path.write_text(
        json.dumps(
            {
                "_meta": {
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                    "rewrite_model": rewrite_model,
                },
                "queries": queries,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    settings = Settings()

    # LM Studio 稼働チェック (QueryRewriter は失敗を握りつぶして fallback にする
    # ため、停止したまま実行すると全件 fallback の無意味なファイルができる)
    try:
        r = httpx.get(f"{settings.lm_studio_url}/v1/models", timeout=5.0)
        r.raise_for_status()
    except Exception as e:
        print(
            f"LM Studio ({settings.lm_studio_url}) に接続できません: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    from services.search.query_rewriter import QueryRewriter

    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    queries = eval_set["queries"]

    rewriter = QueryRewriter(settings)
    try:
        results = build_rewritten_queries(queries, rewriter)
    finally:
        rewriter.close()

    n_fallback = sum(1 for v in results.values() if v["fallback"])
    for qid, v in results.items():
        mark = " (fallback)" if v["fallback"] else ""
        print(f"{qid}: '{v['original']}' -> '{v['rewritten'][:70]}'{mark}")

    save_rewritten_queries(
        OUTPUT_PATH,
        results,
        rewrite_model=settings.rewrite_model or settings.lm_studio_model or "(lm studio default)",
    )
    print(f"\n完了: {len(results)} 件 (fallback={n_fallback})")
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
