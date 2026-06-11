"""ValidationGate サンプルを新スキーマ (e5 + bm25) 用に再生成するスクリプト。

既存の reindex_samples.json (schema v1、クエリテキストのみ) を読み、
- text_semantic: e5 (kind=query) の 1024 次元ベクトル (埋め込みサービス経由)
- bm25: クエリの sparse 化 (空 sparse の場合は省略、任意追加)
を事前計算した schema v2 として書き出す (Req 3.3)。

migrate モードの ValidationGate はこのファイルの text_semantic ベクトルを
そのままサンプルクエリ検証に使う (services/ingestion/reindex.py の
``_load_sample_vectors_migrate``)。

Usage:
    python scripts/build_reindex_samples.py \
        [--input config/reindex_samples.json] [--output config/reindex_samples.json]

前提: 埋め込みサービス (e5 エンドポイント) が稼働していること。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# scripts/ 直下からの実行に対応 (pytest 経由ではプロジェクトルートが sys.path にある)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from shared.qdrant.sample_queries import SampleQuery, load_sample_queries  # noqa: E402

SCHEMA_VERSION = 2


def build_samples(
    queries: list[SampleQuery],
    *,
    embedding_client,
    bm25_encoder,
    model_id: str,
) -> dict:
    """サンプルクエリ群から schema v2 のサンプル定義を構築する。"""
    samples: list[dict] = []
    for query in queries:
        sample: dict = {
            "label": query.label,
            "text": query.text,
            "text_semantic": embedding_client.embed_text_e5(query.text, kind="query"),
        }
        sparse = bm25_encoder.embed_query(query.text)
        if sparse.indices:
            sample["bm25"] = {"indices": sparse.indices, "values": sparse.values}
        samples.append(sample)
    return {"version": SCHEMA_VERSION, "model": model_id, "samples": samples}


def write_samples(data: dict, output_path: str | Path) -> None:
    """サンプル定義を JSON ファイルへ書き出す。"""
    path = Path(output_path)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="ValidationGate サンプルを新スキーマ (e5 + bm25) 用に再生成する"
    )
    parser.add_argument("--input", default="config/reindex_samples.json")
    parser.add_argument("--output", default="config/reindex_samples.json")
    args = parser.parse_args(argv)

    from shared.clients.embedding import EmbeddingClient
    from shared.config import Settings
    from shared.sparse.bm25 import Bm25Encoder

    settings = Settings()

    input_path = Path(args.input)
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and raw.get("version") == SCHEMA_VERSION:
        # v2 から再生成する場合は label/text を引き継ぐ
        queries = [
            SampleQuery(label=s["label"], text=s["text"]) for s in raw["samples"]
        ]
    else:
        queries = load_sample_queries(input_path)

    embedding_client = EmbeddingClient(settings=settings)
    bm25_encoder = Bm25Encoder(model_id=settings.bm25_model_id)

    data = build_samples(
        queries,
        embedding_client=embedding_client,
        bm25_encoder=bm25_encoder,
        model_id=settings.text_embedding_model_id,
    )
    write_samples(data, args.output)
    print(f"wrote {len(data['samples'])} samples to {args.output}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
