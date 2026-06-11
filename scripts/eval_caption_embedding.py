#!/usr/bin/env python3
"""キャプション照合用埋め込みモデル候補の単系統オフライン評価ハーネス。

構成定義 (config/eval_embedding_configs.json) の各構成について、
キャプション全件とクエリを埋め込み、L2 正規化ベクトルの行列積による
全件コサイン類似度ランキングを生成して P/R/nDCG@k を採点する。

- Qdrant は読み取り専用 scroll のみ (本番無影響)。検索 API・RRF 融合は使わない
- 文書埋め込みは構成ごとに 1 回だけ計算し raw / rewritten クエリセット間で再利用
- rewritten セット (英語書き換え) は caption_lang == "en" の構成のみに適用
  (非対称マトリクス、design.md 参照)
- モデルロード・埋め込み失敗は構成単位でエラー報告し、他構成の計測は継続

実行 (リポジトリルートから):
    .venv/bin/python scripts/eval_caption_embedding.py --label cap-emb \\
        [--configs e5-large-en,ruri-v3-ja] [--query-set raw|rewritten|both] [--k 10]

結果: docs/eval-results/<label>-<config_id>-<query_set>.json (同一ラベルは上書き)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_metrics import (  # noqa: E402
    aggregate,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

CONFIGS_PATH = REPO_ROOT / "config" / "eval_embedding_configs.json"
EVAL_SET_PATH = REPO_ROOT / "config" / "eval_queries.json"
CAPTIONS_JA_PATH = REPO_ROOT / "config" / "eval_captions_ja.json"
REWRITTEN_PATH = REPO_ROOT / "config" / "eval_rewritten_queries.json"
RESULTS_DIR = REPO_ROOT / "docs" / "eval-results"


class MissingCaptionError(Exception):
    """日本語キャプションに欠損がある場合の例外 (公平性インバリアント違反)。"""


@dataclass(frozen=True)
class EvalConfig:
    config_id: str  # 例: "e5-large-en", "ruri-v3-ja", "siglip2-en-baseline"
    backend: str  # "sentence_transformers" | "siglip2_service"
    model_id: str  # HF モデル ID または "siglip2"
    caption_lang: str  # "en" | "ja"
    query_prefix: str  # 例: "query: ", "検索クエリ: ", ""
    doc_prefix: str  # 例: "passage: ", "検索文書: ", ""


class Embedder(Protocol):
    device: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """shape (n, dim) の埋め込みを返す。正規化は呼び出し側で行う。"""
        ...


def load_configs(path: Path) -> list[EvalConfig]:
    """構成定義ファイルを読み込む (構成情報の外部化、Req 1.3)。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [EvalConfig(**c) for c in data["configs"]]


def apply_prefix(texts: list[str], prefix: str) -> list[str]:
    """クエリ側・文書側それぞれの規定プレフィックスを前置する (Req 1.2)。"""
    return [prefix + t for t in texts]


def rank_all(
    doc_vecs: np.ndarray, query_vecs: np.ndarray, doc_ids: list[str]
) -> list[list[str]]:
    """L2 正規化ベクトルの行列積で全件コサイン類似度ランキングを生成する。

    Returns: クエリごとのランキング順 doc_id リスト。
    """

    def normalize(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.clip(norms, 1e-12, None)

    sims = normalize(query_vecs) @ normalize(doc_vecs).T  # (n_query, n_doc)
    order = np.argsort(-sims, axis=1, kind="stable")
    return [[doc_ids[j] for j in row] for row in order]


def resolve_query_sets(caption_lang: str, requested: str) -> list[str]:
    """構成に適用するクエリセットを決定する (非対称マトリクス)。

    rewritten (Phase 1 の書き換えは英語キャプション風テキスト) は en 構成のみ。
    ja 構成は raw (日本語クエリ) を主比較とする。
    """
    if requested == "both":
        return ["raw", "rewritten"] if caption_lang == "en" else ["raw"]
    if requested == "rewritten" and caption_lang != "en":
        return []
    return [requested]


def load_ja_captions(path: Path, doc_ids: list[str]) -> dict[str, str]:
    """日本語キャプションをロードする。欠損があれば即時エラー (公平性インバリアント)。"""
    if not path.exists():
        raise MissingCaptionError(
            f"日本語キャプションファイルがありません: {path} "
            "(scripts/build_japanese_captions.py を先に実行してください)"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    captions: dict[str, str] = data.get("captions", {})
    missing = [aid for aid in doc_ids if aid not in captions]
    if missing:
        raise MissingCaptionError(
            f"日本語キャプションに欠損が {len(missing)} 件あります "
            f"(例: {', '.join(missing[:5])})。全件生成してから再実行してください。"
        )
    return {aid: captions[aid] for aid in doc_ids}


def evaluate_config(
    config: EvalConfig,
    documents: list[tuple[str, str]],
    query_sets: dict[str, list[dict]],
    *,
    embedder: Embedder,
    k: int,
) -> dict[str, dict]:
    """1 構成を評価する。文書埋め込みは 1 回だけ計算しセット間で再利用する。

    query_sets: セット名 -> [{"id", "text", "query", "type", "relevant_ids"}, ...]
    Returns: セット名 -> {"summary": ..., "per_query": [...]}
    """
    doc_ids = [aid for aid, _ in documents]
    doc_texts = apply_prefix([text for _, text in documents], config.doc_prefix)
    doc_vecs = embedder.embed(doc_texts)

    results: dict[str, dict] = {}
    for set_name, queries in query_sets.items():
        query_texts = apply_prefix([q["text"] for q in queries], config.query_prefix)
        query_vecs = embedder.embed(query_texts)
        rankings = rank_all(doc_vecs, query_vecs, doc_ids)

        per_query: list[dict] = []
        for q, ranked in zip(queries, rankings):
            relevant = set(q["relevant_ids"])
            per_query.append(
                {
                    "id": q["id"],
                    "query": q["query"],
                    "eval_text": q["text"],
                    "type": q["type"],
                    "n_relevant": len(relevant),
                    "precision": precision_at_k(ranked, relevant, k),
                    "recall": recall_at_k(ranked, relevant, k),
                    "ndcg": ndcg_at_k(ranked, relevant, k),
                }
            )

        results[set_name] = {
            "summary": {
                "overall": aggregate(per_query),
                "tag_hit": aggregate([r for r in per_query if r["type"] == "tag_hit"]),
                "tag_miss": aggregate(
                    [r for r in per_query if r["type"] == "tag_miss"]
                ),
            },
            "per_query": per_query,
        }
    return results


class SentenceTransformersEmbedder:
    """sentence-transformers バックエンド (e5 / BGE-M3 / Ruri v3)。

    デバイスは MPS 優先・利用不可時は CPU フォールバック (Req 3.5)。
    """

    def __init__(self, model_id: str) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        try:
            self._model = SentenceTransformer(model_id, device=self.device)
        except Exception:
            if self.device == "mps":
                print(f"  MPS でのロードに失敗、CPU にフォールバックします: {model_id}")
                self.device = "cpu"
                self._model = SentenceTransformer(model_id, device="cpu")
            else:
                raise

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(
            self._model.encode(texts, batch_size=32, show_progress_bar=False)
        )


class SigLIPServiceEmbedder:
    """既存 SigLIP2 埋め込みサービス (HTTP) バックエンド (ベースライン構成)。"""

    device = "siglip2_service"

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url
        self._client = httpx.Client(timeout=30.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for text in texts:
            r = self._client.post(f"{self._base_url}/embed/text", json={"text": text})
            r.raise_for_status()
            vectors.append(r.json()["vector"])
        return np.array(vectors)


def create_embedder(config: EvalConfig, embedding_service_url: str) -> Embedder:
    if config.backend == "sentence_transformers":
        return SentenceTransformersEmbedder(config.model_id)
    if config.backend == "siglip2_service":
        return SigLIPServiceEmbedder(embedding_service_url)
    raise ValueError(f"unknown backend: {config.backend}")


def scroll_en_captions(qdrant_url: str, alias: str) -> list[tuple[str, str]]:
    """評価対象コレクションから (artwork_id, 英語キャプション) を読み取り専用 scroll で取得。"""
    docs: list[tuple[str, str]] = []
    offset = None
    with httpx.Client(timeout=30.0) as client:
        while True:
            body: dict = {"limit": 100, "with_payload": ["artwork_id", "caption"]}
            if offset is not None:
                body["offset"] = offset
            r = client.post(f"{qdrant_url}/collections/{alias}/points/scroll", json=body)
            r.raise_for_status()
            result = r.json()["result"]
            for p in result["points"]:
                pl = p["payload"]
                docs.append((pl["artwork_id"], pl.get("caption", "")))
            offset = result.get("next_page_offset")
            if offset is None:
                break
    return sorted(docs)


def build_query_sets(
    set_names: list[str], eval_queries: list[dict], rewritten: dict[str, dict] | None
) -> dict[str, list[dict]]:
    """セット名ごとに評価クエリ (text フィールド付き) を構築する。"""
    sets: dict[str, list[dict]] = {}
    for name in set_names:
        rows: list[dict] = []
        for q in eval_queries:
            if name == "raw":
                text = q["query"]
            else:
                if rewritten is None or q["id"] not in rewritten:
                    raise FileNotFoundError(
                        "書き換えクエリ固定ファイルが必要です "
                        "(scripts/build_rewritten_queries.py を先に実行してください)"
                    )
                text = rewritten[q["id"]]["rewritten"]
            rows.append(
                {
                    "id": q["id"],
                    "query": q["query"],
                    "text": text,
                    "type": q["type"],
                    "relevant_ids": q["relevant_ids"],
                }
            )
        sets[name] = rows
    return sets


def print_summary_table(label: str, k: int, summary: dict) -> None:
    print(f"\n## 集計 (label={label}, k={k})\n")
    print("| group | n | precision@k | recall@k | nDCG@k |")
    print("|---|---|---|---|---|")
    for group in ("overall", "tag_hit", "tag_miss"):
        s = summary[group]
        print(
            f"| {group} | {s['n']} | {s['precision']:.3f} | "
            f"{s['recall']:.3f} | {s['ndcg']:.3f} |"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="計測ラベル (例: cap-emb)")
    ap.add_argument("--configs", default=None, help="対象 config_id のカンマ区切り (省略時は全構成)")
    ap.add_argument("--query-set", choices=["raw", "rewritten", "both"], default="both")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    from shared.config import Settings

    settings = Settings()
    qdrant_url = f"http://{settings.qdrant_host}:{settings.qdrant_port}"

    configs = load_configs(CONFIGS_PATH)
    if args.configs:
        wanted = {c.strip() for c in args.configs.split(",")}
        unknown = wanted - {c.config_id for c in configs}
        if unknown:
            print(f"未知の config_id: {', '.join(sorted(unknown))}", file=sys.stderr)
            sys.exit(1)
        configs = [c for c in configs if c.config_id in wanted]

    eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))
    eval_queries = eval_set["queries"]

    rewritten_queries: dict[str, dict] | None = None
    if REWRITTEN_PATH.exists():
        rewritten_queries = json.loads(REWRITTEN_PATH.read_text(encoding="utf-8"))["queries"]

    print(f"対象コレクション: {settings.qdrant_alias} (読み取り専用 scroll)")
    en_documents = scroll_en_captions(qdrant_url, settings.qdrant_alias)
    doc_ids = [aid for aid, _ in en_documents]
    print(f"文書: {len(en_documents)} 件 / クエリ: {len(eval_queries)} 件")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, str]] = []
    final_rows: list[tuple[str, str, dict]] = []  # (config_id, set_name, summary)

    for config in configs:
        set_names = resolve_query_sets(config.caption_lang, args.query_set)
        if not set_names:
            print(f"\n=== {config.config_id}: 適用クエリセットなし (skip)")
            continue
        print(f"\n=== {config.config_id} ({config.model_id}, lang={config.caption_lang})")

        # 構成単位のエラー分離: 失敗しても他構成の計測を継続する (design の Error Handling)
        try:
            if config.caption_lang == "ja":
                ja_captions = load_ja_captions(CAPTIONS_JA_PATH, doc_ids)
                documents = [(aid, ja_captions[aid]) for aid in doc_ids]
            else:
                documents = en_documents

            query_sets = build_query_sets(set_names, eval_queries, rewritten_queries)

            embedder = create_embedder(config, settings.embedding_service_url)
            print(f"  device: {embedder.device}")
            results = evaluate_config(
                config, documents, query_sets, embedder=embedder, k=args.k
            )
        except Exception as e:
            print(f"  ERROR ({config.config_id}): {e}", file=sys.stderr)
            failures.append((config.config_id, str(e)))
            continue

        for set_name, result in results.items():
            label = f"{args.label}-{config.config_id}-{set_name}"
            out_path = RESULTS_DIR / f"{label}.json"
            out_path.write_text(
                json.dumps(
                    {
                        "_meta": {
                            "run_at": datetime.now().isoformat(timespec="seconds"),
                            "label": label,
                            "k": args.k,
                            "config_id": config.config_id,
                            "model_id": config.model_id,
                            "caption_lang": config.caption_lang,
                            "query_prefix": config.query_prefix,
                            "doc_prefix": config.doc_prefix,
                            "query_set": set_name,
                            "collection": settings.qdrant_alias,
                            "device": embedder.device,
                            "protocol": "single-vector brute-force cosine (no fusion)",
                            "eval_set_generated_at": eval_set["_meta"]["generated_at"],
                            "total_queries": len(eval_queries),
                        },
                        "summary": result["summary"],
                        "per_query": result["per_query"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print_summary_table(label, args.k, result["summary"])
            print(f"saved: {out_path}")
            final_rows.append((config.config_id, set_name, result["summary"]))

    if final_rows:
        print(f"\n## 全構成サマリ (nDCG@{args.k})\n")
        print("| config | query_set | overall | tag_hit | tag_miss |")
        print("|---|---|---|---|---|")
        for config_id, set_name, summary in final_rows:
            print(
                f"| {config_id} | {set_name} | {summary['overall']['ndcg']:.3f} | "
                f"{summary['tag_hit']['ndcg']:.3f} | {summary['tag_miss']['ndcg']:.3f} |"
            )

    if failures:
        print("\n失敗した構成:", file=sys.stderr)
        for config_id, err in failures:
            print(f"  - {config_id}: {err}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
