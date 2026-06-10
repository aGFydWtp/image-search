#!/usr/bin/env python3
"""Phase 0: 検索品質評価セット (config/eval_queries.json) を生成する。

Qdrant のインデックス済みペイロード (タグ・キャプション) から、各評価クエリの
正解集合 (relevant_ids) を決定論的な述語で materialize する。

- tag_hit  : QueryParser がモチーフ/色フィルタを抽出できるクエリ (タグ検索が効くケース)
- tag_miss : フィルタが抽出されず純粋ベクトル検索になるクエリ (今回の問題ケース)

分類は本番と同じ QueryParser を使って機械判定する。

実行 (リポジトリルートから):
    .venv/bin/python scripts/build_eval_set.py
"""

from __future__ import annotations

import json
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from services.search.query_parser import QueryParser  # noqa: E402

QDRANT_URL = "http://localhost:6333"
ALIAS = "artworks_current"
OUTPUT_PATH = REPO_ROOT / "config" / "eval_queries.json"
MIN_RELEVANT = 3  # 正解が3件未満のクエリは除外 (recall/nDCG が不安定になるため)

# 候補クエリ定義: (id, 日本語クエリ, 正解述語)
# 正解述語 kind:
#   motif/mood/style : 該当タグを持つ作品を正解とする
#   caption          : キャプション (英語) が正規表現にマッチする作品を正解とする
CANDIDATES: list[tuple[str, str, tuple[str, str]]] = [
    # --- tag_hit 想定 (モチーフ語を含む) ---
    ("q01", "海の絵", ("motif", "sea")),
    ("q02", "木のある風景", ("motif", "tree")),
    ("q03", "花の絵", ("motif", "flower")),
    ("q04", "鳥がいる絵", ("motif", "bird")),
    ("q05", "船の絵", ("motif", "boat")),
    ("q06", "橋のある風景", ("motif", "bridge")),
    ("q07", "川の風景", ("motif", "river")),
    ("q08", "窓のある部屋", ("motif", "window")),
    ("q09", "鏡のある室内", ("motif", "mirror")),
    ("q10", "帽子をかぶった人物", ("motif", "hat")),
    ("q11", "シャンデリアのある部屋", ("motif", "chandelier")),
    ("q12", "暖炉のある部屋", ("motif", "fireplace")),
    ("q13", "女性の絵", ("motif", "woman")),
    ("q14", "ドレスを着た女性", ("motif", "dress")),
    ("q15", "丘のある風景", ("motif", "hill")),
    ("q16", "椅子のある部屋", ("motif", "chair")),
    # --- tag_miss 想定 (雰囲気・様式表現。モチーフ/色語を含まない) ---
    ("q17", "もの悲しい雰囲気の作品", ("mood", "melancholic")),
    ("q18", "劇的で迫力のある場面", ("mood", "dramatic")),
    ("q19", "ノスタルジックな雰囲気", ("mood", "nostalgic")),
    ("q20", "幻想的な雰囲気の絵", ("mood", "ethereal")),
    ("q21", "優雅で上品な作品", ("mood", "elegant")),
    ("q22", "厳かな雰囲気の絵", ("mood", "solemn")),
    ("q23", "遊び心のある楽しい絵", ("mood", "playful")),
    ("q24", "印象派の作品", ("style", "impressionism")),
    ("q25", "水彩で描かれた作品", ("style", "watercolor")),
    ("q26", "ラフなスケッチ", ("style", "sketch")),
    ("q27", "アールヌーヴォー様式の作品", ("style", "art_nouveau")),
    ("q28", "夕暮れどきの情景", ("caption", r"sunset|dusk|twilight|evening")),
    ("q29", "雪が積もった景色", ("caption", r"snow")),
    ("q30", "夜の情景", ("caption", r"\bnight|nocturnal|moonlit")),
    ("q31", "嵐のような荒れた天気", ("caption", r"storm|turbulent|rough sea")),
    ("q32", "読書をしている人", ("caption", r"\breading\b|\bbook\b")),
    ("q33", "都会の街並み", ("caption", r"\bcity\b|urban|street scene")),
    ("q34", "子どもが描かれた絵", ("caption", r"\bchild\b|children|\bboy\b|\bgirl\b")),
]


def scroll_all_payloads() -> list[dict]:
    """エイリアス経由で全ポイントの payload を取得する。"""
    payloads: list[dict] = []
    offset = None
    while True:
        body: dict = {"limit": 100, "with_payload": True}
        if offset is not None:
            body["offset"] = offset
        req = urllib.request.Request(
            f"{QDRANT_URL}/collections/{ALIAS}/points/scroll",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        result = json.load(urllib.request.urlopen(req))["result"]
        payloads.extend(p["payload"] for p in result["points"])
        offset = result.get("next_page_offset")
        if offset is None:
            break
    return payloads


def relevant_ids(payloads: list[dict], gt: tuple[str, str]) -> list[str]:
    """正解述語に該当する artwork_id を返す。"""
    kind, value = gt
    ids: list[str] = []
    for pl in payloads:
        if kind in ("motif", "mood", "style"):
            if value in pl.get(f"{kind}_tags", []):
                ids.append(pl["artwork_id"])
        elif kind == "caption":
            if re.search(value, pl.get("caption", ""), re.IGNORECASE):
                ids.append(pl["artwork_id"])
    return sorted(ids)


def main() -> None:
    payloads = scroll_all_payloads()
    print(f"indexed artworks: {len(payloads)}")

    parser = QueryParser()
    queries: list[dict] = []
    skipped: list[str] = []

    for qid, query, gt in CANDIDATES:
        parsed = parser.parse(query)
        has_filter = bool(parsed.filters.motif_tags or parsed.filters.color_tags)
        qtype = "tag_hit" if has_filter else "tag_miss"
        ids = relevant_ids(payloads, gt)

        if len(ids) < MIN_RELEVANT:
            skipped.append(f"{qid} '{query}' (relevant={len(ids)})")
            continue

        queries.append(
            {
                "id": qid,
                "query": query,
                "type": qtype,
                "extracted_filters": {
                    "motif_tags": parsed.filters.motif_tags,
                    "color_tags": parsed.filters.color_tags,
                },
                "ground_truth": {"kind": gt[0], "value": gt[1]},
                "relevant_ids": ids,
            }
        )
        print(
            f"{qid} [{qtype:8s}] '{query}' "
            f"filters={parsed.filters.motif_tags + parsed.filters.color_tags} "
            f"relevant={len(ids)}"
        )

    n_hit = sum(1 for q in queries if q["type"] == "tag_hit")
    n_miss = sum(1 for q in queries if q["type"] == "tag_miss")
    print(f"\ntotal={len(queries)} (tag_hit={n_hit}, tag_miss={n_miss})")
    if skipped:
        print("skipped (relevant < 3):")
        for s in skipped:
            print(f"  - {s}")

    output = {
        "_meta": {
            "description": "検索品質評価セット (Phase 0)。正解集合はインデックス済みタグ/キャプションから決定論的に生成",
            "generated_at": date.today().isoformat(),
            "generator": "scripts/build_eval_set.py",
            "alias": ALIAS,
            "total_queries": len(queries),
            "tag_hit": n_hit,
            "tag_miss": n_miss,
        },
        "queries": queries,
    }
    OUTPUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nwritten: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
