# キャプション埋め込みモデル比較サマリ (caption-embedding-offline-eval)

- **実施日**: 2026-06-11
- **計測プロトコル**: 単系統ブルートフォース (キャプション埋め込みのみ・L2 正規化コサイン全探索・RRF 融合/フィルタ/リランカーなし)、k=10
- **データ**: `artworks_current` 380 文書 × 評価セット 34 クエリ (`config/eval_queries.json`)
- **計測スクリプト**: `scripts/eval_caption_embedding.py` (結果 JSON: `docs/eval-results/cap-emb-*.json`)
- **クエリセット**: raw (日本語原文) / rewritten (`config/eval_rewritten_queries.json` に固定、fallback 0 件)。rewritten は英語キャプション構成のみに適用 (非対称マトリクス、design.md 参照)
- **日本語キャプション**: `config/eval_captions_ja.json` (VLM qwen3.5-35b-a3b 画像再抽出、380/380 件・欠損 0、目視サンプル 10 件で思考混入・言語誤りなしを確認)
- **デバイス**: 候補 3 モデルすべて MPS で動作 (次元: e5 1024 / BGE-M3 1024 / Ruri v3 768)

## 計測結果 (nDCG@10)

| config | query_set | overall | tag_hit | tag_miss |
|---|---|---|---|---|
| siglip2-en-baseline | raw | 0.112 | 0.113 | 0.109 |
| siglip2-en-baseline | rewritten | 0.184 | 0.210 | 0.143 |
| e5-large-en | raw | 0.620 | 0.697 | **0.497** |
| e5-large-en | rewritten | 0.630 | 0.722 | 0.480 |
| bge-m3-en | raw | 0.548 | 0.593 | 0.475 |
| bge-m3-en | rewritten | 0.516 | 0.608 | 0.368 |
| ruri-v3-ja | raw | 0.531 | 0.653 | 0.335 |

## 順位付け (主指標: tag_miss nDCG@10、構成ごとのベスト)

| 順位 | 構成 | tag_miss nDCG@10 | 副指標 (tag_hit / overall) | 現行構成からの悪化 |
|---|---|---|---|---|
| 1 | **(A) e5-large-en** (multilingual-e5-large × 英語キャプション, raw) | **0.497** | 0.697 / 0.620 | なし (全グループで大幅改善) |
| 2 | (A') bge-m3-en (BGE-M3 × 英語キャプション, raw) | 0.475 | 0.593 / 0.548 | なし |
| 3 | (B) ruri-v3-ja (Ruri v3 × 日本語キャプション, raw) | 0.335 | 0.653 / 0.531 | なし |
| - | 現行 siglip2-en-baseline (raw / rewritten) | 0.109 / 0.143 | 0.113 / 0.210 ・ 0.112 / 0.184 | (基準) |

## ゲート判定

**通過**。全候補が同一プロトコル内の現行構成 (SigLIP2 text_semantic 単系統、tag_miss nDCG@10 = 0.109、書き換え併用でも 0.143) を上回った (要件 4.3 の「全候補が下回る場合は Phase 2 本実装に進まない」条件に該当しない)。

### 参考値: Phase 1 E2E (プロトコル差あり)

Phase 1 の E2E 計測値 tag_miss nDCG@10 = **0.284** は、検索 API 経由 (クエリ書き換え + 2 系統 RRF 融合 + フィルタ込み) の値であり、本計測の単系統ブルートフォース値とは**直接比較できない**。ただし、勝者構成 e5-large-en は融合なしの単系統だけで 0.497 と Phase 1 E2E 値を大きく超えており、融合後の E2E でさらに上積みが見込めるため、再インデックスのコストに見合う改善幅と判断する。

## 採用判定

- **採用構成: (A) e5-large-en** — `intfloat/multilingual-e5-large` × 既存英語キャプション (`query: ` / `passage: ` プレフィックス)
- **根拠**:
  1. 主指標 tag_miss nDCG@10 で 1 位 (0.497、現行比 +0.388)
  2. 副指標 (tag_hit 0.697 / overall 0.620) でも全構成中 1 位で、どのグループにも悪化がない
  3. 既存英語キャプションをそのまま使えるため、Phase 2 本実装で VLM プロンプト変更・日本語キャプション再生成が不要 (再インデックスは text_semantic ベクトルの再計算のみ)
  4. クロスリンガル (日本語 raw クエリ → 英語キャプション) でも書き換え (rewritten 0.480) とほぼ同等であり、書き換え失敗時のフォールバック耐性が高い
- **(B) Ruri v3 を採用しない理由**: tag_miss で候補中最下位 (0.335)。日本語キャプションの新規生成・保守コストを正当化する優位性がない。tag_hit (0.653) は健闘しており、日本語キャプション品質起因というより 13 件の tag_miss クエリ (雰囲気・様式表現) でのマッチング力の差
- **書き換え併用について**: e5-large-en では raw 0.497 vs rewritten 0.480 (tag_miss) でほぼ同等、overall/tag_hit は rewritten がわずかに上。多言語埋め込みにより書き換えなしでも検索が成立するため、Phase 2 では書き換えの位置づけ (継続/簡略化) を E2E で再評価する余地がある

## 次のアクション

1. Phase 2 本実装 (再インデックス) へ進む: `text_semantic` を multilingual-e5-large (1024 次元) に置き換え、`passage: ` プレフィックスでキャプションを埋め込み
2. Blue/Green 再インデックス (docs/runbooks/reindex.md) で適用し、ValidationGate + E2E 評価 (`scripts/eval_search.py`) で融合込みの最終確認
3. BM25/sparse 追加・書き換えの再評価は Phase 2 本実装スコープで検討

## 再現手順

```bash
# 1. 書き換えクエリの固定 (LM Studio 稼働時)
.venv/bin/python scripts/build_rewritten_queries.py
# 2. 日本語キャプション生成 (Qdrant + LM Studio 稼働時、チェックポイント再開可)
.venv/bin/python scripts/build_japanese_captions.py
# 3. 全構成計測 (SigLIP2 サービス稼働時)
.venv/bin/python scripts/eval_caption_embedding.py --label cap-emb --query-set both --k 10
```
