# Phase 1 評価サマリ: LLM クエリ書き換え + RRF 融合

- 実施日: 2026-06-11
- **採用構成**: LLM 書き換え (qwen/qwen3.5-9b、テンプレートで enable_thinking=false、timeout 5s) + text_semantic / image_semantic の 2 系統 RRF 融合 (k=60, 系統別取得 2×limit)
- 役割分担: 書き換え = qwen3.5-9b (思考オフ・専用) / オフライン VLM 抽出 = qwen3.5-35b-a3b (思考オン、`LM_STUDIO_MODEL`)
- 評価: `scripts/eval_search.py --k 10` (34 クエリ: tag_hit 21 / tag_miss 13)

## ゲート判定: ✅ 通過

| 指標 | baseline (phase0.5) | phase1 (採用構成) | ゲート | 判定 |
|---|---|---|---|---|
| tag_miss nDCG@10 | 0.109 | **0.284** | > 0.109 | ✅ (約 2.6 倍) |
| tag_hit nDCG@10 | 0.779 | **0.827** | ≥ 0.759 | ✅ (悪化なし) |
| overall nDCG@10 | 0.523 | **0.620** | — | 参考 |

## 要因分解 (構成別比較)

| 指標 | baseline | 融合のみ | +qwen3-32b | +qwen3.5-35b | +qwen3.5-9b (採用) |
|---|---|---|---|---|---|
| tag_miss nDCG@10 | 0.109 | 0.224 | 0.217 | 0.262 | **0.284** |
| tag_hit nDCG@10 | 0.779 | 0.808 | 0.839 | 0.802 | 0.827 |
| overall nDCG@10 | 0.523 | 0.585 | 0.601 | 0.596 | **0.620** |

- **tag_miss 改善の土台は RRF 融合 (image_semantic クロスモーダル) の寄与** (0.109 → 0.224)。書き換えがそれをさらに押し上げる。
- 書き換えモデル比較では **qwen3.5-9b が tag_miss / overall とも最良**で、レイテンシも目標内のため採用。
- 全構成がゲートを通過するため、LM Studio 停止時の劣化パス (融合のみ) でも品質は baseline を上回る。

## 書き換えレイテンシ (各 34-35 クエリ、ウォーム状態)

| モデル | 成功/失敗 | median | p95 | max | p95 < 2s 目標 |
|---|---|---|---|---|---|
| qwen/qwen3-32b (/no_think) | 33 / 1 timeout | 3.1s | 3.8s | 4.6s | ❌ |
| qwen3.5-35b-a3b | 35 / 0 | 0.9s | 1.1s | 1.4s | ✅ |
| **qwen/qwen3.5-9b (採用)** | 34 / 0 | **1.2s** | **1.4s** | 1.6s | ✅ |

- タイムアウト初期値 5s は採用構成では大幅な余裕あり。qwen3-32b 時代に 1 件のタイムアウトが発生し、元クエリでの劣化継続を実機確認済み。

## 検証で得た実装上の知見

- ロード済みモデル (qwen3.5 系 / gemma-4 系) は thinking モデルとして動作し、思考が max_tokens を使い切ると content が空になる。`reasoning_content` へのフォールバックは CoT の途中経過を埋め込みに流すため**実装から削除**した (空応答 = 書き換え失敗として劣化継続)。
- qwen3.5 系は API パラメータ (`/no_think`・`chat_template_kwargs`・`reasoning_effort`) では思考を止められない。**チャットテンプレートの generation prompt で空 think ブロック `<think>\n\n</think>\n\n` をプレフィル**することで停止できる (LM Studio 側でテンプレート編集 + モデル再ロードが必要)。テンプレートはモデルごとに独立なので「書き換え用 9b = 思考オフ / VLM 用 35b = 思考オン」の役割分担が成立する。
- Qwen3 (3.5 ではない) は `/no_think` ソフトスイッチが有効。テンプレート未変更環境へのフォールバックとして `REWRITE_MODEL=qwen/qwen3-32b` が使える。
- **thinking 有効モデル + `response_format: json_schema` (VLM 抽出) は要注意**: 文法強制により思考が JSON の caption フィールドに混入する。thinking の恩恵を VLM 抽出で得るには json_schema を外して自由生成 + `</think>` 後の JSON 抽出方式への変更が必要 (Phase 2 検討事項)。

## 成果物

- [phase1-qwen3.5-9b.json](phase1-qwen3.5-9b.json) — 採用構成 (書き換え qwen/qwen3.5-9b + 融合)
- [phase1-qwen3.5-35b.json](phase1-qwen3.5-35b.json) — 書き換え qwen3.5-35b-a3b + 融合
- [phase1.json](phase1.json) — 書き換え qwen/qwen3-32b + 融合
- [phase1-fusion-only.json](phase1-fusion-only.json) — 融合のみ (REWRITE_ENABLED=false)
